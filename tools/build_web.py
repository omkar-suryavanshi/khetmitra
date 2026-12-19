"""Build the static, in-browser version of KhetMitra into docs/ (served by GitHub Pages).

    python tools/build_web.py

- Exports LeafNet to ONNX with an extra output: one class-activation map per class.
  For EfficientNet (conv features -> global average pool -> linear layer), the Grad-CAM channel
  weights are exactly the linear layer's weights divided by the map size, so the heatmap can be
  computed in the forward pass and the browser needs no gradients.
- Exports the advisory knowledge base with its TF-IDF vocabulary, so retrieval runs in JavaScript.
- Pre-computes the LightGBM price forecasts (sample data) and the sell-or-wait advice.
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app import diagnose, market  # noqa: E402
from app.advisory import FALLBACK, Advisor  # noqa: E402
from app.server import ASK_CROP, PRICE_WORDS  # noqa: E402

OUT = ROOT / "docs"
OUT.mkdir(exist_ok=True)


class LeafNetCAM(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        f = self.m.features(x)                                  # [1, 1280, 7, 7]
        logits = self.m.classifier(self.m.avgpool(f).flatten(1))
        w = self.m.classifier[1].weight                          # [3, 1280]
        cams = torch.relu(torch.einsum("ck,khw->chw", w, f[0]))  # [3, 7, 7]
        return logits.softmax(1)[0], cams


def export_model():
    net = diagnose.LeafNet()
    model = LeafNetCAM(net.model).eval()
    x = torch.randn(1, 3, 224, 224)
    path = OUT / "leafnet.onnx"
    torch.onnx.export(model, (x,), str(path), input_names=["image"], output_names=["probs", "cams"],
                      opset_version=17, dynamo=False)
    # check against PyTorch and against the server's Grad-CAM
    import onnxruntime as ort
    from PIL import Image
    sess = ort.InferenceSession(str(path))
    img = Image.open(ROOT / "static/examples/bean_rust_1.jpg").convert("RGB")
    t = diagnose._tf(img).unsqueeze(0)
    p_onnx, cams = sess.run(None, {"image": t.numpy()})
    heat, p_torch = net._cam(t.clone())
    cam = cams[int(p_onnx.argmax())]
    up = torch.nn.functional.interpolate(torch.tensor(cam)[None, None], size=(224, 224), mode="bilinear",
                                         align_corners=False)[0, 0].numpy()
    up = (up - up.min()) / (up.max() - up.min() + 1e-8)
    print("probs onnx", p_onnx.round(3), "torch", p_torch.round(3))
    print("heatmap correlation with server Grad-CAM:", round(float(np.corrcoef(up.ravel(), heat.ravel())[0, 1]), 4))
    print("onnx size MB", round(path.stat().st_size / 1e6, 1))


def export_data():
    adv = Advisor()
    vocab = {k: int(v) for k, v in adv.vec.vocabulary_.items()}
    rows = []
    mat = adv.mat.tocsr()
    for i in range(mat.shape[0]):
        r = mat.getrow(i)
        rows.append({int(j): round(float(v), 6) for j, v in zip(r.indices, r.data)})
    prices = {}
    m = market.Market()
    for crop in market.CROPS:
        prices[crop] = {lang: m.advise(crop, lang) for lang in ("en", "hi", "mr")}
    data = {
        "classes": diagnose.CLASSES,
        "names": diagnose.NAMES,
        "advice": diagnose.ADVICE,
        "sure": diagnose.SURE,
        "low": diagnose.LOW,
        "kb": adv.kb,
        "vocab": vocab,
        "idf": [round(float(v), 6) for v in adv.vec.idf_],
        "docs": rows,
        "fallback": FALLBACK,
        "price_words": PRICE_WORDS,
        "crop_words": market.CROP_WORDS,
        "ask_crop": ASK_CROP,
        "prices": prices,
        "built": str(market.date.today()),
    }
    (OUT / "data.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    print("data.json KB", round((OUT / "data.json").stat().st_size / 1e3))


def copy_assets():
    ex = OUT / "examples"
    ex.mkdir(exist_ok=True)
    for f in (ROOT / "static/examples").glob("*.jpg"):
        shutil.copy(f, ex / f.name)
    (OUT / ".nojekyll").write_text("")


def make_index():
    """Same chat page as static/index.html, but calling the in-browser engine instead of the server."""
    import re
    html = (ROOT / "static/index.html").read_text(encoding="utf-8")
    engine = (ROOT / "tools/web_engine.js").read_text(encoding="utf-8")
    local = """async function run(job) {
  const t = el("div", "msg bot typing", T[lang].think); $("msgs").append(t); scroll();
  try { addBot(await job); }
  catch (e) { console.error(e); addBot({ text: "Something went wrong: " + e.message }); }
  finally { t.remove(); }
}

function sendText(text, viaVoice = false) {
  text = text.trim(); if (!text) return;
  spokeLast = viaVoice;
  addMe(esc(text)); $("txt").value = "";
  run(localChat(text, lang));
}

function sendPhoto(blob, src) {
  spokeLast = false; $("picker").classList.remove("on");
  addMe(`<img src="${src}" alt="leaf photo">`);
  run(localDiagnose(blob, lang));
}

"""
    html, n = re.subn(r"async function post\(url, fd\) \{.*?(?=function buildPicker)", lambda m: local, html, flags=re.S)
    assert n == 1
    html = html.replace("/static/examples/", "examples/")
    html = html.replace("<script>\n", '<script src="https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/ort.min.js"></script>\n<script>\n' + engine + "\n", 1)
    (OUT / "index.html").write_text(html, encoding="utf-8")
    print("index.html written")


if __name__ == "__main__":
    export_model()
    export_data()
    copy_assets()
    make_index()
