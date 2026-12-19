// In-browser engine for the static KhetMitra demo: same logic as the FastAPI server,
// with the disease model running through ONNX Runtime Web.
// Runtime files are served from docs/ort (onnxruntime-web 1.20.1 from npm), single-threaded.
ort.env.wasm.wasmPaths = new URL("ort/", location.href).href;
ort.env.wasm.numThreads = 1;
let DATA = null, SESSION = null;
const dataReady = fetch("data.json").then(r => r.json()).then(d => (DATA = d));

// ---------- advisory: char_wb n-gram TF-IDF, identical to scikit-learn's analyzer ----------
function ngrams(text) {
  const out = [];
  for (const raw of text.toLowerCase().replace(/\s+/g, " ").split(" ")) {
    if (!raw) continue;
    const w = Array.from(" " + raw + " ");
    for (let n = 2; n <= 4; n++) {
      let off = 0;
      out.push(w.slice(off, off + n).join(""));
      while (off + n < w.length) { off++; out.push(w.slice(off, off + n).join("")); }
      if (off === 0) break;
    }
  }
  return out;
}
function retrieve(q, lang) {
  const tf = {};
  for (const g of ngrams(q)) { const j = DATA.vocab[g]; if (j !== undefined) tf[j] = (tf[j] || 0) + 1; }
  let norm = 0; for (const j in tf) { tf[j] *= DATA.idf[j]; norm += tf[j] * tf[j]; }
  norm = Math.sqrt(norm) || 1;
  let best = -1, bestS = 0;
  DATA.docs.forEach((d, i) => { let s = 0; for (const j in tf) if (d[j]) s += (tf[j] / norm) * d[j]; if (s > bestS) { bestS = s; best = i; } });
  if (best < 0 || bestS < 0.12) return { type: "advice", text: DATA.fallback[lang] };
  const e = DATA.kb[best];
  return { type: "advice", title: e.title[lang], text: e.answer[lang], source: e.source };
}
async function localChat(text, lang) {
  await dataReady;
  const t = text.toLowerCase();
  if (DATA.price_words.some(w => t.includes(w))) {
    const crop = Object.keys(DATA.crop_words).find(c => DATA.crop_words[c].some(w => t.includes(w)));
    if (!crop) return { type: "advice", text: DATA.ask_crop[lang] };
    return DATA.prices[crop][lang];
  }
  return retrieve(text, lang);
}

// ---------- diagnosis: LeafNet (EfficientNet-B0) + class activation heatmap ----------
const MEAN = [0.485, 0.456, 0.406], STD = [0.229, 0.224, 0.225];
const INFERNO = [[0, 0, 4], [87, 16, 110], [188, 55, 84], [249, 142, 9], [252, 255, 164]];
function inferno(v) {
  const x = Math.min(0.9999, Math.max(0, v)) * 4, i = Math.floor(x), f = x - i;
  return INFERNO[i].map((c, k) => c + f * (INFERNO[i + 1][k] - c));
}
function bilinear(src, s, d) { // s x s -> d x d, align_corners=false like PyTorch
  const out = new Float32Array(d * d), sc = s / d;
  for (let y = 0; y < d; y++) for (let x = 0; x < d; x++) {
    const sy = Math.min(s - 1, Math.max(0, (y + 0.5) * sc - 0.5)), sx = Math.min(s - 1, Math.max(0, (x + 0.5) * sc - 0.5));
    const y0 = Math.floor(sy), x0 = Math.floor(sx), y1 = Math.min(s - 1, y0 + 1), x1 = Math.min(s - 1, x0 + 1);
    const fy = sy - y0, fx = sx - x0;
    out[y * d + x] = (1 - fy) * ((1 - fx) * src[y0 * s + x0] + fx * src[y0 * s + x1]) + fy * ((1 - fx) * src[y1 * s + x0] + fx * src[y1 * s + x1]);
  }
  return out;
}
// Start downloading the model as soon as the page opens, and show progress in the header.
function setStatus(t) { const e = document.getElementById("sub"); if (e) e.textContent = t; }
const modelReady = (async () => {
  const res = await fetch("leafnet.onnx");
  const total = +res.headers.get("content-length") || 16036861;
  const reader = res.body.getReader(), parts = []; let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value); got += value.length;
    setStatus(`Loading AI model… ${Math.min(99, Math.round(got / total * 100))}%`);
  }
  const buf = new Uint8Array(got); let o = 0; for (const p of parts) { buf.set(p, o); o += p.length; }
  SESSION = await ort.InferenceSession.create(buf);
  setStatus(T[lang].sub);
  return SESSION;
})();

async function localDiagnose(blob, lang) {
  await dataReady;
  await modelReady;
  const bmp = await createImageBitmap(blob);
  const s = 256 / Math.min(bmp.width, bmp.height);
  const rw = Math.round(bmp.width * s), rh = Math.round(bmp.height * s);
  const c = document.createElement("canvas"); c.width = 224; c.height = 224;
  const ctx = c.getContext("2d");
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(bmp, -Math.floor((rw - 224) / 2), -Math.floor((rh - 224) / 2), rw, rh);
  const px = ctx.getImageData(0, 0, 224, 224);
  const input = new Float32Array(3 * 224 * 224);
  for (let i = 0; i < 224 * 224; i++) for (let k = 0; k < 3; k++)
    input[k * 224 * 224 + i] = (px.data[i * 4 + k] / 255 - MEAN[k]) / STD[k];
  const res = await SESSION.run({ image: new ort.Tensor("float32", input, [1, 3, 224, 224]) });
  const probs = Array.from(res.probs.data), idx = probs.indexOf(Math.max(...probs));
  const cam = bilinear(res.cams.data.slice(idx * 49, idx * 49 + 49), 7, 224);
  let lo = Infinity, hi = -Infinity; for (const v of cam) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
  for (let i = 0; i < 224 * 224; i++) {
    const col = inferno((cam[i] - lo) / (hi - lo + 1e-8));
    for (let k = 0; k < 3; k++) px.data[i * 4 + k] = 0.55 * px.data[i * 4 + k] + 0.45 * col[k];
  }
  ctx.putImageData(px, 0, 0);
  const out = document.createElement("canvas"); out.width = 336; out.height = 336;
  out.getContext("2d").drawImage(c, 0, 0, 336, 336);
  const label = DATA.classes[idx], conf = probs[idx], pct = Math.round(conf * 100);
  const text = conf < 0.6 ? DATA.low[lang]
    : `${DATA.names[label][lang]} (${DATA.sure[lang].replace("{p}", pct)}). ${DATA.advice[label][lang]}`;
  return {
    type: "diagnosis", label, name: DATA.names[label][lang], confidence: conf,
    probs: Object.fromEntries(DATA.classes.map((k, i) => [k, probs[i]])),
    heatmap: out.toDataURL("image/png"), text,
  };
}
