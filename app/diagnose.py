"""Crop disease diagnosis: LeafNet (EfficientNet-B0) + Grad-CAM heatmap."""
import base64
import io
from pathlib import Path

import matplotlib.cm as cm
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms as T
from torchvision.models import efficientnet_b0

CLASSES = ["angular_leaf_spot", "bean_rust", "healthy"]
MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "leafnet.pt"

_tf = T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor(),
                 T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])

NAMES = {
    "angular_leaf_spot": {"en": "Angular leaf spot", "hi": "एंगुलर लीफ स्पॉट (कोणीय पत्ती धब्बा)", "mr": "अँग्युलर लीफ स्पॉट (कोनीय पानावरील ठिपके)"},
    "bean_rust": {"en": "Bean rust", "hi": "बीन रस्ट (गेरुआ रोग)", "mr": "बीन रस्ट (तांबेरा रोग)"},
    "healthy": {"en": "Healthy leaf", "hi": "स्वस्थ पत्ता", "mr": "निरोगी पान"},
}

ADVICE = {
    "angular_leaf_spot": {
        "en": "This is a fungal disease. Pick off and destroy the spotted leaves, do not water from above, and keep space between plants for air. Do not plant beans in the same field next season. For a spray, ask your local Krishi Vigyan Kendra which fungicide and dose to use.",
        "hi": "यह फफूंद से होने वाला रोग है। धब्बे वाली पत्तियाँ तोड़कर नष्ट करें, ऊपर से पानी न दें और पौधों के बीच हवा के लिए जगह रखें। अगले मौसम में उसी खेत में बीन्स न लगाएँ। छिड़काव के लिए अपने कृषि विज्ञान केंद्र से दवा और मात्रा पूछें।",
        "mr": "हा बुरशीजन्य रोग आहे. ठिपके असलेली पाने तोडून नष्ट करा, वरून पाणी देऊ नका आणि झाडांमध्ये हवा खेळती राहील अशी जागा ठेवा. पुढच्या हंगामात त्याच शेतात घेवडा लावू नका. फवारणीसाठी जवळच्या कृषी विज्ञान केंद्राकडून औषध आणि प्रमाण विचारा.",
    },
    "bean_rust": {
        "en": "This is a fungal disease that spreads fast in damp weather. Remove the infected leaves early, avoid wetting the leaves, and use resistant seed next time. If it is spreading, ask your Krishi Vigyan Kendra for a suitable fungicide and dose.",
        "hi": "यह फफूंद का रोग है जो नमी में तेज़ी से फैलता है। संक्रमित पत्तियाँ जल्दी हटाएँ, पत्तियों को गीला न करें और अगली बार रोग-रोधी बीज लें। अगर फैल रहा हो तो कृषि विज्ञान केंद्र से सही दवा और मात्रा पूछें।",
        "mr": "हा बुरशीजन्य रोग दमट हवामानात वेगाने पसरतो. बाधित पाने लवकर काढा, पाने ओली होऊ देऊ नका आणि पुढच्या वेळी रोगप्रतिकारक बियाणे वापरा. रोग पसरत असल्यास कृषी विज्ञान केंद्राकडून योग्य बुरशीनाशक आणि प्रमाण विचारा.",
    },
    "healthy": {
        "en": "No disease found on this leaf. Keep checking your plants every few days, especially after rain.",
        "hi": "इस पत्ते पर कोई रोग नहीं मिला। हर कुछ दिनों में पौधों की जाँच करते रहें, खासकर बारिश के बाद।",
        "mr": "या पानावर कोणताही रोग आढळला नाही. दर काही दिवसांनी झाडे तपासत राहा, विशेषतः पावसानंतर.",
    },
}

SURE = {"en": "{p}% sure", "hi": "{p}% भरोसा", "mr": "{p}% खात्री"}
LOW = {
    "en": "I am not confident about this photo. Please send a clear, close photo of one leaf in daylight.",
    "hi": "इस फ़ोटो पर मुझे पक्का भरोसा नहीं है। कृपया दिन की रोशनी में एक पत्ते की साफ़, पास से ली गई फ़ोटो भेजें।",
    "mr": "या फोटोबद्दल मला खात्री नाही. कृपया दिवसाच्या उजेडात एका पानाचा स्पष्ट, जवळून काढलेला फोटो पाठवा.",
}


class LeafNet:
    def __init__(self):
        m = efficientnet_b0(weights=None)
        m.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(m.classifier[1].in_features, 3))
        m.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
        self.model = m.eval()
        layer = m.features[-1]
        self.acts = self.grads = None
        layer.register_forward_hook(lambda mod, i, o: setattr(self, "acts", o))
        layer.register_full_backward_hook(lambda mod, gi, go: setattr(self, "grads", go[0]))

    def _cam(self, x):
        x = x.requires_grad_(True)
        logits = self.model(x)
        probs = logits.softmax(1)[0]
        idx = int(probs.argmax())
        self.model.zero_grad()
        logits[0, idx].backward()
        w = self.grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * self.acts).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam.detach().numpy(), probs.detach().numpy()

    def predict(self, img: Image.Image, lang: str = "en") -> dict:
        img = img.convert("RGB")
        heat, probs = self._cam(_tf(img).unsqueeze(0))
        # overlay on the same centre crop the model saw
        s = 256 / min(img.size)
        base = img.resize((round(img.width * s), round(img.height * s)))
        l, t = (base.width - 224) // 2, (base.height - 224) // 2
        base = np.asarray(base.crop((l, t, l + 224, t + 224))) / 255.0
        overlay = (0.55 * base + 0.45 * cm.inferno(heat)[..., :3]).clip(0, 1)
        buf = io.BytesIO()
        Image.fromarray((overlay * 255).astype("uint8")).resize((336, 336)).save(buf, "PNG")

        label = CLASSES[int(probs.argmax())]
        conf = float(probs.max())
        pct = round(conf * 100)
        if conf < 0.6:
            text = LOW[lang]
        else:
            text = f"{NAMES[label][lang]} ({SURE[lang].format(p=pct)}). {ADVICE[label][lang]}"
        return {
            "type": "diagnosis",
            "label": label,
            "name": NAMES[label][lang],
            "confidence": conf,
            "probs": {c: float(p) for c, p in zip(CLASSES, probs)},
            "heatmap": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode(),
            "text": text,
        }
