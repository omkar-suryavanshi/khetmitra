"""Advisory assistant: retrieves the best-matching advisory from a small multilingual knowledge base.

Retrieval uses character n-gram TF-IDF, which works across English, Hindi and Marathi
(Devanagari) without a translation step. The knowledge base is a short demo set written
from general farm extension guidance; the full version would index ICAR and state
agriculture department advisories.
"""
import json
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

KB_PATH = Path(__file__).resolve().parent / "advisories.json"

FALLBACK = {
    "en": "I do not have advice on that yet. Try asking about crop diseases, pests, watering, fertiliser, onion storage, PM-KISAN or crop insurance. You can also send a leaf photo or ask for a mandi price.",
    "hi": "इस बारे में अभी मेरे पास सलाह नहीं है। फसल रोग, कीट, सिंचाई, खाद, प्याज़ भंडारण, पीएम-किसान या फसल बीमा के बारे में पूछें। आप पत्ते की फ़ोटो भेज सकते हैं या मंडी भाव पूछ सकते हैं।",
    "mr": "याबद्दल सध्या माझ्याकडे सल्ला नाही. पिकांचे रोग, कीड, पाणी, खत, कांदा साठवण, पीएम-किसान किंवा पीक विमा याबद्दल विचारा. तुम्ही पानाचा फोटो पाठवू शकता किंवा बाजारभाव विचारू शकता.",
}


class Advisor:
    def __init__(self):
        self.kb = json.loads(KB_PATH.read_text(encoding="utf-8"))
        docs = [" ".join(e["keywords"]) + " " + " ".join(e["title"].values()) for e in self.kb]
        self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), lowercase=True)
        self.mat = self.vec.fit_transform(docs)

    def ask(self, question: str, lang: str = "en") -> dict:
        sims = cosine_similarity(self.vec.transform([question]), self.mat)[0]
        best = int(sims.argmax())
        if sims[best] < 0.12:
            return {"type": "advice", "text": FALLBACK[lang], "score": float(sims[best])}
        e = self.kb[best]
        return {
            "type": "advice",
            "title": e["title"][lang],
            "text": e["answer"][lang],
            "source": e["source"],
            "score": float(sims[best]),
        }
