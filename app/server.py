"""KhetMitra prototype server.

Run from the khetmitra folder:
    python -m uvicorn app.server:app --port 8000
then open http://127.0.0.1:8000
"""
import io
from pathlib import Path

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

from .advisory import Advisor
from .diagnose import LeafNet
from .market import Market

ROOT = Path(__file__).resolve().parent.parent
app = FastAPI(title="KhetMitra")
leafnet, advisor, market = LeafNet(), Advisor(), Market()

PRICE_WORDS = ["price", "rate", "sell", "mandi", "market", "bhav",
               "भाव", "दर", "कीमत", "किंमत", "मंडी", "बाजार", "बेचू", "बेचना", "विकू", "विकावा"]
ASK_CROP = {
    "en": "Which crop do you want the price for? I have tomato, onion and potato.",
    "hi": "किस फसल का भाव चाहिए? मेरे पास टमाटर, प्याज़ और आलू हैं।",
    "mr": "कोणत्या पिकाचा भाव हवा आहे? माझ्याकडे टोमॅटो, कांदा आणि बटाटा आहेत.",
}


def route(text: str) -> str:
    """Tiny intent router: price questions go to the market module, the rest to advisory."""
    t = text.lower()
    if any(w in t for w in PRICE_WORDS):
        return "price"
    return "advice"


@app.post("/api/chat")
def chat(text: str = Form(...), lang: str = Form("en")):
    lang = lang if lang in ("en", "hi", "mr") else "en"
    if route(text) == "price":
        crop = market.detect_crop(text)
        if not crop:
            return {"type": "advice", "text": ASK_CROP[lang]}
        return market.advise(crop, lang)
    return advisor.ask(text, lang)


@app.post("/api/diagnose")
async def diagnose(photo: UploadFile = File(...), lang: str = Form("en")):
    lang = lang if lang in ("en", "hi", "mr") else "en"
    try:
        img = Image.open(io.BytesIO(await photo.read()))
    except Exception:
        return JSONResponse({"type": "advice", "text": "Could not read that image."}, status_code=400)
    return leafnet.predict(img, lang)


@app.get("/")
def index():
    return FileResponse(ROOT / "static" / "index.html")


app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")
