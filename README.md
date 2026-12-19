# KhetMitra - an AI farm friend for small farmers

Prototype for the Adaptics Open Innovation Hackathon, Round 2.

**Live demo:** https://omkar-suryavanshi.github.io/khetmitra/ (runs fully in your browser, open it in Chrome or Edge for voice)

KhetMitra is a chat assistant that a small farmer can use by voice or text in English, Hindi or Marathi. It does three things:

1. **Diagnose**: send a leaf photo and get the disease, how sure the model is, and a Grad-CAM heatmap showing which part of the leaf it looked at.
2. **Decide**: ask a question about pests, watering, fertiliser, onion storage, PM-KISAN or crop insurance and get practical advice in your language.
3. **Sell**: ask for a mandi price and get a 7-day price forecast, a sell-now-or-wait suggestion, and a nearby mandi that may pay more.

## Run it

Needs Python 3.10+ (tested with 3.12).

```
pip install -r requirements.txt
python -m uvicorn app.server:app --port 8000
```

Open http://127.0.0.1:8000 in Google Chrome or Microsoft Edge. Voice input uses the browser's speech recognition, which works in those two browsers.

On Windows you can also double-click `run.bat`.

With Docker:

```
docker build -t khetmitra .
docker run -p 7860:7860 khetmitra
```

## Two ways it runs

- **Server version** (`app/`, `static/`): FastAPI backend with PyTorch, scikit-learn and LightGBM. This is the version to connect to WhatsApp.
- **Browser version** (`docs/`, the live demo): the same disease model exported to ONNX and run with ONNX Runtime Web, the same retrieval rebuilt in JavaScript, and the price forecasts pre-computed with LightGBM. `python tools/build_web.py` rebuilds it from the server code. The heatmap is computed in the forward pass: for EfficientNet, Grad-CAM's channel weights equal the final linear layer's weights, so the browser gives the same heatmap without gradients.

## How it works

| Part | What it uses |
|---|---|
| Chat page | Plain HTML and JavaScript, browser speech-to-text and text-to-speech for hi-IN, mr-IN and en-IN |
| Server | FastAPI, with a small intent router that sends price questions to the market module and everything else to the advisory module |
| Crop disease vision | EfficientNet-B0 fine-tuned on real smartphone photos of bean leaves (Makerere AI Lab beans dataset), 97.7% test accuracy, about 57 ms per image on CPU, with Grad-CAM heatmaps |
| Advisory assistant | Character n-gram TF-IDF retrieval over a multilingual knowledge base, so Hindi and Marathi questions match without a translation step |
| Market intelligence | LightGBM model on lag features, forecasting 7 days ahead one day at a time |

## What is real and what is a placeholder

Being clear about this, since it is a prototype built in a short time:

- **Real**: the disease model and heatmaps, the multilingual chat, the voice input and output, the retrieval, and the forecasting code.
- **Limited**: the disease model knows 3 classes of bean leaves (healthy, angular leaf spot, bean rust). Other crops are the next step, using PlantVillage and field photos.
- **Placeholder**: mandi prices are sample data with realistic seasonal patterns, because the live Agmarknet feed on data.gov.in needs an API key. The forecasting code works the same on the real daily prices.
- **Placeholder**: the advisory knowledge base is a short demo set written from general extension guidance. The full version would index ICAR and state agriculture department advisories and use an LLM to phrase answers from them.
- **Not built yet**: the WhatsApp connection. The chat page shows the same flow; the next step is the WhatsApp Cloud API webhook pointing at `/api/chat` and `/api/diagnose`.

## Project layout

```
app/server.py        FastAPI app and intent router
app/diagnose.py      LeafNet model and Grad-CAM
app/advisory.py      multilingual retrieval
app/advisories.json  demo knowledge base (English, Hindi, Marathi)
app/market.py        sample prices, LightGBM forecast, sell-or-wait advice
static/index.html    chat page with voice
static/examples/     sample leaf photos
models/leafnet.pt    trained disease model (16 MB)
tools/build_web.py   builds the browser version into docs/
docs/                browser version served by GitHub Pages
```

Built by Omkar Suryavanshi.
