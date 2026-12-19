"""Market intelligence: 7-day mandi price forecast with LightGBM and a sell-or-wait suggestion.

PROTOTYPE NOTE: prices here are SAMPLE DATA generated with realistic seasonality and noise,
because the live Agmarknet / data.gov.in feed needs an API key. The forecasting code is the
same either way: swap `sample_history` for the real daily modal prices.
"""
import zlib
from datetime import date, timedelta

import lightgbm as lgb
import numpy as np
import pandas as pd

CROPS = {
    "tomato": {"base": 1600, "amp": 0.35, "names": {"en": "Tomato", "hi": "टमाटर", "mr": "टोमॅटो"}},
    "onion": {"base": 2100, "amp": 0.25, "names": {"en": "Onion", "hi": "प्याज़", "mr": "कांदा"}},
    "potato": {"base": 1350, "amp": 0.15, "names": {"en": "Potato", "hi": "आलू", "mr": "बटाटा"}},
}
MANDIS = {
    "Pimpalgaon": {"off": 1.00, "km": 12},
    "Lasalgaon": {"off": 1.04, "km": 30},
    "Nashik": {"off": 0.97, "km": 22},
    "Pune": {"off": 1.09, "km": 210},
}
MANDI_NAMES = {
    "Pimpalgaon": {"hi": "पिंपलगांव", "mr": "पिंपळगाव"},
    "Lasalgaon": {"hi": "लासलगांव", "mr": "लासलगाव"},
    "Nashik": {"hi": "नासिक", "mr": "नाशिक"},
    "Pune": {"hi": "पुणे", "mr": "पुणे"},
}


def mname(m, lang):
    return MANDI_NAMES[m].get(lang, m)


CROP_WORDS = {
    "tomato": ["tomato", "टमाटर", "टोमॅटो", "टोमाटो", "tamatar"],
    "onion": ["onion", "प्याज", "प्याज़", "कांदा", "कांद्या", "pyaj", "kanda"],
    "potato": ["potato", "आलू", "बटाटा", "aloo", "batata"],
}
HIST_DAYS, HORIZON, LAGS = 120, 7, (1, 2, 3, 7, 14)


def sample_history(crop: str, mandi: str, today: date) -> pd.Series:
    c, m = CROPS[crop], MANDIS[mandi]
    rng = np.random.default_rng(zlib.crc32(f"{crop}-{mandi}".encode()))
    days = pd.date_range(today - timedelta(days=HIST_DAYS - 1), today, freq="D")
    t = np.arange(HIST_DAYS)
    season = 1 + c["amp"] * np.sin(2 * np.pi * (t + 40) / 90)
    weekly = 1 + 0.03 * np.sin(2 * np.pi * t / 7)
    walk = np.cumsum(rng.normal(0, 0.012, HIST_DAYS))
    price = c["base"] * m["off"] * season * weekly * np.exp(walk)
    return pd.Series(price.round(), index=days)


def _features(s: pd.Series) -> pd.DataFrame:
    df = pd.DataFrame({"y": s.values}, index=s.index)
    for l in LAGS:
        df[f"lag{l}"] = df["y"].shift(l)
    df["ma7"] = df["y"].shift(1).rolling(7).mean()
    df["dow"] = df.index.dayofweek
    return df


def forecast(s: pd.Series) -> pd.Series:
    """Recursive multi-step forecast: predict tomorrow, append it, repeat for 7 days.
    The model learns the next-day change relative to the 7-day average (more stable than raw price)."""
    df = _features(s).dropna()
    X = df.drop(columns="y")
    y = df["y"] / df["ma7"]
    model = lgb.LGBMRegressor(n_estimators=200, learning_rate=0.05, num_leaves=15,
                              min_child_samples=5, verbose=-1).fit(X, y)
    hist = s.copy()
    for _ in range(HORIZON):
        nxt = hist.index[-1] + timedelta(days=1)
        row = {f"lag{l}": hist.iloc[-l] for l in LAGS}
        row["ma7"] = hist.iloc[-7:].mean()
        row["dow"] = nxt.dayofweek
        pred = model.predict(pd.DataFrame([row])[X.columns])[0] * row["ma7"]
        hist.loc[nxt] = round(pred)
    return hist.iloc[-HORIZON:]


TXT = {
    "en": {
        "wait": "{crop} prices at {mandi} are likely to rise by about {pct}% over the next {d} days (best around {day}, near ₹{best}/quintal). If your crop can wait, holding it a few days may earn more.",
        "sell": "{crop} prices at {mandi} are likely to stay flat or fall over the next week. Selling now, around ₹{now}/quintal, looks like the better choice.",
        "better": "Tip: {alt} is forecast to pay about ₹{diff}/quintal more ({km} km away).",
    },
    "hi": {
        "wait": "{mandi} मंडी में {crop} का भाव अगले {d} दिनों में लगभग {pct}% बढ़ने की संभावना है (सबसे अच्छा {day} के आसपास, करीब ₹{best}/क्विंटल)। अगर फसल रुक सकती है तो कुछ दिन रुककर बेचने से ज़्यादा फ़ायदा हो सकता है।",
        "sell": "{mandi} मंडी में {crop} का भाव अगले हफ़्ते स्थिर रहने या गिरने की संभावना है। अभी लगभग ₹{now}/क्विंटल पर बेचना बेहतर लगता है।",
        "better": "सुझाव: {alt} मंडी में लगभग ₹{diff}/क्विंटल ज़्यादा भाव मिलने का अनुमान है ({km} किमी दूर)।",
    },
    "mr": {
        "wait": "{mandi} बाजारात {crop} भाव पुढच्या {d} दिवसांत सुमारे {pct}% वाढण्याची शक्यता आहे (सर्वात चांगला {day} च्या आसपास, सुमारे ₹{best}/क्विंटल). पीक थांबू शकत असल्यास काही दिवस थांबून विकल्यास जास्त फायदा होऊ शकतो.",
        "sell": "{mandi} बाजारात {crop} भाव पुढच्या आठवड्यात स्थिर राहण्याची किंवा घसरण्याची शक्यता आहे. आत्ता सुमारे ₹{now}/क्विंटल ला विकणे चांगले दिसते.",
        "better": "सूचना: {alt} बाजारात सुमारे ₹{diff}/क्विंटल जास्त भाव मिळण्याचा अंदाज आहे ({km} किमी दूर).",
    },
}


class Market:
    def __init__(self):
        self.cache = {}

    def detect_crop(self, text: str):
        t = text.lower()
        for crop, words in CROP_WORDS.items():
            if any(w in t for w in words):
                return crop
        return None

    def _series(self, crop, mandi):
        today = date.today()
        key = (crop, mandi, today)
        if key not in self.cache:
            h = sample_history(crop, mandi, today)
            self.cache[key] = (h, forecast(h))
        return self.cache[key]

    def advise(self, crop: str, lang: str = "en", mandi: str = "Pimpalgaon") -> dict:
        hist, fc = self._series(crop, mandi)
        now, best_day = hist.iloc[-1], fc.idxmax()
        best = fc.max()
        pct = round((best / now - 1) * 100)
        crop_name = CROPS[crop]["names"][lang]
        t = TXT[lang]
        if pct >= 3:
            text = t["wait"].format(crop=crop_name, mandi=mname(mandi, lang), pct=pct, d=(best_day.date() - hist.index[-1].date()).days,
                                    day=best_day.strftime("%d %b"), best=int(best))
        else:
            text = t["sell"].format(crop=crop_name, mandi=mname(mandi, lang), now=int(now))
        # compare other nearby mandis (within 50 km) on their best forecast price
        alts = []
        for m, info in MANDIS.items():
            if m != mandi and info["km"] <= 50:
                alts.append((self._series(crop, m)[1].max(), m, info["km"]))
        alt_best = max(alts)
        if alt_best[0] - best >= 50:
            text += " " + t["better"].format(alt=mname(alt_best[1], lang), diff=int(alt_best[0] - best), km=alt_best[2])
        return {
            "type": "price",
            "crop": crop_name,
            "mandi": mname(mandi, lang),
            "text": text,
            "history": [{"d": d.strftime("%Y-%m-%d"), "p": int(p)} for d, p in hist.iloc[-30:].items()],
            "forecast": [{"d": d.strftime("%Y-%m-%d"), "p": int(p)} for d, p in fc.items()],
            "note": "Sample data for the prototype. Live version uses Agmarknet daily mandi prices.",
        }
