import json
from pathlib import Path
import joblib, pandas as pd
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

BASE = Path(__file__).resolve().parent.parent
bundle = joblib.load(BASE / "model" / "kmeans_kartu.joblib")
segments = json.loads((BASE / "model" / "segments.json").read_text(encoding="utf-8"))
cards = pd.read_csv(BASE / "model" / "cards.csv")

app = FastAPI(title="Segmentasi Kartu Pokemon TCG")

class CardInput(BaseModel):
    hp: float = Field(ge=10, le=400)
    retreat_cost: int = Field(0, ge=0, le=5)
    generation: int = Field(ge=1, le=9)
    subtypes: list[str] = []

@app.get("/meta")
def meta():
    return {"subtypes": bundle["subtypes"], "segments": segments}

@app.post("/predict")
def predict(card: CardInput):
    row = {"hp": card.hp, "convertedRetreatCost": card.retreat_cost, "gen_num": card.generation}
    row.update({s: int(s in card.subtypes) for s in bundle["subtypes"]})
    x = bundle["scaler"].transform(pd.DataFrame([row])[bundle["features"]])
    cluster = int(bundle["kmeans"].predict(x)[0])
    same = cards[cards.cluster == cluster]
    near = same.iloc[(same.hp - card.hp).abs().argsort()[:5]]
    return {"cluster": cluster, "segmen": segments[str(cluster)],
            "kartu_serupa": [{"nama": r.name_, "hp": int(r.hp), "generasi": int(r.gen_num)} for r in near.rename(columns={"name": "name_"}).itertuples()]}

app.mount("/", StaticFiles(directory=BASE / "app" / "static", html=True), name="static")
