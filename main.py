"""FastAPI service for the Saudi used cars project.
Run locally:  uvicorn main:app --reload      (docs at http://localhost:8000/docs)"""
import json
import logging
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from features import REG_CAT, REG_NUM, CLF_NUM, add_features

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("cars-api")

META = json.load(open("models/meta.json"))
price_model = joblib.load("models/best_regression.joblib")
options_model = joblib.load("models/best_options.joblib")
log.info("models loaded: price=%s, options=%s", META["best_regression"], META["best_options"])

app = FastAPI(title="Saudi Used Cars API", version="1.0")


class Car(BaseModel):
    Make: str = Field(examples=["Toyota"])
    Type: str = Field(examples=["Camry"])
    Year: int = Field(ge=1900, le=2026, examples=[2016])
    Region: str = Field(examples=["Riyadh"])
    Engine_Size: Optional[float] = Field(default=None, examples=[2.5])
    Mileage: Optional[float] = Field(default=None, examples=[120000])
    Gear_Type: Optional[str] = Field(default=None, examples=["Automatic"])
    Origin: Optional[str] = Field(default=None, examples=["Saudi"])
    Color: Optional[str] = Field(default=None, examples=["White"])
    Fuel_Type: Optional[str] = Field(default="Gas", examples=["Gas"])


class CarForPrice(Car):
    Options: Optional[str] = Field(default=None, examples=["Full"])


class CarForOptions(Car):
    Price: Optional[float] = Field(default=None, examples=[55000], description="leave empty if the price is negotiable")


def to_frame(car):
    df = pd.DataFrame([car.model_dump()])
    for c in ["Engine_Size", "Mileage", "Price"]:
        if c in df.columns:
            df[c] = df[c].astype(float)          # None -> NaN, the pipeline fills it
    return add_features(df, META["top_types"], META["top_makes"])


@app.get("/")
def health():
    return {"status": "ok", "price_model": META["best_regression"], "options_model": META["best_options"]}


@app.post("/predict/price")
def predict_price(car: CarForPrice):
    X = to_frame(car)[REG_NUM + REG_CAT]
    price = float(np.expm1(price_model.predict(X)[0]))      # the model predicts log(price)
    log.info("price request %s %s %s -> %.0f SAR", car.Make, car.Type, car.Year, price)
    return {"predicted_price_SAR": round(price), "model": META["best_regression"]}


@app.post("/predict/options")
def predict_options(car: CarForOptions):
    cols = CLF_NUM + META["options_cat"]
    X = to_frame(car)[cols]
    label = str(options_model.predict(X)[0])
    out = {"predicted_options": label, "model": META["best_options"]}
    if hasattr(options_model, "predict_proba"):
        proba = options_model.predict_proba(X)[0]
        out["probabilities"] = {str(c): round(float(p), 3) for c, p in zip(options_model.classes_, proba)}
    log.info("options request %s %s %s -> %s", car.Make, car.Type, car.Year, label)
    return out
