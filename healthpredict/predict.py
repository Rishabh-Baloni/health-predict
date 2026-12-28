"""Load the trained models and turn filled-in values into a result."""

from dataclasses import dataclass
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from healthpredict.fields import Number

ROOT = Path(__file__).resolve().parent.parent
FILES = {
    "kidney": "models/kidney/kidney_extratrees",
    "liver": "models/liver/liver_randomforest",
    "parkinsons": "models/parkinsons/parkinsons_xgboost",
}
# The model must be at least this sure, or the result is "Not clear". Below 70% the
# liver model was right only about half the time on patients it had never seen.
SURE = 0.70


@dataclass(frozen=True)
class Result:
    state: str              # "signs", "none" or "unclear"
    score: float            # 0 to 1, chance of disease according to the model
    reasons: tuple = ()     # values that made us hold back a "no signs" result


@st.cache_resource(show_spinner=False)
def load(check_key):
    base = ROOT / FILES[check_key]
    return tuple(joblib.load(f"{base}_{part}.pkl") for part in ("basic", "scaler", "features"))


def disease_scores(check_key, table):
    """Chance of disease for each row. `table` needs the training column names."""
    model, scaler, columns = load(check_key)
    chances = model.predict_proba(scaler.transform(table[columns].astype(float)))
    if check_key == "kidney":
        # Three training labels: "ckd", "ckd" with a stray tab, and "notckd".
        return chances[:, 0] + chances[:, 1]
    return chances[:, 1]


def state_for(score):
    if score >= SURE:
        return "signs"
    if score <= 1 - SURE:
        return "none"
    return "unclear"


def predict(check, values):
    row = {}
    for f in check.fields:
        value = values[f.key]
        row[f.column] = value if isinstance(f, Number) else f.options[value]
    score = float(disease_scores(check.key, pd.DataFrame([row]))[0])
    state = state_for(score)
    reasons = kidney_warnings(values) if check.key == "kidney" and state == "none" else ()
    return Result("unclear" if reasons else state, score, reasons)


def kidney_warnings(v):
    """High creatinine is never called "no signs". Other warning values are listed with it."""
    if v["sc"] < 1.8:
        return ()
    others = [
        (v["bu"] >= 50, "high blood urea"),
        (int(v["al"]) >= 3, "a lot of albumin in urine"),
        (v["rbc"] == "Abnormal", "abnormal red blood cells in urine"),
        (v["pc"] == "Abnormal", "abnormal pus cells"),
        (v["pcc"] == "Present", "pus cell clumps"),
        (v["pe"] == "Yes", "swollen feet or ankles"),
        (v["ane"] == "Yes", "anemia"),
    ]
    return ("high creatinine", *(text for hit, text in others if hit))


@st.cache_data(show_spinner=False)
def healthy_voice_ranges():
    """Middle 90% of the healthy recordings for each voice measurement."""
    data = pd.read_csv(ROOT / "data/parkinsons_disease/parkinsons.data")
    healthy = data[data["status"] == 0].drop(columns=["name", "status"])
    spread = healthy.quantile([0.05, 0.95])
    return {column: (float(spread[column].iloc[0]), float(spread[column].iloc[1])) for column in spread}


def usual_range(check, f):
    if check.key == "parkinsons":
        return healthy_voice_ranges()[f.column]
    return f.usual


def judge(check, f, value):
    """"High", "Low", "Usual", "Abnormal"... or None when there is nothing to compare."""
    if value is None:
        return None
    if isinstance(f, Number):
        usual = usual_range(check, f)
        if usual is None:
            return None
        return "Low" if value < usual[0] else "High" if value > usual[1] else check.range_word.capitalize()
    if not f.judged:
        return None
    if value not in f.flagged:
        return check.range_word.capitalize()
    return value if not value.isdigit() else "High"
