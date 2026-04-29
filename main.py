# ============================================================
#  main.py — Kutto ML Service (FastAPI) — Ensemble Edition
#  Run: uvicorn main:app --host 0.0.0.0 --port 8000
# ============================================================

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Optional, List
import joblib, json
import numpy as np
import pandas as pd

# ── Load models and artifacts ────────────────────────────────
rf_model = joblib.load("model/kutto_rf_model.pkl")
et_model = joblib.load("model/kutto_et_model.pkl")

# Try to load CatBoost model, but fall back if it's None/empty
try:
    cb_model = joblib.load("model/kutto_cb_model.pkl")
    # CatBoost models have predict_proba but not estimators_
    cb_model_available = cb_model is not None and hasattr(cb_model, 'predict_proba')
except:
    cb_model = None
    cb_model_available = False

products = pd.read_json("model/products.json")

with open("model/metadata.json") as f:
    meta = json.load(f)

FEATURE_COLS   = meta["feature_cols"]
ALL_CATEGORIES = meta["categories"]
SIZE_ORDER     = meta["size_order"]
ENERGY_ORDER   = meta["energy_order"]

REASON_TEMPLATES = {
    "FOOD_DRY":          "Dry kibble supports balanced daily nutrition for {size} {species} pets.",
    "FOOD_WET":          "Wet food provides extra hydration and is easier to digest.",
    "FOOD_PRESCRIPTION": "Prescription diet formulated for pets with chronic conditions.",
    "SUPPLEMENT":        "Supplements support joint, kidney, or metabolic health needs.",
    "MEDICATION":        "Recommended based on active medications or detected conditions.",
    "HYGIENE":           "Hygiene products help manage skin allergies or dental health.",
    "ACCESSORY":         "Essential accessory for enrichment, feeding, or comfort.",
}

SIZE_LABELS    = {"SMALL": "small", "MEDIUM": "medium", "LARGE": "large", "EXTRA_LARGE": "extra-large"}
SPECIES_LABELS = {1: "cat", 2: "dog", 3: "rabbit", 4: "bird", 5: "turtle"}

app = FastAPI(
    title="Kutto Pet Recommendation API",
    description="Predicts which pet products match a pet — ensemble of RF + ExtraTrees + CatBoost.",
    version="2.0.0"
)


# ── Schemas ──────────────────────────────────────────────────
class PetHealthStatus(BaseModel):
    weight_kg:             float     = 5.0
    meal_frequency:        int       = 2
    daily_calories_target: int       = 300
    vaccinated:            bool      = False
    sterilized:            bool      = False
    medications:           List[str] = []
    chronic_conditions:    List[str] = ["NONE"]

class PetRequest(BaseModel):
    species_id:         int
    size:               str  = "SMALL"
    energy_level:       str  = "MEDIUM"
    age_months:         int  = 12
    friendly_with_dogs: bool = True
    friendly_with_cats: bool = True
    friendly_children:  bool = True
    pet_health_status:  PetHealthStatus
    top_n:              int  = 5

class ProductRecommendation(BaseModel):
    product_id:      int
    name:            str
    category:        str
    price:           float
    relevance_score: float
    reason:          str

class RecommendationResponse(BaseModel):
    recommendations:      List[ProductRecommendation]
    predicted_categories: List[str]


# ── Helpers ──────────────────────────────────────────────────
def build_feature_dict(req: PetRequest) -> dict:
    health     = req.pet_health_status
    conditions = health.chronic_conditions
    return {
        "species_id":            req.species_id,
        "size_enc":              SIZE_ORDER.get(req.size, 0),
        "energy_enc":            ENERGY_ORDER.get(req.energy_level, 1),
        "age_months":            req.age_months,
        "weight_kg":             health.weight_kg,
        "meal_frequency":        health.meal_frequency,
        "daily_calories_target": health.daily_calories_target,
        "vaccinated":            int(health.vaccinated),
        "sterilized":            int(health.sterilized),
        "has_medications":       int(len(health.medications) > 0),
        "cond_none":             int("NONE" in conditions),
        "cond_diabetes":         int("DIABETES" in conditions),
        "cond_obesity":          int("OBESITY" in conditions),
        "cond_respiratory":      int("RESPIRATORY_ISSUE" in conditions),
        "cond_arthritis":        int("ARTHRITIS" in conditions),
        "cond_skin_allergy":     int("SKIN_ALLERGY" in conditions),
        "cond_dental":           int("DENTAL_DISEASE" in conditions),
        "cond_kidney":           int("KIDNEY_DISEASE" in conditions),
        "cond_epilepsy":         int("EPILEPSY" in conditions),
        "cond_heart":            int("HEART_DISEASE" in conditions),
        "friendly_dogs":         int(req.friendly_with_dogs),
        "friendly_cats":         int(req.friendly_with_cats),
        "friendly_children":     int(req.friendly_children),
        # keep raw size/species for reason generation
        "_size":       req.size,
        "_species_id": req.species_id,
    }


def extract_proba(m, x: np.ndarray) -> dict:
    """
    Safely extract class-1 probabilities from a MultiOutputClassifier.
    Handles the case where an estimator was trained on only one class.
    """
    pl = m.predict_proba(x)
    out = {}
    for i, cat in enumerate(ALL_CATEGORIES):
        estimator = m.estimators_[i]
        classes   = estimator.classes_
        proba     = pl[i][0]  # shape: (n_classes,)

        if len(classes) == 1:
            # Only one class seen during training
            out[cat] = 1.0 if int(classes[0]) == 1 else 0.0
        else:
            # Normal binary case: find index of class 1 explicitly
            try:
                idx_of_1 = list(classes).index(1)
                out[cat] = float(proba[idx_of_1])
            except ValueError:
                out[cat] = 0.0
    return out


def get_ensemble_proba(feat_dict: dict) -> dict:
    x = np.array([[feat_dict.get(col, 0) for col in FEATURE_COLS]])

    rf_p = extract_proba(rf_model, x)
    et_p = extract_proba(et_model, x)

    if cb_model_available and cb_model is not None:
        try:
            cb_p = extract_proba(cb_model, x)
            return {cat: round((rf_p[cat] + et_p[cat] + cb_p[cat]) / 3, 4) for cat in ALL_CATEGORIES}
        except Exception:
            # CatBoost failed at inference — fall back to RF + ET
            pass

    return {cat: round((rf_p[cat] + et_p[cat]) / 2, 4) for cat in ALL_CATEGORIES}


def make_reason(cat: str, feat_dict: dict) -> str:
    size    = SIZE_LABELS.get(feat_dict.get("_size", ""), "pet")
    species = SPECIES_LABELS.get(feat_dict.get("_species_id", 0), "pet")
    return REASON_TEMPLATES.get(cat, "Recommended based on pet health profile.").format(
        size=size, species=species
    )


# ── Endpoints ────────────────────────────────────────────────
@app.get("/health")
def health_check():
    return {"status": "ok", "model": meta["model_type"]}


@app.post("/predict", response_model=RecommendationResponse)
def predict(req: PetRequest):
    try:
        feat       = build_feature_dict(req)
        proba_dict = get_ensemble_proba(feat)

        # Debug: log all category scores
        print("DEBUG proba_dict:", proba_dict)

        predicted_cats = [c for c, s in proba_dict.items() if s > 0.5]
        print("DEBUG predicted_cats:", predicted_cats)

        # Fallback: if no category passes threshold, take top 2
        if not predicted_cats:
            print("WARNING: No category exceeded 0.5 threshold — using top 2 by score")
            predicted_cats = sorted(proba_dict, key=lambda c: -proba_dict[c])[:2]

        # Collect all matching products across predicted categories
        raw = []
        for cat in sorted(predicted_cats, key=lambda c: -proba_dict[c]):
            matching = products[
                (products["category"] == cat) &
                (
                    (products["target_species_id"] == req.species_id) |
                    (products["target_species_id"].isna())
                )
            ]
            if matching.empty:
                matching = products[products["category"] == cat]

            for _, prod in matching.iterrows():
                raw.append({
                    "product_id":      int(prod["product_id"]),
                    "name":            prod["name"],
                    "category":        cat,
                    "price":           float(prod["price"]),
                    "relevance_score": round(proba_dict[cat], 3),
                    "reason":          make_reason(cat, feat),
                })

        # Deduplication: keep highest score per name (prefer lower price on tie)
        seen = {}
        for item in raw:
            key = item["name"]
            if key not in seen:
                seen[key] = item
            else:
                existing = seen[key]
                if (item["relevance_score"], -item["price"]) > \
                   (existing["relevance_score"], -existing["price"]):
                    seen[key] = item

        deduped = sorted(seen.values(), key=lambda x: (-x["relevance_score"], x["price"]))

        # Return exactly top_n
        results = [
            ProductRecommendation(**item)
            for item in deduped[:req.top_n]
        ]

        return RecommendationResponse(
            recommendations      = results,
            predicted_categories = predicted_cats
        )

    except Exception as e:
        import traceback
        traceback.print_exc()  # Full traceback printed in FastAPI terminal
        raise HTTPException(status_code=500, detail=str(e))