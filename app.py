import json
import os
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="GDPulse API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

DATA_DIR = Path(__file__).parent / "data"
VALID_COUNTRIES = ["usa", "canada", "uk", "france", "germany", "italy", "japan"]
VALID_MODEL_TYPES = ["nowcasting", "forecasting_q1", "forecasting_q2", "forecasting_q3", "forecasting_q4"]

_results_cache = {}

def _load_all_results():
    for country in VALID_COUNTRIES:
        _results_cache[country] = {}
        nowcast_path = DATA_DIR / "nowcasting" / f"{country}_nowcasting.json"
        if nowcast_path.exists():
            with open(nowcast_path) as f:
                _results_cache[country]["nowcasting"] = json.load(f)
        for q in range(1, 5):
            key = f"forecasting_q{q}"
            forecast_path = DATA_DIR / "forecasting" / f"{country}_forecasting_q{q}.json"
            if forecast_path.exists():
                with open(forecast_path) as f:
                    _results_cache[country][key] = json.load(f)

def _pick_best_model(models_data):
    best_model = None
    best_rmse = float("inf")
    for name, info in models_data.items():
        rmse = info.get("test_rmse", float("inf"))
        if rmse < best_rmse:
            best_rmse = rmse
            best_model = name
    return best_model or list(models_data.keys())[0]

@app.on_event("startup")
def startup():
    _load_all_results()
    print(f"Loaded results for {len(_results_cache)} countries")

@app.get("/health")
def health():
    return {"status": "ok", "countries": VALID_COUNTRIES, "model_types": VALID_MODEL_TYPES}

@app.get("/models")
def list_models():
    return {"models": VALID_MODEL_TYPES, "countries": VALID_COUNTRIES}

@app.get("/results/{country}/{model_type}")
def get_results(country: str, model_type: str):
    if country not in VALID_COUNTRIES:
        raise HTTPException(status_code=404, detail=f"Country '{country}' not found.")
    if model_type not in VALID_MODEL_TYPES:
        raise HTTPException(status_code=404, detail=f"Model type '{model_type}' not found.")
    models_data = _results_cache.get(country, {}).get(model_type)
    if not models_data:
        raise HTTPException(status_code=404, detail=f"No results for {country}/{model_type}")
    best_model = _pick_best_model(models_data)
    best_info = models_data[best_model]
    return {
        "country": country,
        "model_type": model_type,
        "best_model": best_model,
        "test_r2": best_info.get("test_r2"),
        "test_rmse": best_info.get("test_rmse"),
        "test_mae": best_info.get("test_mae"),
        "data": best_info.get("data", []),
    }

@app.get("/results/{country}/{model_type}/all-models")
def get_all_models_results(country: str, model_type: str):
    if country not in VALID_COUNTRIES:
        raise HTTPException(status_code=404, detail=f"Country '{country}' not found.")
    if model_type not in VALID_MODEL_TYPES:
        raise HTTPException(status_code=404, detail=f"Model type '{model_type}' not found.")
    models_data = _results_cache.get(country, {}).get(model_type)
    if not models_data:
        raise HTTPException(status_code=404, detail=f"No results for {country}/{model_type}")
    best = _pick_best_model(models_data)
    models_list = []
    for name, info in models_data.items():
        models_list.append({"model_name": name, **info})
    models_list.sort(key=lambda m: m.get("test_rmse", float("inf")))
    return {
        "country": country,
        "model_type": model_type,
        "best_model": best,
        "models": models_list,
    }

@app.post("/predict")
def predict(payload: dict):
    country = payload.get("country", "usa")
    model_type = payload.get("model_type", "nowcasting")
    if country not in VALID_COUNTRIES or model_type not in VALID_MODEL_TYPES:
        raise HTTPException(status_code=400, detail="Invalid country or model_type")
    models_data = _results_cache.get(country, {}).get(model_type)
    if not models_data:
        raise HTTPException(status_code=404, detail="No results found")
    best_model = _pick_best_model(models_data)
    best_info = models_data[best_model]
    data = best_info.get("data", [])
    latest = data[-1] if data else {}
    return {
        "model_name": model_type,
        "model_description": f"{best_model} model for {country} {model_type}",
        "country": country,
        "prediction": latest.get("predicted"),
        "actual_gdp": latest.get("actual"),
        "date": latest.get("date"),
        "confidence_interval": {
            "lower": latest.get("lower_95", latest.get("predicted", 0) - 1),
            "upper": latest.get("upper_95", latest.get("predicted", 0) + 1),
            "std_error": 0.5,
        },
        "cached": True,
        "timestamp": "2025-01-01T00:00:00Z",
    }

if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("app:app", host="0.0.0.0", port=port)
