"""FastAPI inference server for the Smart Farm Advisor MLOps platform.

Serves the dashboard UI and exposes real-time inference endpoints for:
1. Crop Suitability (RandomForestClassifier)
2. Smart Irrigation Scheduling (RandomForestRegressor)
3. Plant Disease Prediction (Fine-tuned ResNet18) + Pesticide Recommendation
"""

from __future__ import annotations

import io
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from PIL import Image
from pydantic import BaseModel, Field

ROOT_DIR = Path(__file__).resolve().parent
MODELS_DIR = ROOT_DIR / "models"
CROP_MODEL_PATH = MODELS_DIR / "best_crop_model.joblib"
CROP_METRICS_PATH = MODELS_DIR / "crop_model_comparison.json"
IRRIGATION_MODEL_PATH = MODELS_DIR / "best_irrigation_model.joblib"
IRRIGATION_METRICS_PATH = MODELS_DIR / "irrigation_model_comparison.json"
DISEASE_MODEL_PATH = MODELS_DIR / "resnet18_plantvillage_best.onnx"
DISEASE_META_PATH = MODELS_DIR / "resnet18_metadata.json"
DISEASE_METRICS_PATH = MODELS_DIR / "resnet18_metrics.json"
INDEX_HTML_PATH = ROOT_DIR / "index.html"

app = FastAPI(
    title="Leafy Smart Farm Advisor — MLOps API",
    version="1.0.0",
    description="Cloud-ready inference API for Crop Suitability, Smart Irrigation Scheduling, Plant Disease Detection, and Pesticide Recommendation.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Pesticide & Integrated Pest Management (IPM) Knowledge Base (38 classes)
# ---------------------------------------------------------------------------
def build_pesticide_recommendation(class_name: str) -> dict[str, Any]:
    """Return structured pesticide and IPM guidance for any PlantVillage class."""
    if class_name.endswith("___healthy"):
        crop = class_name.split("___")[0].replace("_", " ")
        return {
            "status": "Healthy",
            "pathogen_type": "None",
            "chemical_treatment": "No pesticide required",
            "active_ingredient": "N/A",
            "dosage": "Maintain balanced NPK fertilization and scheduled irrigation.",
            "organic_alternative": "Periodic neem oil (0.5%) foliar misting for preventive pest deterrence.",
            "safety_note": f"{crop} foliage appears healthy. Continue routine scouting every 5-7 days.",
        }

    rules = [
        ("Apple_scab", "Fungal (Venturia inaequalis)", "Captan 50 WP or Myclobutanil", "Captan / Myclobutanil", "2.0 g/L water every 10-14 days during wet spring weather", "Wettable sulfur (2-3 g/L) + prune fallen infected leaves"),
        ("Black_rot", "Fungal (Botryosphaeria / Guignardia)", "Mancozeb 75 WP or Captan", "Mancozeb / Captan", "2.5 g/L water at 10-14 day intervals", "Copper oxychloride (2.5 g/L) + remove mummified fruit/canes"),
        ("Cedar_apple_rust", "Fungal (Gymnosporangium)", "Myclobutanil 10 WP or Triadimefon", "Myclobutanil", "0.5-1.0 g/L from pink-bud through petal fall", "Sulfur spray (2 g/L) + remove nearby juniper/cedar galls"),
        ("Powdery_mildew", "Fungal (Podosphaera / Erysiphales)", "Sulfur 80 WP or Hexaconazole", "Wettable Sulfur / Hexaconazole", "Sulfur 2.5 g/L or Hexaconazole 1 mL/L every 10 days", "Potassium bicarbonate (5 g/L) or neem oil (3 mL/L)"),
        ("Cercospora_leaf_spot", "Fungal (Cercospora zeae-maydis)", "Azoxystrobin + Propiconazole", "Azoxystrobin + Propiconazole", "1.0 mL/L at early tasseling if lesions appear", "Crop rotation + Trichoderma viride foliar/soil application"),
        ("Common_rust", "Fungal (Puccinia sorghi)", "Mancozeb 75 WP or Propiconazole", "Mancozeb / Propiconazole", "Mancozeb 2.5 g/L or Propiconazole 1 mL/L at first pustules", "Neem oil (3 mL/L) + resistant hybrid selection"),
        ("Northern_Leaf_Blight", "Fungal (Exserohilum turcicum)", "Azoxystrobin or Propiconazole 25 EC", "Azoxystrobin / Propiconazole", "1.0 mL/L water at 14-day intervals", "Bacillus subtilis bio-fungicide + residue incorporation"),
        ("Esca_(Black_Measles)", "Fungal Trunk Complex", "Tebuconazole (trunk/pruning-wound protectant)", "Tebuconazole", "2 mL/L applied to fresh pruning wounds", "Trichoderma atroviride wound paste + remove severely affected vines"),
        ("Leaf_blight_(Isariopsis", "Fungal (Pseudocercospora vitis)", "Copper Oxychloride 50 WP or Mancozeb", "Copper Oxychloride / Mancozeb", "2.5 g/L every 10-12 days during humid weather", "Bordeaux mixture (1%) + canopy airflow pruning"),
        ("Haunglongbing_(Citrus_greening)", "Bacterial (Candidatus Liberibacter — Psyllid vector)", "Imidacloprid 17.8 SL (for Asian Citrus Psyllid vector)", "Imidacloprid / Thiamethoxam", "0.5 mL/L to control psyllid vectors; no direct cure for bacteria", "Kaolin clay / horticultural oil for psyllid suppression + remove infected trees"),
        ("Bacterial_spot", "Bacterial (Xanthomonas spp.)", "Copper Hydroxide + Mancozeb tank mix", "Copper Hydroxide + Mancozeb", "Copper 2.0 g/L + Mancozeb 2.0 g/L every 7-10 days", "Copper soap (octanoate) + avoid overhead irrigation"),
        ("Early_blight", "Fungal (Alternaria solani)", "Chlorothalonil 75 WP or Azoxystrobin", "Chlorothalonil / Azoxystrobin", "Chlorothalonil 2.0 g/L every 7-10 days", "Bacillus subtilis + mulch soil to prevent splash dispersal"),
        ("Late_blight", "Oomycete (Phytophthora infestans)", "Metalaxyl-M + Mancozeb (Ridomil Gold)", "Metalaxyl-M + Mancozeb", "2.5 g/L immediately at first water-soaked lesion; repeat 7 days", "Copper oxychloride (3 g/L) + destroy infected haulms"),
        ("Leaf_scorch", "Fungal (Diplocarpon earlianum)", "Captan 50 WP or Myclobutanil", "Captan / Myclobutanil", "2.0 g/L every 10-14 days post-harvest/early spring", "Remove old infected leaves + drip irrigation"),
        ("Leaf_Mold", "Fungal (Passalora fulva)", "Chlorothalonil or Difenoconazole", "Chlorothalonil / Difenoconazole", "Chlorothalonil 2.0 g/L; improve greenhouse ventilation (<85% RH)", "Potassium bicarbonate + reduce leaf wetness duration"),
        ("Septoria_leaf_spot", "Fungal (Septoria lycopersici)", "Mancozeb 75 WP or Chlorothalonil", "Mancozeb / Chlorothalonil", "2.0-2.5 g/L every 7-10 days from lower canopy upward", "Copper fungicide (2 g/L) + prune lower infected leaves"),
        ("Spider_mites", "Arachnid Pest (Tetranychus urticae)", "Abamectin 1.9 EC or Spiromesifen", "Abamectin / Spiromesifen", "Abamectin 0.5 mL/L targeting leaf undersides", "Neem oil (3-5 mL/L) or predatory mites (Phytoseiulus persimilis)"),
        ("Target_Spot", "Fungal (Corynespora cassiicola)", "Azoxystrobin or Boscalid", "Azoxystrobin", "1.0 mL/L at 10-14 day intervals", "Copper-based protectant + canopy thinning"),
        ("Tomato_Yellow_Leaf_Curl_Virus", "Viral (TYLCV — Whitefly vector)", "Thiamethoxam 25 WG or Spiromesifen (for whitefly vector)", "Thiamethoxam / Acetamiprid", "0.3-0.5 g/L to suppress Bemisia tabaci whiteflies", "Yellow sticky traps + neem oil (3 mL/L) + rogue infected plants"),
        ("Tomato_mosaic_virus", "Viral (ToMV — Mechanical/Seed)", "No chemical cure (virucide/vector control not effective)", "N/A (Sanitation & Resistant Cultivars)", "Remove and destroy infected plants; sanitize tools with 10% trisodium phosphate", "Milk/whey hand-wash during pruning + certified virus-free seed"),
    ]

    for key, pathogen, chem, ingredient, dosage, organic in rules:
        if key in class_name:
            return {
                "status": "Infected",
                "pathogen_type": pathogen,
                "chemical_treatment": chem,
                "active_ingredient": ingredient,
                "dosage": dosage,
                "organic_alternative": organic,
                "safety_note": "Observe pre-harvest interval (PHI) and wear PPE during spraying.",
            }

    return {
        "status": "Infected",
        "pathogen_type": "Fungal / Foliar Pathogen",
        "chemical_treatment": "Broad-spectrum Copper Oxychloride 50 WP or Mancozeb 75 WP",
        "active_ingredient": "Copper Oxychloride / Mancozeb",
        "dosage": "2.0-2.5 g/L water every 10 days",
        "organic_alternative": "Neem oil (3 mL/L) + remove heavily infected leaves",
        "safety_note": "Observe label PHI and wear protective gloves/mask.",
    }


# ---------------------------------------------------------------------------
# Model Registry (Loaded once at startup)
# ---------------------------------------------------------------------------
class ModelRegistry:
    crop_bundle: dict[str, Any] | None = None
    irrigation_bundle: dict[str, Any] | None = None
    disease_session: ort.InferenceSession | None = None
    disease_classes: list[str] = []
    disease_mean: np.ndarray = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    disease_std: np.ndarray = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    device: str = "cpu"
    metrics_summary: dict[str, Any] = {}


registry = ModelRegistry()


def preprocess_disease_image(image: Image.Image, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Resize(256), CenterCrop(224), and ImageNet-normalize an RGB image for ResNet18 ONNX."""
    w, h = image.size
    if w < h:
        new_w, new_h = 256, int(round(256 * h / w))
    else:
        new_w, new_h = int(round(256 * w / h)), 256
    image = image.resize((new_w, new_h), Image.Resampling.BILINEAR)
    left = (new_w - 224) // 2
    top = (new_h - 224) // 2
    image = image.crop((left, top, left + 224, top + 224))
    arr = np.asarray(image, dtype=np.float32) / 255.0
    arr = (arr - mean) / std
    arr = np.transpose(arr, (2, 0, 1))
    return np.expand_dims(arr, axis=0)


@app.on_event("startup")
def load_models() -> None:
    """Load all three trained models and comparison metrics into memory."""
    if CROP_MODEL_PATH.exists():
        registry.crop_bundle = joblib.load(CROP_MODEL_PATH)
    if IRRIGATION_MODEL_PATH.exists():
        registry.irrigation_bundle = joblib.load(IRRIGATION_MODEL_PATH)

    if DISEASE_MODEL_PATH.exists() and DISEASE_META_PATH.exists():
        meta = json.loads(DISEASE_META_PATH.read_text(encoding="utf-8"))
        registry.disease_classes = meta["class_names"]
        registry.disease_mean = np.array(meta.get("imagenet_mean", [0.485, 0.456, 0.406]), dtype=np.float32)
        registry.disease_std = np.array(meta.get("imagenet_std", [0.229, 0.224, 0.225]), dtype=np.float32)
        registry.disease_session = ort.InferenceSession(
            str(DISEASE_MODEL_PATH),
            providers=["CPUExecutionProvider"],
        )

    for key, path in [
        ("crop", CROP_METRICS_PATH),
        ("irrigation", IRRIGATION_METRICS_PATH),
        ("disease", DISEASE_METRICS_PATH),
    ]:
        if path.exists():
            registry.metrics_summary[key] = json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Request Schemas
# ---------------------------------------------------------------------------
class CropRequest(BaseModel):
    N: float = Field(..., ge=0, le=300)
    P: float = Field(..., ge=0, le=300)
    K: float = Field(..., ge=0, le=300)
    temperature: float = Field(..., ge=-10, le=60)
    humidity: float = Field(..., ge=0, le=100)
    ph: float = Field(..., ge=0, le=14)
    rainfall: float = Field(..., ge=0, le=1000)


class IrrigationRequest(BaseModel):
    rzsm: float = Field(..., ge=0.0, le=1.0, description="Root Zone Soil Moisture (m3/m3)")
    rzsm_lag1: float | None = Field(default=None, ge=0.0, le=1.0)
    rzsm_3d_mean: float | None = Field(default=None, ge=0.0, le=1.0)
    temp_mean: float = 27.5
    temp_max: float = 33.0
    temp_min: float = 21.0
    humidity_mean: float = 62.0
    wind_speed_max: float = 12.0
    solar_radiation: float = 19.5
    precipitation: float = 0.0
    precip_3d_sum: float | None = None
    et0_fao: float = 4.8
    month: int | None = Field(default=None, ge=1, le=12)
    day_of_year: int | None = Field(default=None, ge=1, le=366)
    lat: float = 18.52
    lon: float = 73.86
    crop: str = "wheat"


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.get("/", include_in_schema=False)
def serve_dashboard() -> FileResponse:
    if not INDEX_HTML_PATH.exists():
        raise HTTPException(status_code=404, detail="index.html not found")
    return FileResponse(INDEX_HTML_PATH)


@app.get("/api/health")
def health() -> dict[str, Any]:
    crop_m = registry.metrics_summary.get("crop", {})
    irrig_m = registry.metrics_summary.get("irrigation", {})
    dis_m = registry.metrics_summary.get("disease", {})
    return {
        "status": "healthy",
        "device": str(registry.device),
        "models": {
            "crop_suitability": {
                "loaded": registry.crop_bundle is not None,
                "algorithm": registry.crop_bundle["model_name"] if registry.crop_bundle else None,
                "test_accuracy": crop_m.get("comparison", [{}])[0].get("test_accuracy") if crop_m.get("comparison") else None,
            },
            "irrigation_scheduling": {
                "loaded": registry.irrigation_bundle is not None,
                "algorithm": registry.irrigation_bundle["model_name"] if registry.irrigation_bundle else None,
                "test_rmse_mm": irrig_m.get("comparison", [{}])[0].get("test_rmse_mm") if irrig_m.get("comparison") else None,
                "test_r2": irrig_m.get("comparison", [{}])[0].get("test_r2") if irrig_m.get("comparison") else None,
                "supported_crops": list(registry.irrigation_bundle["crop_encoder"].classes_) if registry.irrigation_bundle else [],
            },
            "plant_disease": {
                "loaded": registry.disease_session is not None,
                "algorithm": "ResNet18 (Transfer Learning)",
                "num_classes": len(registry.disease_classes),
                "test_accuracy": dis_m.get("test_accuracy"),
                "test_macro_f1": dis_m.get("test_macro_f1"),
            },
        },
    }


@app.post("/api/predict/crop")
def predict_crop(req: CropRequest) -> dict[str, Any]:
    if registry.crop_bundle is None:
        raise HTTPException(status_code=503, detail="Crop suitability model not loaded.")

    bundle = registry.crop_bundle
    features = np.array([[req.N, req.P, req.K, req.temperature, req.humidity, req.ph, req.rainfall]], dtype=np.float64)
    probs = bundle["model"].predict_proba(features)[0]
    top_idx = np.argsort(probs)[::-1][:3]
    classes = bundle["label_encoder"].classes_

    recommendations = [
        {"crop": str(classes[i]), "confidence": round(float(probs[i]) * 100, 2)}
        for i in top_idx
    ]
    return {
        "model": bundle["model_name"],
        "recommended_crop": recommendations[0]["crop"],
        "confidence_pct": recommendations[0]["confidence"],
        "top_3": recommendations,
    }


@app.post("/api/predict/irrigation")
def predict_irrigation(req: IrrigationRequest) -> dict[str, Any]:
    if registry.irrigation_bundle is None:
        raise HTTPException(status_code=503, detail="Irrigation scheduling model not loaded.")

    bundle = registry.irrigation_bundle
    encoder = bundle["crop_encoder"]
    crop_key = req.crop.lower().strip()
    if crop_key not in encoder.classes_:
        crop_key = str(encoder.classes_[0])
    crop_encoded = int(encoder.transform([crop_key])[0])

    now = datetime.now()
    month = req.month or now.month
    day_of_year = req.day_of_year or now.timetuple().tm_yday
    rzsm_lag1 = req.rzsm if req.rzsm_lag1 is None else req.rzsm_lag1
    rzsm_3d_mean = req.rzsm if req.rzsm_3d_mean is None else req.rzsm_3d_mean
    precip_3d_sum = req.precipitation if req.precip_3d_sum is None else req.precip_3d_sum

    row = {
        "rzsm": req.rzsm,
        "rzsm_lag1": rzsm_lag1,
        "rzsm_3d_mean": rzsm_3d_mean,
        "rzsm_delta_1d": req.rzsm - rzsm_lag1,
        "temp_mean": req.temp_mean,
        "temp_max": req.temp_max,
        "temp_min": req.temp_min,
        "humidity_mean": req.humidity_mean,
        "wind_speed_max": req.wind_speed_max,
        "solar_radiation": req.solar_radiation,
        "precipitation": req.precipitation,
        "precip_3d_sum": precip_3d_sum,
        "et0_fao": req.et0_fao,
        "month": month,
        "day_of_year": day_of_year,
        "lat": req.lat,
        "lon": req.lon,
        "crop_encoded": crop_encoded,
    }
    x_arr = np.array([[row[col] for col in bundle["feature_names"]]], dtype=np.float64)
    pred_mm = max(0.0, float(bundle["model"].predict(x_arr)[0]))

    if pred_mm < 2.0:
        action = "Hold — Adequate Soil Moisture"
        urgency = "optimal"
    elif pred_mm < 20.0:
        action = "Light Supplemental Irrigation"
        urgency = "moderate"
    else:
        action = "Irrigate Now — High Water Deficit"
        urgency = "high"

    return {
        "model": bundle["model_name"],
        "crop_used": crop_key,
        "irrigation_req_mm": round(pred_mm, 2),
        "liters_per_sqm": round(pred_mm, 2),
        "schedule_action": action,
        "urgency": urgency,
    }


@app.post("/api/predict/disease")
async def predict_disease(file: UploadFile = File(...)) -> dict[str, Any]:
    if registry.disease_session is None:
        raise HTTPException(status_code=503, detail="Plant disease model not loaded.")

    content = await file.read()
    try:
        image = Image.open(io.BytesIO(content)).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}") from exc

    tensor = preprocess_disease_image(image, registry.disease_mean, registry.disease_std)
    logits = registry.disease_session.run(["logits"], {"input": tensor})[0][0]
    exp_logits = np.exp(logits - np.max(logits))
    probs = exp_logits / np.sum(exp_logits)

    top_idx = np.argsort(probs)[::-1][:3]
    top_predictions = [
        {
            "class_name": registry.disease_classes[i],
            "display_name": registry.disease_classes[i].replace("___", " — ").replace("_", " "),
            "confidence_pct": round(float(probs[i]) * 100, 2),
        }
        for i in top_idx
    ]
    primary_class = top_predictions[0]["class_name"]
    pesticide = build_pesticide_recommendation(primary_class)

    return {
        "model": "ResNet18 (ImageNet Pretrained + Fine-Tuned)",
        "primary_prediction": top_predictions[0],
        "top_3": top_predictions,
        "pesticide_recommendation": pesticide,
    }
