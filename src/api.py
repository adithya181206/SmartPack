"""FastAPI application exposing the packaging recommender, datasets, and feedback loop."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ai_assistant import (
    answer_packaging_question,
    extract_food_parameters_from_audio,
    extract_food_parameters_from_text,
    generate_ai_consultant_report,
    is_gemini_configured,
    transcribe_voice_question,
)
from feedback import append_feedback_log, load_feedback_logs
from recommender import MODEL_PATH, PRESET_COMMODITIES, FoodCommodityInput, PackagingRecommender, get_material_image_url
from train_model import train_and_evaluate

STATIC_DIR = Path(__file__).resolve().parent / "static"
METRICS_PATH = MODEL_PATH.parent / "metrics.json"

app = FastAPI(
    title="SmartPack AI — Intelligent Food Packaging Recommendation System",
    description="Hybrid ML + packaging-science recommender powered by Food-Pack-Mapper and Swiss FCD datasets.",
    version="2.0.0",
)

recommender = PackagingRecommender()


class RecommendRequest(BaseModel):
    commodity_name: str = Field(..., min_length=1, max_length=140)
    commodity_category: str = "auto"
    moisture_content_pct: float = Field(10.0, ge=0.0, le=100.0)
    fat_oil_content_pct: float = Field(5.0, ge=0.0, le=100.0)
    ph: float = Field(6.0, ge=1.0, le=14.0)
    respiration_rate: Literal["none", "low", "medium", "high", "very_high"] = "none"
    desired_shelf_life_days: int = Field(90, ge=1, le=1095)
    storage_temp_c: float = Field(25.0, ge=-45.0, le=60.0)
    storage_type: Literal["ambient", "chilled", "frozen"] = "ambient"
    relative_humidity_pct: float = Field(60.0, ge=5.0, le=100.0)
    transportation_conditions: Literal["local_gentle", "regional_standard", "long_distance_rough"] = "regional_standard"
    sustainability_preference: Literal["balanced", "eco_first", "performance_first", "cost_optimized"] = "balanced"
    pack_weight_g: float = Field(250.0, ge=1.0, le=2_000_000.0)
    batch_quantity: int = Field(1000, ge=1, le=100_000_000)
    top_k: int = Field(6, ge=1, le=15)


class BatchRecommendRequest(BaseModel):
    items: list[RecommendRequest] = Field(..., min_length=1, max_length=500)
    top_k: int = Field(3, ge=1, le=10)


class FeedbackRequest(BaseModel):
    commodity_name: str = Field(..., min_length=1, max_length=140)
    commodity_category: str = "auto"
    moisture_content_pct: float = Field(10.0, ge=0.0, le=100.0)
    fat_oil_content_pct: float = Field(5.0, ge=0.0, le=100.0)
    ph: float = Field(6.0, ge=1.0, le=14.0)
    respiration_rate: Literal["none", "low", "medium", "high", "very_high"] = "none"
    desired_shelf_life_days: int = Field(90, ge=1, le=1095)
    storage_temp_c: float = Field(25.0, ge=-45.0, le=60.0)
    storage_type: Literal["ambient", "chilled", "frozen"] = "ambient"
    relative_humidity_pct: float = Field(60.0, ge=5.0, le=100.0)
    transportation_conditions: Literal["local_gentle", "regional_standard", "long_distance_rough"] = "regional_standard"
    material_id: str = Field(..., min_length=1)
    material_name: str = ""
    observed_shelf_life_days: int = Field(..., ge=1, le=1500)
    moisture_issue: Literal["none", "mild", "severe"] = "none"
    oxidation_issue: Literal["none", "mild", "severe"] = "none"
    expert_label: Literal["Suitable", "Conditional", "Unsuitable"] = "Suitable"
    notes: str = ""


@app.get("/")
def serve_ui() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html", headers={"Cache-Control": "no-store"})


@app.get("/api/health")
def health() -> dict[str, object]:
    return {
        "status": "ok",
        "materials_loaded": len(recommender.materials),
        "foods_loaded": len(recommender.food_commodities),
        "git_observations_loaded": len(recommender.observations),
        "feedback_logs_count": len(load_feedback_logs()),
        "model_active": recommender.model is not None,
        "gemini_ai_active": is_gemini_configured(),
    }


class AIParseRequest(BaseModel):
    description: str = Field(..., min_length=2, max_length=600)


class AIVoiceParseRequest(BaseModel):
    audio_base64: str = Field(..., min_length=16, max_length=12_000_000)
    mime_type: str = "audio/webm"
    language_hint: str = "auto"


class AIAdviseRequest(BaseModel):
    analysis_result: dict[str, Any]
    audience: str = "general"
    language: str = "English"


class AIChatRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=500)
    analysis_result: dict[str, Any] | None = None
    language: str = "English"


@app.post("/api/ai/parse-query")
def ai_parse_query(req: AIParseRequest) -> dict[str, object]:
    return extract_food_parameters_from_text(req.description)


@app.post("/api/ai/parse-voice")
def ai_parse_voice(req: AIVoiceParseRequest) -> dict[str, object]:
    return extract_food_parameters_from_audio(
        req.audio_base64,
        mime_type=req.mime_type,
        language_hint=req.language_hint,
    )


@app.post("/api/ai/transcribe-question")
def ai_transcribe_question(req: AIVoiceParseRequest) -> dict[str, object]:
    return transcribe_voice_question(
        req.audio_base64,
        mime_type=req.mime_type,
        language_hint=req.language_hint,
    )


@app.post("/api/ai/advise")
def ai_advise(req: AIAdviseRequest) -> dict[str, object]:
    return generate_ai_consultant_report(req.analysis_result, audience=req.audience, language=req.language)


@app.post("/api/ai/chat")
def ai_chat(req: AIChatRequest) -> dict[str, object]:
    return answer_packaging_question(req.question, analysis_result=req.analysis_result, language=req.language)


@app.get("/api/presets")
def get_presets() -> dict[str, object]:
    return {
        "presets": PRESET_COMMODITIES,
        "git_food_requirements": recommender.food_reqs,
    }


@app.get("/api/foods")
def get_foods(
    search: str | None = Query(None),
    category: str | None = Query(None),
    storage_type: str | None = Query(None),
    limit: int = Query(50, ge=1, le=2000),
    offset: int = Query(0, ge=0),
) -> dict[str, object]:
    items = list(recommender.food_commodities)
    if category:
        items = [f for f in items if f["commodity_category"] == category]
    if storage_type:
        items = [f for f in items if f["storage_type"] == storage_type]
    if search:
        q = search.lower()
        items = [
            f for f in items
            if q in str(f["commodity_name"]).lower()
            or q in str(f["source_category"]).lower()
            or q in str(f.get("aliases", "")).lower()
            or q in str(f.get("data_source", "")).lower()
        ]
    off = offset if isinstance(offset, int) else 0
    lim = limit if isinstance(limit, int) else 50
    return {
        "total_catalog_foods": len(recommender.food_commodities),
        "matched_count": len(items),
        "offset": off,
        "limit": lim,
        "foods": items[off : off + lim],
    }


@app.get("/api/materials")
def get_materials(
    source: str | None = Query(None),
    sustainable_only: bool = Query(False),
    search: str | None = Query(None),
) -> dict[str, object]:
    items = list(recommender.materials)
    if source:
        items = [m for m in items if source.lower() in str(m["source"]).lower()]
    if sustainable_only:
        items = [m for m in items if m["sustainable"]]
    if search:
        q = search.lower()
        items = [
            m for m in items
            if q in str(m["display_name"]).lower()
            or q in str(m["base_material"]).lower()
            or q in str(m["category"]).lower()
        ]
    items = [{**m, "image_url": get_material_image_url(m)} for m in items]
    return {"count": len(items), "materials": items}


@app.get("/api/observations")
def get_observations(
    material: str | None = Query(None),
    limit: int = Query(100, ge=1, le=1000),
    offset: int = Query(0, ge=0),
) -> dict[str, object]:
    items = list(recommender.observations)
    if material:
        q = material.lower()
        items = [o for o in items if q in str(o["base_material"]).lower()]
    off = offset if isinstance(offset, int) else 0
    lim = limit if isinstance(limit, int) else 100
    return {
        "total_cleaned_observations": len(recommender.observations),
        "matched_count": len(items),
        "offset": off,
        "limit": lim,
        "observations": items[off : off + lim],
    }


@app.get("/api/metrics")
def get_metrics() -> dict[str, object]:
    if not METRICS_PATH.exists():
        return {"available": False}
    return {"available": True, **json.loads(METRICS_PATH.read_text(encoding="utf-8"))}


@app.post("/api/recommend")
def recommend_packaging(req: RecommendRequest) -> dict[str, object]:
    food = FoodCommodityInput(
        commodity_name=req.commodity_name,
        commodity_category=req.commodity_category,
        moisture_content_pct=req.moisture_content_pct,
        fat_oil_content_pct=req.fat_oil_content_pct,
        ph=req.ph,
        respiration_rate=req.respiration_rate,
        desired_shelf_life_days=req.desired_shelf_life_days,
        storage_temp_c=req.storage_temp_c,
        storage_type=req.storage_type,
        relative_humidity_pct=req.relative_humidity_pct,
        transportation_conditions=req.transportation_conditions,
        sustainability_preference=req.sustainability_preference,
        pack_weight_g=req.pack_weight_g,
        batch_quantity=req.batch_quantity,
    )
    return recommender.recommend(food, top_k=req.top_k)


@app.post("/api/recommend/batch")
def recommend_batch(req: BatchRecommendRequest) -> dict[str, object]:
    foods = [
        FoodCommodityInput(
            commodity_name=item.commodity_name,
            commodity_category=item.commodity_category,
            moisture_content_pct=item.moisture_content_pct,
            fat_oil_content_pct=item.fat_oil_content_pct,
            ph=item.ph,
            respiration_rate=item.respiration_rate,
            desired_shelf_life_days=item.desired_shelf_life_days,
            storage_temp_c=item.storage_temp_c,
            storage_type=item.storage_type,
            relative_humidity_pct=item.relative_humidity_pct,
            transportation_conditions=item.transportation_conditions,
            sustainability_preference=item.sustainability_preference,
            pack_weight_g=item.pack_weight_g,
            batch_quantity=item.batch_quantity,
        )
        for item in req.items
    ]
    return recommender.recommend_batch(foods, top_k=req.top_k)


@app.get("/api/feedback")
def get_feedback() -> dict[str, object]:
    logs = load_feedback_logs()
    return {"count": len(logs), "logs": list(reversed(logs))}


@app.post("/api/feedback")
def post_feedback(req: FeedbackRequest) -> dict[str, object]:
    saved = append_feedback_log(req.model_dump())
    return {"status": "saved", "record": saved}


@app.post("/api/retrain")
def retrain_model() -> dict[str, object]:
    summary = train_and_evaluate()
    recommender.reload_model()
    return {"status": "retrained", "metrics": summary}


if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
