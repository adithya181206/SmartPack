"""Gemini AI assistant layer for natural-language input, consultant guidance, and Q&A.

Grounded strictly on the local Random Forest + packaging-science recommender
outputs, with automatic fallback when offline or unconfigured.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = PROJECT_ROOT / ".env"

VALID_CATEGORIES = {
    "auto",
    "fresh_produce",
    "bakery",
    "cheese_dairy",
    "fresh_meat",
    "processed_meat_map",
    "nuts_oily_snacks",
    "dry_hygroscopic_powder",
    "spices_coffee_tea",
    "sauces_pickles_oils",
    "baby_food",
    "grains_legumes",
}
VALID_RESPIRATION = {"none", "low", "medium", "high", "very_high"}
VALID_STORAGE = {"ambient", "chilled", "frozen"}
VALID_TRANSPORT = {"local_gentle", "regional_standard", "long_distance_rough"}
VALID_PREFS = {"balanced", "eco_first", "performance_first", "cost_optimized"}


def _get_gemini_config() -> tuple[str, str]:
    load_dotenv(ENV_PATH, override=True)
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    model = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash"
    return key, model


def is_gemini_configured() -> bool:
    key, _ = _get_gemini_config()
    return bool(key)


def _parse_json_response(raw_txt: str) -> dict[str, Any]:
    txt = raw_txt.strip()
    if txt.startswith("```"):
        lines = txt.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        txt = "\n".join(lines).strip()
    parsed = json.loads(txt)
    if isinstance(parsed, list) and parsed and isinstance(parsed[0], dict):
        return parsed[0]
    if isinstance(parsed, dict):
        return parsed
    raise ValueError("Expected JSON object from Gemini response.")


def _call_gemini(
    prompt: str,
    json_mode: bool = False,
    timeout: int = 30,
    inline_parts: list[dict[str, Any]] | None = None,
) -> str:
    key, primary_model = _get_gemini_config()
    if not key:
        raise RuntimeError("GEMINI_API_KEY is not configured.")

    models_to_try: list[str] = []
    for m in (primary_model, "gemini-3-flash-preview", "gemini-3.1-flash-lite-preview"):
        if m and m not in models_to_try:
            models_to_try.append(m)

    parts: list[dict[str, Any]] = [{"text": prompt}]
    if inline_parts:
        parts.extend(inline_parts)

    last_exc: Exception | None = None
    for model in models_to_try:
        gen_cfg: dict[str, Any] = {"temperature": 0.2}
        if model.startswith("gemini-2.5"):
            gen_cfg["thinkingConfig"] = {"thinkingBudget": 0}
        if json_mode:
            gen_cfg["responseMimeType"] = "application/json"
        payload: dict[str, Any] = {
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": gen_cfg,
        }
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}"

        for attempt in range(2):
            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                return str(data["candidates"][0]["content"]["parts"][0]["text"])
            except urllib.error.HTTPError as exc:
                code = exc.code
                exc.close()
                last_exc = exc
                if code in {429, 503} and attempt == 0:
                    time.sleep(0.8)
                    continue
                if code in {429, 503, 404}:
                    break
                raise
    if last_exc is not None:
        raise last_exc
    raise RuntimeError("No Gemini model succeeded.")


def _clamp_extracted_fields(raw: dict[str, Any]) -> dict[str, Any]:
    cat = str(raw.get("commodity_category", "auto")).strip()
    if cat not in VALID_CATEGORIES:
        cat = "auto"
    resp = str(raw.get("respiration_rate", "none")).strip()
    if resp not in VALID_RESPIRATION:
        resp = "none"
    stype = str(raw.get("storage_type", "ambient")).strip()
    if stype not in VALID_STORAGE:
        stype = "ambient"
    trans = str(raw.get("transportation_conditions", "regional_standard")).strip()
    if trans not in VALID_TRANSPORT:
        trans = "regional_standard"
    pref = str(raw.get("sustainability_preference", "balanced")).strip()
    if pref not in VALID_PREFS:
        pref = "balanced"

    def fval(k: str, default: float, lo: float, hi: float) -> float:
        try:
            return round(max(lo, min(hi, float(raw.get(k, default)))), 1)
        except (TypeError, ValueError):
            return default

    try:
        shelf = max(1, min(1095, int(float(raw.get("desired_shelf_life_days", 90)))))
    except (TypeError, ValueError):
        shelf = 90

    try:
        pack_w = round(max(1.0, min(2_000_000.0, float(raw.get("pack_weight_g") or 250.0))), 1)
    except (TypeError, ValueError):
        pack_w = 250.0

    try:
        batch_qty = max(1, min(100_000_000, int(float(raw.get("batch_quantity") or 1000))))
    except (TypeError, ValueError):
        batch_qty = 1000

    return {
        "commodity_name": str(raw.get("commodity_name") or "Custom Food Product").strip()[:120],
        "commodity_category": cat,
        "moisture_content_pct": fval("moisture_content_pct", 10.0, 0.0, 100.0),
        "fat_oil_content_pct": fval("fat_oil_content_pct", 5.0, 0.0, 100.0),
        "ph": fval("ph", 6.0, 1.0, 14.0),
        "respiration_rate": resp,
        "storage_type": stype,
        "storage_temp_c": fval("storage_temp_c", 25.0, -40.0, 50.0),
        "relative_humidity_pct": fval("relative_humidity_pct", 60.0, 10.0, 100.0),
        "desired_shelf_life_days": shelf,
        "transportation_conditions": trans,
        "sustainability_preference": pref,
        "pack_weight_g": pack_w,
        "batch_quantity": batch_qty,
        "ai_assumptions": str(raw.get("ai_assumptions") or "Estimated from your description."),
    }


def extract_food_parameters_from_text(description: str) -> dict[str, Any]:
    """Convert a plain-language (any language) food & packaging request into structured fields."""
    prompt = f"""You are a multilingual food packaging scientist. Convert the user's description—which may be in ANY language (English, Telugu, Hindi, Tamil, Kannada, Malayalam, Marathi, Bengali, Spanish, French, or mixed script/transliteration)—into exact JSON fields for a packaging recommender.

User description: "{description}"

Return ONLY valid JSON with these exact keys (always use English category tokens):
- "commodity_name": string (clear English name, optionally with local name e.g. "Turmeric Powder (Pasupu / Haldi)")
- "commodity_category": one of ["auto","fresh_produce","bakery","cheese_dairy","fresh_meat","processed_meat_map","nuts_oily_snacks","dry_hygroscopic_powder","spices_coffee_tea","sauces_pickles_oils","baby_food","grains_legumes"]
- "moisture_content_pct": number 0..100
- "fat_oil_content_pct": number 0..100
- "ph": number 1..14
- "respiration_rate": one of ["none","low","medium","high","very_high"] (only non-"none" for fresh raw fruits/vegetables/salads)
- "storage_type": one of ["ambient","chilled","frozen"]
- "storage_temp_c": number (-18 for frozen, ~4 for chilled, ~25 for ambient unless specified)
- "relative_humidity_pct": number 10..100 (e.g. humid coastal=75-85, dry=45-55, chilled produce=90, default=60)
- "desired_shelf_life_days": integer 1..1095
- "transportation_conditions": one of ["local_gentle","regional_standard","long_distance_rough"]
- "sustainability_preference": one of ["balanced","eco_first","performance_first","cost_optimized"]
- "pack_weight_g": number 1..2000000 (pack/unit weight in grams if mentioned, e.g. 25 kg -> 25000, 1 tonne -> 1000000, else 250)
- "batch_quantity": integer 1..100000000 (number of units/packs/sacks if mentioned, e.g. 50000 or 2 lakh -> 200000, else 1000)
- "ai_assumptions": 1 short English sentence explaining what values were estimated."""

    try:
        raw_txt = _call_gemini(prompt, json_mode=True)
        parsed = _parse_json_response(raw_txt)
        fields = _clamp_extracted_fields(parsed)
        return {"ai_mode": "gemini", "fields": fields}
    except Exception as exc:
        import re
        dl = description.lower()
        shelf = 120
        m_days = re.search(r"(\d+)\s*(day|days|d\b)", dl)
        m_wks = re.search(r"(\d+)\s*(week|weeks|wk)", dl)
        m_mos = re.search(r"(\d+)\s*(month|months|mo)", dl)
        m_yrs = re.search(r"(\d+)\s*(year|years|yr)", dl)
        if m_days:
            shelf = int(m_days.group(1))
        elif m_wks:
            shelf = int(m_wks.group(1)) * 7
        elif m_mos:
            shelf = int(m_mos.group(1)) * 30
        elif m_yrs:
            shelf = int(m_yrs.group(1)) * 365

        is_produce = any(w in dl for w in ("fruit", "veg", "berry", "strawberr", "mango", "mamidikaya", "aam", "guava", "jamakaya", "amrud", "banana", "aratikaya", "kela", "plantain", "tomato", "salad", "spinach", "lettuce", "apple", "fig"))
        is_chips_nuts = any(w in dl for w in ("chip", "crisp", "peanut", "palli", "moongphali", "cashew", "walnut", "almond", "nut", "snack"))
        is_spice_coffee = any(w in dl for w in ("coffee", "tea", "chai", "spice", "saffron", "kesar", "turmeric", "pasupu", "haldi", "pepper", "mirchi", "karam", "cardamom", "masala"))
        is_sauce_pickle = any(w in dl for w in ("pickle", "achar", "aavakai", "avakaya", "sauce", "chutney", "honey", "oil", "noone", "ghee", "neyyi", "curry", "pulihora"))
        is_powder = any(w in dl for w in ("powder", "podi", "flour", "sugar", "dates", "khajoor", "raisin", "cocoa"))
        is_grain = any(w in dl for w in ("rice", "biyyam", "chawal", "oats", "wheat", "godhuma", "millet", "ragi", "bajra", "jowar", "dal", "pappu", "lentil", "pulse", "grain"))
        is_bakery = any(w in dl for w in ("bread", "cake", "croissant", "bakery", "pastry", "biscuit", "cookie"))
        is_meat = any(w in dl for w in ("meat", "beef", "chicken", "pork", "fish", "chepa", "machli", "salmon", "shrimp", "mutton"))
        is_cheese = any(w in dl for w in ("cheese", "paneer", "butter", "yogurt", "perugu", "dahi"))
        is_frozen = "frozen" in dl or "freezer" in dl
        is_chilled = is_produce or is_meat or is_cheese or any(w in dl for w in ("chill", "fridge", "cold"))

        stype = "frozen" if is_frozen else ("chilled" if is_chilled else "ambient")
        temp = -18.0 if is_frozen else (4.0 if is_chilled else 25.0)

        if is_produce:
            cat, moist, fat, ph, resp = "fresh_produce", 90.0, 0.3, 4.2, "high"
            if not m_days and not m_wks and not m_mos:
                shelf = 10
        elif is_chips_nuts:
            cat, moist, fat, ph, resp = "nuts_oily_snacks", 2.5, 35.0, 6.0, "none"
        elif is_sauce_pickle:
            cat, moist, fat, ph, resp = "sauces_pickles_oils", 38.0, 28.0, 3.8, "none"
        elif is_spice_coffee:
            cat, moist, fat, ph, resp = "spices_coffee_tea", 5.5, 4.0, 5.5, "none"
        elif is_grain:
            cat, moist, fat, ph, resp = "grains_legumes", 11.0, 2.2, 6.3, "none"
        elif is_powder:
            cat, moist, fat, ph, resp = "dry_hygroscopic_powder", 3.5, 1.0, 5.5, "none"
        elif is_bakery:
            cat, moist, fat, ph, resp = "bakery", 32.0, 15.0, 5.7, "none"
            if not m_days and not m_wks and not m_mos:
                shelf = 7
        elif is_meat:
            cat, moist, fat, ph, resp = "fresh_meat", 72.0, 10.0, 5.7, "none"
            if not m_days and not m_wks and not m_mos:
                shelf = 14
        elif is_cheese:
            cat, moist, fat, ph, resp = "cheese_dairy", 38.0, 30.0, 5.3, "none"
            if not m_days and not m_wks and not m_mos:
                shelf = 45
        else:
            cat, moist, fat, ph, resp = "auto", 10.0, 5.0, 6.0, "none"

        clean_name = re.sub(r"\b(for|in|with|chilled|ambient|frozen|eco|friendly|packaging|delivery|days?|weeks?|months?|years?|\d+)\b", " ", description, flags=re.I)
        clean_name = re.sub(r"\s+", " ", clean_name).strip(" ,.-") or description.strip()[:50]

        pack_weight_g = 250.0
        m_wt_t = re.search(r"(\d+(?:\.\d+)?)\s*(ton|tons|tonne|tonnes|mt)\b", dl)
        m_wt_kg = re.search(r"(\d+(?:\.\d+)?)\s*(kg|kilo|kilogram|kilograms|ltr|liter|litre|liters)\b", dl)
        m_wt_g = re.search(r"(\d+(?:\.\d+)?)\s*(g|gm|gms|gram|grams|ml)\b", dl)
        if m_wt_t:
            pack_weight_g = float(m_wt_t.group(1)) * 1_000_000.0
        elif m_wt_kg:
            pack_weight_g = float(m_wt_kg.group(1)) * 1000.0
        elif m_wt_g:
            pack_weight_g = float(m_wt_g.group(1))

        batch_quantity = 1000
        m_qty_lakh = re.search(r"(\d+(?:\.\d+)?)\s*(lakh|lakhs)\b", dl)
        m_qty_k = re.search(r"(\d+(?:\.\d+)?)\s*(k)\s*(packs?|units?|bags?|sacks?|pouches?|boxes?|pcs)?\b", dl)
        m_qty_u = re.search(r"(\d[\d,]*)\s*(packs?|packets?|units?|bags?|sacks?|pouches?|boxes?|jars?|drums?|pcs)\b", dl)
        if m_qty_lakh:
            batch_quantity = int(float(m_qty_lakh.group(1)) * 100_000)
        elif m_qty_k:
            batch_quantity = int(float(m_qty_k.group(1)) * 1000)
        elif m_qty_u:
            batch_quantity = int(m_qty_u.group(1).replace(",", ""))

        fallback = _clamp_extracted_fields({
            "commodity_name": clean_name.title(),
            "commodity_category": cat,
            "moisture_content_pct": moist,
            "fat_oil_content_pct": fat,
            "ph": ph,
            "respiration_rate": resp,
            "storage_type": stype,
            "storage_temp_c": temp,
            "relative_humidity_pct": 90.0 if is_produce else (80.0 if "humid" in dl else 60.0),
            "desired_shelf_life_days": shelf,
            "transportation_conditions": "long_distance_rough" if ("export" in dl or "long" in dl or "sea" in dl) else "regional_standard",
            "sustainability_preference": "eco_first" if ("eco" in dl or "bio" in dl or "compost" in dl) else ("cost_optimized" if "cheap" in dl or "cost" in dl else "balanced"),
            "pack_weight_g": pack_weight_g,
            "batch_quantity": batch_quantity,
            "ai_assumptions": f"Estimated via offline fallback ({type(exc).__name__}). Please verify values before analyzing.",
        })
        return {"ai_mode": "offline_fallback", "fields": fallback}


def _clean_audio_mime(mime_type: str) -> str:
    base = (mime_type or "audio/webm").split(";")[0].strip().lower()
    allowed = {"audio/webm", "audio/mp4", "audio/ogg", "audio/wav", "audio/x-wav", "audio/mpeg", "audio/mp3", "audio/aac", "audio/flac"}
    if base == "audio/x-wav":
        return "audio/wav"
    if base == "audio/mp3":
        return "audio/mpeg"
    return base if base in allowed else "audio/webm"


def extract_food_parameters_from_audio(
    audio_b64: str,
    mime_type: str = "audio/webm",
    language_hint: str = "auto",
) -> dict[str, Any]:
    """Listen to spoken audio in ANY language (Telugu, Hindi, Tamil, English, etc.) and extract packaging fields."""
    clean_mime = _clean_audio_mime(mime_type)
    lang_note = (
        "Auto-detect any language spoken (including Telugu, Hindi, Tamil, Kannada, Malayalam, Marathi, Bengali, English, Spanish, French, or mixed languages)."
        if language_hint in {"auto", ""}
        else f"Expected language (though speaker may code-switch): {language_hint}."
    )
    prompt = f"""You are a multilingual food packaging AI assistant.
Listen to the attached spoken audio clip carefully. {lang_note}
The user is describing a food product, storage mode/temperature, desired shelf life, humidity, transport conditions, pack weight, or packaging preference.

Return ONLY valid JSON with these exact keys:
- "detected_language": string (e.g. "Telugu", "Hindi", "English", "Tamil", "Telugu + English")
- "transcript": string (accurate transcript of what the user said, plus brief English translation in brackets if non-English)
- "commodity_name": string (clear English name + local name if useful)
- "commodity_category": one of ["auto","fresh_produce","bakery","cheese_dairy","fresh_meat","processed_meat_map","nuts_oily_snacks","dry_hygroscopic_powder","spices_coffee_tea","sauces_pickles_oils","baby_food","grains_legumes"]
- "moisture_content_pct": number 0..100
- "fat_oil_content_pct": number 0..100
- "ph": number 1..14
- "respiration_rate": one of ["none","low","medium","high","very_high"]
- "storage_type": one of ["ambient","chilled","frozen"]
- "storage_temp_c": number
- "relative_humidity_pct": number 10..100
- "desired_shelf_life_days": integer 1..1095
- "transportation_conditions": one of ["local_gentle","regional_standard","long_distance_rough"]
- "sustainability_preference": one of ["balanced","eco_first","performance_first","cost_optimized"]
- "pack_weight_g": number 1..2000000 (default 250 if not mentioned; convert kg*1000, tonnes*1000000)
- "batch_quantity": integer 1..100000000 (default 1000 if not mentioned)
- "ai_assumptions": 1 short English sentence summarizing what you heard and filled."""

    raw_txt = _call_gemini(
        prompt,
        json_mode=True,
        timeout=45,
        inline_parts=[{"inlineData": {"mimeType": clean_mime, "data": audio_b64}}],
    )
    parsed = _parse_json_response(raw_txt)
    fields = _clamp_extracted_fields(parsed)
    return {
        "ai_mode": "gemini_voice",
        "detected_language": str(parsed.get("detected_language") or "Auto-detected"),
        "transcript": str(parsed.get("transcript") or fields["commodity_name"]),
        "fields": fields,
    }


def transcribe_voice_question(
    audio_b64: str,
    mime_type: str = "audio/webm",
    language_hint: str = "auto",
) -> dict[str, Any]:
    """Transcribe a spoken packaging question in ANY language for AI Consultant Q&A."""
    clean_mime = _clean_audio_mime(mime_type)
    prompt = f"""Listen to this spoken food-packaging question (any language: Telugu, Hindi, Tamil, English, etc., hint={language_hint}).
Return ONLY valid JSON:
- "detected_language": string (e.g. "Telugu", "Hindi", "English")
- "transcript": string (exact spoken question in original script or clear English if spoken in English)"""
    raw_txt = _call_gemini(
        prompt,
        json_mode=True,
        timeout=35,
        inline_parts=[{"inlineData": {"mimeType": clean_mime, "data": audio_b64}}],
    )
    parsed = _parse_json_response(raw_txt)
    return {
        "ai_mode": "gemini_voice",
        "detected_language": str(parsed.get("detected_language") or "Auto-detected"),
        "transcript": str(parsed.get("transcript") or "").strip(),
    }


def generate_ai_consultant_report(
    analysis_result: dict[str, Any],
    audience: str = "general",
    language: str = "English",
) -> dict[str, Any]:
    """Generate accessible practical packaging guidance strictly grounded in ML results."""
    inp = analysis_result["input_summary"]
    specs = analysis_result["target_specifications"]
    top = analysis_result["top_recommendations"][0] if analysis_result.get("top_recommendations") else None
    eco = analysis_result.get("sustainability_analysis", {})

    context = {
        "commodity": inp["commodity_name"],
        "moisture_pct": inp["moisture_content_pct"],
        "fat_pct": inp["fat_oil_content_pct"],
        "ph": inp["ph"],
        "respiration": inp["respiration_rate"],
        "storage": f"{inp['storage_type']} at {inp['storage_temp_c']} C, {inp['relative_humidity_pct']}% RH",
        "target_shelf_life_days": inp["desired_shelf_life_days"],
        "target_otr": f"{specs['target_otr_min']}-{specs['target_otr_max']} {specs['otr_unit']}",
        "target_wvtr": f"{specs['target_wvtr_min']}-{specs['target_wvtr_max']} {specs['wvtr_unit']}",
        "map_gas": specs["recommended_map_gas_composition"],
        "top_material": top["display_name"] if top else "None",
        "top_thickness_um": top["typical_thickness_um"] if top else specs["recommended_thickness_um"],
        "top_est_shelf_life_days": top["estimated_shelf_life_days"] if top else inp["desired_shelf_life_days"],
        "top_cost_tier": top["cost_tier"] if top else "Moderate",
        "best_eco_material": eco.get("best_eco_material"),
        "circularity_note": eco.get("circularity_note"),
    }

    prompt = f"""You are a friendly, practical food packaging expert advising a {audience} user.
Write the entire response in {language}.
Use ONLY the exact numbers and materials from this verified ML & engineering analysis (do not invent other OTR/WVTR numbers):
{json.dumps(context, indent=2)}

Return ONLY valid JSON with these exact keys:
- "simple_summary": string (2-3 plain-language sentences explaining what packaging to use and why)
- "pouch_and_format": string (practical physical format like stand-up pouch, tray + lid, flow-wrap, plus heat-sealing/packaging machine tips)
- "spoilage_risks_prevented": array of 3 short strings
- "cost_and_waste_tips": string (practical advice for small producers/farmers to save cost and reduce plastic waste)
- "handling_checklist": array of 3 short actionable steps for packing and storage"""

    try:
        raw_txt = _call_gemini(prompt, json_mode=True)
        report = _parse_json_response(raw_txt)
        return {"ai_mode": "gemini", "language": language, "report": report}
    except Exception:
        return {
            "ai_mode": "offline_fallback",
            "language": "English",
            "report": {
                "simple_summary": (
                    f"For {inp['commodity_name']}, use {context['top_material']} ({context['top_thickness_um']} um) "
                    f"to meet the required {context['target_otr']} OTR and {context['target_wvtr']} WVTR targets "
                    f"for an estimated {context['top_est_shelf_life_days']}-day shelf life."
                ),
                "pouch_and_format": f"Use a heat-sealed pouch or tray-lid compatible with: {specs['sealability_requirement']}. Gas recommendation: {specs['recommended_map_gas_composition']}.",
                "spoilage_risks_prevented": [
                    "Moisture absorption, clumping, or wilting",
                    "Oxygen-driven lipid rancidity, staling, or discoloration",
                    "Seal failure or physical damage during transport",
                ],
                "cost_and_waste_tips": eco.get("circularity_note") or "Compare sustainable alternatives in the Eco Alternatives tab for recyclable or compostable options.",
                "handling_checklist": [
                    f"Verify film thickness within {context['top_thickness_um']} um before bulk ordering.",
                    f"Maintain storage near {inp['storage_temp_c']} C and {inp['relative_humidity_pct']}% RH.",
                    "Run a small pilot pack trial and log observed shelf life in Lab Feedback.",
                ],
            },
        }


def answer_packaging_question(
    question: str,
    analysis_result: dict[str, Any] | None = None,
    language: str = "English",
) -> dict[str, Any]:
    """Answer follow-up user questions grounded in the current packaging analysis."""
    ctx_summary = "No specific food analysis loaded yet; answer using general food packaging science."
    if analysis_result:
        inp = analysis_result["input_summary"]
        specs = analysis_result["target_specifications"]
        top_list = [
            f"{m['display_name']} (OTR={m['otr']}, WVTR={m['wvtr']}, score={m['match_score_pct']}%, est={m['estimated_shelf_life_days']}d, cost={m['cost_tier']})"
            for m in analysis_result.get("top_recommendations", [])[:4]
        ]
        bad_list = [
            f"{m['display_name']} ({'; '.join(m['disqualifiers'])})"
            for m in analysis_result.get("unsuitable_examples", [])[:3]
        ]
        ctx_summary = (
            f"Commodity: {inp['commodity_name']} (moisture {inp['moisture_content_pct']}%, fat {inp['fat_oil_content_pct']}%, "
            f"pH {inp['ph']}, respiration {inp['respiration_rate']}, {inp['storage_type']} {inp['storage_temp_c']} C, "
            f"target {inp['desired_shelf_life_days']}d).\n"
            f"Target OTR: {specs['target_otr_min']}-{specs['target_otr_max']} {specs['otr_unit']}; "
            f"Target WVTR: {specs['target_wvtr_min']}-{specs['target_wvtr_max']} {specs['wvtr_unit']}.\n"
            f"MAP: {specs['recommended_map_gas_composition']}.\n"
            f"Top Recommendations: {top_list}\n"
            f"Screened Out: {bad_list}"
        )

    prompt = f"""You are SmartPack AI, a helpful and concise food packaging advisor accessible to farmers, startups, and engineers.
Respond in {language} in clear, plain language (max 140 words, bullet points welcome).
Base your answer strictly on this analysis context:
{ctx_summary}

User question: {question}"""

    try:
        answer = _call_gemini(prompt, json_mode=False)
        return {"ai_mode": "gemini", "language": language, "answer": answer.strip()}
    except Exception:
        return {
            "ai_mode": "offline_fallback",
            "language": "English",
            "answer": "Gemini AI is currently offline. Check the Top Recommendations, Eco Alternatives, and Screened-Out tabs for barrier, shelf-life, and safety details.",
        }
