"""Scientific barrier calculation, compatibility screening, and packaging recommender.

Combines cleaned Food-Pack-Mapper materials and Swiss FCD food commodities with
packaging-science rules, pure-NumPy Random Forest scoring, shelf-life estimation,
sustainability analysis, cost optimization, and Active Learning uncertainty surfacing.
"""

from __future__ import annotations

import csv
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ml_forest import RandomForestModel

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_PATH = PROJECT_ROOT / "models" / "suitability_model.json"

RESPIRATION_OTR_MIN = {
    "none": 0.05,
    "low": 1000.0,
    "medium": 5000.0,
    "high": 10000.0,
    "very_high": 20000.0,
}

CATEGORY_ALIASES = {
    "fresh_produce": "Fruits, Vegetables, Salads",
    "bakery": "Bakery products",
    "cheese_dairy": "Cheese",
    "processed_meat_map": "Meat, MAP",
    "fresh_meat": "Fresh meat, MAP",
    "nuts_oily_snacks": "Peanuts",
    "dry_hygroscopic_powder": "Instant coffee",
    "spices_coffee_tea": "Instant coffee",
    "sauces_pickles_oils": "Instant coffee",
    "grains_legumes": "Peanuts",
    "baby_food": "Baby food",
}

PRESET_COMMODITIES: dict[str, dict[str, Any]] = {
    "Potato Chips / Fried Snacks": {
        "commodity_name": "Potato Chips / Fried Snacks",
        "commodity_category": "nuts_oily_snacks",
        "moisture_content_pct": 2.0,
        "fat_oil_content_pct": 35.0,
        "ph": 6.0,
        "respiration_rate": "none",
        "desired_shelf_life_days": 120,
        "storage_temp_c": 25.0,
        "storage_type": "ambient",
        "relative_humidity_pct": 60.0,
        "transportation_conditions": "long_distance_rough",
    },
    "Fresh Strawberries": {
        "commodity_name": "Fresh Strawberries",
        "commodity_category": "fresh_produce",
        "moisture_content_pct": 90.0,
        "fat_oil_content_pct": 0.3,
        "ph": 3.5,
        "respiration_rate": "high",
        "desired_shelf_life_days": 10,
        "storage_temp_c": 4.0,
        "storage_type": "chilled",
        "relative_humidity_pct": 90.0,
        "transportation_conditions": "regional_standard",
    },
    "Fresh Cut Lettuce / Salad": {
        "commodity_name": "Fresh Cut Lettuce / Salad",
        "commodity_category": "fresh_produce",
        "moisture_content_pct": 95.0,
        "fat_oil_content_pct": 0.2,
        "ph": 6.0,
        "respiration_rate": "very_high",
        "desired_shelf_life_days": 12,
        "storage_temp_c": 4.0,
        "storage_type": "chilled",
        "relative_humidity_pct": 92.0,
        "transportation_conditions": "regional_standard",
    },
    "Roasted Peanuts / Groundnuts": {
        "commodity_name": "Roasted Peanuts / Groundnuts",
        "commodity_category": "nuts_oily_snacks",
        "moisture_content_pct": 2.5,
        "fat_oil_content_pct": 49.0,
        "ph": 6.2,
        "respiration_rate": "none",
        "desired_shelf_life_days": 180,
        "storage_temp_c": 25.0,
        "storage_type": "ambient",
        "relative_humidity_pct": 65.0,
        "transportation_conditions": "long_distance_rough",
    },
    "Instant Coffee Powder": {
        "commodity_name": "Instant Coffee Powder",
        "commodity_category": "dry_hygroscopic_powder",
        "moisture_content_pct": 3.0,
        "fat_oil_content_pct": 0.5,
        "ph": 5.0,
        "respiration_rate": "none",
        "desired_shelf_life_days": 365,
        "storage_temp_c": 25.0,
        "storage_type": "ambient",
        "relative_humidity_pct": 65.0,
        "transportation_conditions": "long_distance_rough",
    },
    "Cheddar Cheese": {
        "commodity_name": "Cheddar Cheese",
        "commodity_category": "cheese_dairy",
        "moisture_content_pct": 37.0,
        "fat_oil_content_pct": 33.0,
        "ph": 5.3,
        "respiration_rate": "none",
        "desired_shelf_life_days": 60,
        "storage_temp_c": 4.0,
        "storage_type": "chilled",
        "relative_humidity_pct": 80.0,
        "transportation_conditions": "regional_standard",
    },
    "Fresh Red Meat (MAP)": {
        "commodity_name": "Fresh Red Meat (MAP)",
        "commodity_category": "fresh_meat",
        "moisture_content_pct": 72.0,
        "fat_oil_content_pct": 12.0,
        "ph": 5.6,
        "respiration_rate": "none",
        "desired_shelf_life_days": 14,
        "storage_temp_c": 2.0,
        "storage_type": "chilled",
        "relative_humidity_pct": 85.0,
        "transportation_conditions": "regional_standard",
    },
    "Bakery Croissants / Bread": {
        "commodity_name": "Bakery Croissants / Bread",
        "commodity_category": "bakery",
        "moisture_content_pct": 32.0,
        "fat_oil_content_pct": 18.0,
        "ph": 5.8,
        "respiration_rate": "none",
        "desired_shelf_life_days": 7,
        "storage_temp_c": 22.0,
        "storage_type": "ambient",
        "relative_humidity_pct": 55.0,
        "transportation_conditions": "local_gentle",
    },
    "Baby Food Powder": {
        "commodity_name": "Baby Food Powder",
        "commodity_category": "baby_food",
        "moisture_content_pct": 2.5,
        "fat_oil_content_pct": 12.0,
        "ph": 6.5,
        "respiration_rate": "none",
        "desired_shelf_life_days": 365,
        "storage_temp_c": 25.0,
        "storage_type": "ambient",
        "relative_humidity_pct": 60.0,
        "transportation_conditions": "long_distance_rough",
    },
    "Basmati Rice & Rolled Oats": {
        "commodity_name": "Basmati Rice & Rolled Oats",
        "commodity_category": "grains_legumes",
        "moisture_content_pct": 11.2,
        "fat_oil_content_pct": 2.4,
        "ph": 6.4,
        "respiration_rate": "none",
        "desired_shelf_life_days": 365,
        "storage_temp_c": 25.0,
        "storage_type": "ambient",
        "relative_humidity_pct": 65.0,
        "transportation_conditions": "long_distance_rough",
    },
    "Turmeric, Saffron & Ground Spices": {
        "commodity_name": "Turmeric, Saffron & Ground Spices",
        "commodity_category": "spices_coffee_tea",
        "moisture_content_pct": 6.5,
        "fat_oil_content_pct": 5.5,
        "ph": 5.6,
        "respiration_rate": "none",
        "desired_shelf_life_days": 365,
        "storage_temp_c": 25.0,
        "storage_type": "ambient",
        "relative_humidity_pct": 60.0,
        "transportation_conditions": "long_distance_rough",
    },
    "Mango Pickle & Cold-Pressed Oil": {
        "commodity_name": "Mango Pickle & Cold-Pressed Oil",
        "commodity_category": "sauces_pickles_oils",
        "moisture_content_pct": 38.0,
        "fat_oil_content_pct": 32.0,
        "ph": 3.6,
        "respiration_rate": "none",
        "desired_shelf_life_days": 365,
        "storage_temp_c": 25.0,
        "storage_type": "ambient",
        "relative_humidity_pct": 60.0,
        "transportation_conditions": "regional_standard",
    },
}


@dataclass
class FoodCommodityInput:
    commodity_name: str
    commodity_category: str = "auto"
    moisture_content_pct: float = 10.0
    fat_oil_content_pct: float = 5.0
    ph: float = 6.0
    respiration_rate: str = "none"
    desired_shelf_life_days: int = 90
    storage_temp_c: float = 25.0
    storage_type: str = "ambient"
    relative_humidity_pct: float = 60.0
    transportation_conditions: str = "regional_standard"
    sustainability_preference: str = "balanced"
    pack_weight_g: float = 250.0
    batch_quantity: int = 1000


def infer_category(food: FoodCommodityInput) -> str:
    """Infer food category when set to auto based on physical/respiration signals."""
    if food.commodity_category != "auto":
        return food.commodity_category
    name = food.commodity_name.lower()
    if food.respiration_rate != "none" or any(
        k in name for k in ("fruit", "veg", "salad", "lettuce", "berry", "strawberr", "tomato", "mango", "guava", "banana", "plantain", "apple", "spinach", "broccoli", "fig")
    ):
        return "fresh_produce"
    if any(k in name for k in ("baby", "infant", "formula")):
        return "baby_food"
    if any(k in name for k in ("pickle", "achar", "sauce", "chutney", "ketchup", "honey", "oil", "ghee", "vinegar", "puliyogare", "pulihora", "curry")):
        return "sauces_pickles_oils"
    if any(k in name for k in ("coffee", "tea", "spice", "saffron", "kesar", "turmeric", "pepper", "cardamom", "cinnamon", "masala", "chilli")):
        return "spices_coffee_tea"
    if any(k in name for k in ("milk powder", "cocoa", "instant", "protein powder", "dates", "raisin")):
        return "dry_hygroscopic_powder"
    if any(k in name for k in ("rice", "oats", "wheat", "millet", "bajra", "jowar", "ragi", "dal", "lentil", "pulse", "grain", "pasta", "flour")):
        return "grains_legumes"
    if any(k in name for k in ("bread", "cake", "croissant", "bakery", "pastry", "muffin")):
        return "bakery"
    if any(k in name for k in ("cheese", "paneer", "butter", "yogurt", "yoghurt")):
        return "cheese_dairy"
    if any(k in name for k in ("fresh meat", "beef", "pork", "chicken", "lamb", "fish", "salmon", "cod", "prawn", "mutton")):
        return "fresh_meat"
    if any(k in name for k in ("sausage", "ham", "bacon", "cured", "deli", "salami")):
        return "processed_meat_map"
    if food.moisture_content_pct <= 8.0 and food.fat_oil_content_pct >= 15.0:
        return "nuts_oily_snacks"
    if food.moisture_content_pct <= 12.0 and food.desired_shelf_life_days >= 120:
        return "dry_hygroscopic_powder"
    return "general"


def compute_target_specifications(
    food: FoodCommodityInput, food_reqs: list[dict[str, Any]]
) -> dict[str, Any]:
    """Compute target OTR/WVTR ranges, thickness, MAP, and mechanical specs."""
    cat = infer_category(food)
    git_cat = CATEGORY_ALIASES.get(cat)

    matched = [r for r in food_reqs if r["food_category"] == git_cat] if git_cat else []
    if cat == "grains_legumes":
        min_otr, max_otr, min_wvtr, max_wvtr = 20.0, 2000.0, 1.5, 22.0
        rationale = "Bulk dry grains/pulses require low-to-moderate WVTR to avoid caking/mold plus high mechanical tear resistance."
    elif cat == "spices_coffee_tea":
        min_otr, max_otr, min_wvtr, max_wvtr = 0.05, 1.5, 0.1, 2.5
        rationale = "Volatile essential oils, pigments (curcumin/crocin), and coffee aromas require ultra-low OTR, low WVTR, and UV blocking."
    elif cat == "sauces_pickles_oils":
        min_otr, max_otr, min_wvtr, max_wvtr = 0.01, 1.2, 0.02, 2.0
        rationale = "Wet acidic sauces, pickles, and edible oils require inert hermetic sealing, zero migration, and UV/oxygen exclusion."
    elif cat == "cheese_dairy":
        min_otr, max_otr, min_wvtr, max_wvtr = 2.0, 18.0, 1.5, 450.0
        rationale = "Chilled cheese and dairy need controlled low OTR (inhibiting mold/oxidation) with vacuum or moisture balance."
    elif matched:
        row = matched[0]
        min_otr = float(row["min_otr"])
        max_otr = float(row["max_otr"])
        min_wvtr = float(row["min_wvtr"])
        max_wvtr = float(row["max_wvtr"])
        rationale = str(row["description"])
    elif git_cat:
        min_otr, max_otr, min_wvtr, max_wvtr = 0.5, 50.0, 0.5, 20.0
        rationale = "General barrier baseline."
    else:
        min_otr, max_otr, min_wvtr, max_wvtr = 1.0, 60.0, 1.0, 30.0
        rationale = "General food protection profile."

    if food.respiration_rate != "none" or cat == "fresh_produce":
        resp_key = food.respiration_rate if food.respiration_rate != "none" else "high"
        min_otr = max(min_otr, RESPIRATION_OTR_MIN.get(resp_key, 10000.0))
        max_otr = max(max_otr, 200000.0)
        min_wvtr = max(min_wvtr, 10.0)
        max_wvtr = max(max_wvtr, 3000.0)
    else:
        if food.fat_oil_content_pct >= 25.0 and cat not in {"cheese_dairy", "bakery"}:
            max_otr = min(max_otr, 3.0 if food.desired_shelf_life_days >= 90 else 10.0)
            min_otr = min(min_otr, 0.05)
        elif food.fat_oil_content_pct >= 12.0 and food.desired_shelf_life_days >= 90 and cat not in {"cheese_dairy", "bakery", "fresh_meat"}:
            max_otr = min(max_otr, 10.0)
            min_otr = min(min_otr, 0.1)

        if cat not in {"bakery", "grains_legumes"} and food.moisture_content_pct <= 10.0:
            if food.desired_shelf_life_days >= 180 or food.relative_humidity_pct >= 70.0:
                max_wvtr = min(max_wvtr, 3.0)
                min_wvtr = min(min_wvtr, 0.05)
            else:
                max_wvtr = min(max_wvtr, 10.0)
                min_wvtr = min(min_wvtr, 0.5)

        if food.desired_shelf_life_days >= 240 and cat not in {"bakery", "grains_legumes"}:
            max_otr = min(max_otr, 2.0)
            max_wvtr = min(max_wvtr, 2.5)
            min_otr = min(min_otr, 0.02)
            min_wvtr = min(min_wvtr, 0.05)

    min_otr = min(min_otr, max_otr * 0.5)
    min_wvtr = min(min_wvtr, max_wvtr * 0.5)

    if cat == "fresh_produce" or food.respiration_rate != "none":
        map_suitability = "Recommended (Equilibrium MAP / Micro-Perforated)"
        if "salad" in food.commodity_name.lower() or "lettuce" in food.commodity_name.lower():
            map_gas = "1-3% O2, 3-6% CO2, balance N2 (micro-perforated EMAP)"
        elif "berry" in food.commodity_name.lower() or "strawberr" in food.commodity_name.lower():
            map_gas = "5-10% O2, 10-15% CO2, balance N2 (suppresses Botrytis mold)"
        else:
            map_gas = "2-5% O2, 5-10% CO2, balance N2 (respiration control)"
        gas_perm_profile = "High controlled O2/CO2 exchange required to prevent anaerobic fermentation"
    elif cat == "fresh_meat":
        map_suitability = "Highly Recommended (High-O2 MAP)"
        map_gas = "70-80% O2, 20-30% CO2 (preserves oxymyoglobin color & inhibits aerobes)"
        gas_perm_profile = "Low-to-moderate OTR with strict moisture retention"
    elif cat in {"processed_meat_map", "cheese_dairy"}:
        map_suitability = "Recommended (Low-O2 Protective MAP)"
        map_gas = "20-40% CO2, 60-80% N2 (<0.5% residual O2)"
        gas_perm_profile = "Low OTR barrier to sustain CO2/N2 headspace"
    elif food.fat_oil_content_pct >= 15.0 or cat in {"nuts_oily_snacks", "dry_hygroscopic_powder", "spices_coffee_tea", "baby_food"}:
        map_suitability = "Recommended (Nitrogen Flushing)"
        map_gas = "98-100% N2 flush (<1-2% residual O2) to prevent rancidity & oxidation"
        gas_perm_profile = "High O2, aroma, and moisture barrier required"
    elif cat == "sauces_pickles_oils":
        map_suitability = "Recommended (Hot-Fill Vacuum Lug / Retort)"
        map_gas = "Steam-vacuum headspace or inert N2 headspace above liquid surface"
        gas_perm_profile = "Zero chemical migration, inert acid/oil contact, UV & O2 barrier"
    elif cat == "grains_legumes":
        map_suitability = "Optional (Dry Hermetic / N2 Bulk Liner)"
        map_gas = "Dry ambient headspace or light N2 purge for long storage"
        gas_perm_profile = "Controlled moisture barrier + high puncture resistance"
    else:
        map_suitability = "Optional (Standard Sealed / Vacuum)"
        map_gas = "Ambient air or light N2 flush depending on target shelf life"
        gas_perm_profile = "Balanced gas and moisture control"

    if food.transportation_conditions == "long_distance_rough":
        mech_req = "High puncture, flex-crack, and drop resistance"
        thickness_rec = "45 - 100 um"
    elif food.transportation_conditions == "regional_standard":
        mech_req = "Moderate-to-high tensile and seal integrity"
        thickness_rec = "30 - 75 um"
    else:
        mech_req = "Standard retail handling strength"
        thickness_rec = "25 - 50 um"

    weight_g = float(getattr(food, "pack_weight_g", 250.0) or 250.0)
    if weight_g >= 100_000:
        thickness_rec = "180 - 300 um (FIBC woven / drum liner)"
        mech_req = "Industrial multi-tonne forklift, sling & tear strength"
    elif weight_g >= 10_000:
        thickness_rec = "110 - 200 um (heavy bulk sack / drum liner)"
        mech_req = "Heavy-duty stack, drop & puncture resistance (10-100 kg)"
    elif weight_g >= 2_000:
        thickness_rec = "75 - 135 um (wholesale gusset / bulk pouch)"
        mech_req = "Reinforced wholesale tear and seal integrity (2-10 kg)"

    if food.storage_type == "frozen" or food.storage_temp_c < 0:
        seal_req = "Cold-resistant hermetic heat seal (PE/LLDPE seal layer)"
    elif food.fat_oil_content_pct >= 20.0:
        seal_req = "Oil-tolerant high-integrity heat seal (prevents grease delamination)"
    elif cat == "fresh_produce":
        seal_req = "Peelable or hermetic lidding/flow-wrap seal with anti-fog treatment"
    else:
        seal_req = "Standard hermetic heat-sealable inner layer"

    return {
        "inferred_category": cat,
        "git_reference_category": git_cat or "Custom / General",
        "target_otr_min": round(min_otr, 3),
        "target_otr_max": round(max_otr, 3),
        "target_wvtr_min": round(min_wvtr, 3),
        "target_wvtr_max": round(max_wvtr, 3),
        "otr_unit": "cm3/(m2*day)",
        "wvtr_unit": "g/(m2*day)",
        "recommended_thickness_um": thickness_rec,
        "sealability_requirement": seal_req,
        "gas_permeability_profile": gas_perm_profile,
        "mechanical_strength_requirement": mech_req,
        "map_suitability": map_suitability,
        "recommended_map_gas_composition": map_gas,
        "barrier_rationale": rationale,
    }


def _log_interval_distance(val: float, low: float, high: float) -> float:
    v = max(val, 1e-4)
    lo = max(low, 1e-4)
    hi = max(high, 1e-4)
    if lo <= v <= hi:
        return 0.0
    if v < lo:
        return math.log10(lo / v)
    return math.log10(v / hi)


def evaluate_material_compatibility(
    food: FoodCommodityInput, mat: dict[str, Any], specs: dict[str, Any]
) -> dict[str, Any]:
    """Compute scientific compatibility gates, continuous rule score, and format-fit reasons."""
    cat = specs["inferred_category"]
    otr = float(mat["otr"])
    wvtr = float(mat["wvtr"])
    mid = str(mat.get("material_id", "")).upper()
    mtype = str(mat.get("material_type", "")).lower()
    uv = str(mat.get("uv_light_barrier", "None"))
    disqualifiers: list[str] = []
    warnings: list[str] = []

    if food.storage_temp_c < float(mat["min_temp_c"]) - 2 or food.storage_temp_c > float(mat["max_temp_c"]) + 2:
        disqualifiers.append(
            f"Storage temp ({food.storage_temp_c} C) outside operating range ({mat['min_temp_c']} to {mat['max_temp_c']} C)"
        )

    if (cat == "fresh_produce" or food.respiration_rate != "none") and otr < specs["target_otr_min"] * 0.5:
        disqualifiers.append(
            f"OTR ({otr}) too low for respiring produce (needs >={specs['target_otr_min']}), risking anaerobic decay"
        )

    if cat != "bakery" and food.moisture_content_pct <= 12.0 and wvtr > max(specs["target_wvtr_max"] * 3.0, 50.0):
        disqualifiers.append(
            f"WVTR ({wvtr}) too high for dry/moisture-sensitive food (target <= {specs['target_wvtr_max']})"
        )
    if (food.moisture_content_pct >= 60.0 or food.relative_humidity_pct >= 80.0) and mat["moisture_sensitivity"] in {"Very High", "High"}:
        if mtype != "perforated":
            warnings.append("Hydrophilic bio-polymer may soften or lose barrier under high humidity/moisture")

    if food.fat_oil_content_pct >= 20.0 and mat["grease_resistance"] in {"Low", "Low-Moderate"}:
        disqualifiers.append("Insufficient grease/oil resistance for high-fat commodity")

    if cat != "fresh_produce" and food.respiration_rate == "none":
        if food.fat_oil_content_pct >= 15.0 and otr > specs["target_otr_max"] * 5.0:
            disqualifiers.append(
                f"OTR ({otr}) risks lipid oxidation/rancidity for {food.fat_oil_content_pct}% fat product"
            )

    if cat == "bakery" and wvtr < 50.0:
        disqualifiers.append("WVTR too low for fresh bakery; traps moisture, softens crust, and accelerates mold")

    if mtype == "rigid_glass" and (food.storage_type == "frozen" or cat in {"fresh_produce", "bakery"}):
        disqualifiers.append("Rigid glass jar is unsuitable for frozen thermal expansion or respiring/bakery ventilation")

    weight_g = float(getattr(food, "pack_weight_g", 250.0) or 250.0)
    if weight_g >= 5_000 and (mtype in {"rigid_glass", "fiber_molded"} or "Low" in str(mat["mechanical_strength"])):
        disqualifiers.append(f"Unit weight ({weight_g/1000:.1f} kg) exceeds structural limit for glass/clamshell/thin films; use bulk sack, FIBC, or drum liner")
    if weight_g >= 25_000 and mid in {"SUP_KRAFT_VALVE", "SUP_RETORT_POUCH", "SUP_MAP_RIGID_TRAY", "SUP_MET_BOPP", "SUP_VAC_PA_PE"}:
        disqualifiers.append(f"Retail pouch/tray format is not rated for {weight_g/1000:.1f} kg bulk unit loads")
    if weight_g >= 50_000 and mtype not in {"bulk_fibc", "bulk_drum"} and mid != "SUP_CRATE_EMAP_LINER":
        disqualifiers.append(f"Thin flexible film/pouch ({mat['typical_thickness_um']} um) is not structurally rated for {weight_g/1000:.1f} kg industrial bulk loads")
    if mid == "SUP_FIBC_JUMBO" and weight_g < 50_000:
        disqualifiers.append("FIBC Jumbo Bulk Bag is designed for >= 50 kg industrial bulk loads")
    if mid == "SUP_FIBC_JUMBO" and (cat in {"fresh_produce", "fresh_meat", "sauces_pickles_oils", "bakery"} or food.moisture_content_pct >= 25.0):
        disqualifiers.append("FIBC dry bulk sack is not suited for high-moisture liquids, fresh produce, or refrigerated meat")
    if mid == "SUP_HDPE_DRUM_LINER" and (weight_g < 10_000 or cat in {"fresh_produce", "bakery"}):
        disqualifiers.append("200L HDPE Drum / IBC liner is sized for >= 10 kg bulk liquids, pastes, oils, or slurries")
    if mid == "SUP_CRATE_EMAP_LINER" and (cat != "fresh_produce" and food.respiration_rate == "none"):
        disqualifiers.append("Crate EMAP breather liner is engineered specifically for respiring fresh fruits & vegetables")
    if mid == "SUP_WOVEN_SACK" and weight_g >= 100_000:
        disqualifiers.append("Standard 25-50 kg woven grain sack is under-rated for >= 100 kg tonnage; use FIBC Jumbo Bulk Bag")
    if mid == "SUP_WOVEN_SACK" and cat not in {"grains_legumes", "general", "dry_hygroscopic_powder", "spices_coffee_tea"}:
        disqualifiers.append("Heavy-duty bulk grain sack is designed for dry grains, pulses, powders, and whole spices")

    if food.transportation_conditions == "long_distance_rough" and "Low" in str(mat["mechanical_strength"]):
        disqualifiers.append("Low mechanical strength unsuitable for rough long-distance transport")
    if "Poor" in str(mat["sealability"]) and food.desired_shelf_life_days >= 30:
        warnings.append("Poor standalone heat-sealability; requires co-lamination or adhesive closure")

    # UV / Photo-oxidation sensitivity gate for oily snacks, spices, coffee, oils & baby nutrition
    needs_uv = (
        cat in {"nuts_oily_snacks", "spices_coffee_tea", "baby_food", "sauces_pickles_oils"}
        or (food.fat_oil_content_pct >= 20.0 and food.desired_shelf_life_days >= 60 and cat not in {"cheese_dairy", "bakery", "fresh_meat"})
    )
    if needs_uv and uv == "None" and food.storage_type == "ambient":
        warnings.append("Clear film lacks UV/light blocker against photo-oxidation and aroma/vitamin loss")

    # Acidic/liquid containment check
    if (cat == "sauces_pickles_oils" or (food.ph <= 4.3 and food.moisture_content_pct >= 30.0 and food.storage_type == "ambient")):
        if mid not in {"SUP_GLASS_AMBER", "SUP_RETORT_POUCH", "SUP_ALU_LAM", "SUP_KRAFT_VALVE"}:
            warnings.append("Acidic/wet ambient food benefits from inert amber glass or heat-retort/foil containment")

    d_otr = _log_interval_distance(otr, specs["target_otr_min"], specs["target_otr_max"])
    d_wvtr = _log_interval_distance(wvtr, specs["target_wvtr_min"], specs["target_wvtr_max"])
    barrier_score = math.exp(-0.75 * (d_otr + d_wvtr))

    rule_score = barrier_score
    if food.fat_oil_content_pct >= 15.0 and mat["grease_resistance"] in {"High", "Very High"}:
        rule_score += 0.05
    if food.transportation_conditions == "long_distance_rough" and any(
        w in str(mat["mechanical_strength"]).lower() for w in ("very high", "high")
    ):
        rule_score += 0.05

    # Format & functional domain fit adjustments so distinct categories win distinct real-world structures
    if needs_uv and uv == "Full":
        rule_score += 0.08
    if cat == "nuts_oily_snacks" and mid in {"SUP_MET_BOPP", "SUP_ALU_LAM"}:
        rule_score += 0.10
    if cat == "nuts_oily_snacks" and mid in {"SUP_KRAFT_VALVE", "SUP_GLASS_AMBER", "SUP_RETORT_POUCH"}:
        rule_score -= 0.08
    if cat == "dry_hygroscopic_powder" and mid in {"SUP_ALU_LAM", "SUP_MET_BOPP"}:
        rule_score += 0.08
    if cat in {"dry_hygroscopic_powder", "baby_food"} and mid in {"SUP_GLASS_AMBER", "SUP_RETORT_POUCH"}:
        rule_score -= 0.07
    if cat == "baby_food" and mid == "SUP_ALU_LAM":
        rule_score += 0.12
    if cat == "fresh_meat" and mid in {"SUP_MAP_RIGID_TRAY", "SUP_VAC_PA_PE"}:
        rule_score += 0.14
    if cat in {"processed_meat_map", "cheese_dairy"} and mid == "SUP_VAC_PA_PE":
        rule_score += 0.16
    if mid == "SUP_FIBC_JUMBO" and weight_g >= 50_000:
        rule_score += 0.20
    if mid == "SUP_HDPE_DRUM_LINER" and weight_g >= 10_000 and (cat == "sauces_pickles_oils" or food.moisture_content_pct >= 25.0):
        rule_score += 0.20
    if mid == "SUP_CRATE_EMAP_LINER" and cat == "fresh_produce" and weight_g >= 5_000:
        rule_score += 0.16
    if cat == "grains_legumes" and mid == "SUP_WOVEN_SACK" and weight_g < 50_000:
        rule_score += 0.15
    if cat == "spices_coffee_tea" and mid == "SUP_KRAFT_VALVE":
        rule_score += 0.15
    if cat == "sauces_pickles_oils" and mid in {"SUP_GLASS_AMBER", "SUP_RETORT_POUCH"}:
        rule_score += 0.16
    if cat == "bakery" and (mid in {"SUP_WAX_KRAFT", "SUP_BAGASSE_BOX"} or "greaseproof" in str(mat["base_material"]).lower()):
        rule_score += 0.15
    if cat == "bakery" and mtype in {"polymer", "composite"} and "phbv" in str(mat["base_material"]).lower():
        rule_score -= 0.18
    if cat == "fresh_produce" and mtype == "perforated":
        rule_score += 0.12

    if warnings:
        rule_score -= 0.10 * len(warnings)
    if disqualifiers:
        rule_score = min(rule_score * 0.25, 0.30)

    rule_score = max(0.0, min(1.0, rule_score))

    if disqualifiers:
        rule_label = "Unsuitable"
    elif d_otr <= 0.45 and d_wvtr <= 0.45 and not warnings:
        rule_label = "Suitable"
    elif rule_score >= 0.55:
        rule_label = "Conditional"
    else:
        rule_label = "Unsuitable"

    return {
        "d_otr": d_otr,
        "d_wvtr": d_wvtr,
        "barrier_score": round(barrier_score, 4),
        "rule_score": round(rule_score, 4),
        "rule_label": rule_label,
        "disqualifiers": disqualifiers,
        "warnings": warnings,
    }


def estimate_material_shelf_life(
    food: FoodCommodityInput, mat: dict[str, Any], specs: dict[str, Any], comp: dict[str, Any]
) -> dict[str, Any]:
    """Engineering shelf-life estimate (days) vs unpackaged/basic-wrap baseline."""
    desired = max(1, int(food.desired_shelf_life_days))
    cat = specs["inferred_category"]

    # Baseline unpackaged / simple wrap life
    if cat == "fresh_produce":
        baseline = max(2, round(desired * 0.38))
    elif cat in {"fresh_meat", "bakery"}:
        baseline = max(1, round(desired * 0.35))
    elif cat == "cheese_dairy":
        baseline = max(4, round(desired * 0.35))
    else:
        baseline = max(10, round(desired * 0.22))

    # Temperature acceleration factor (Q10 = 2.0 relative to nominal storage)
    ref_temp = 25.0 if food.storage_type == "ambient" else (4.0 if food.storage_type == "chilled" else -18.0)
    temp_delta = max(-10.0, min(15.0, food.storage_temp_c - ref_temp))
    temp_factor = 2.0 ** (-temp_delta / 10.0)

    # Barrier fit multiplier
    if comp["disqualifiers"]:
        est_days = max(1, round(baseline * 0.75))
    else:
        fit = 0.72 + 0.55 * comp["barrier_score"]
        if food.respiration_rate != "none" and float(mat["otr"]) >= specs["target_otr_min"]:
            fit += 0.10
        if not comp["warnings"]:
            fit += 0.05
        est_days = max(baseline + 1, round(desired * fit * temp_factor))

    gain_pct = round(((est_days - baseline) / max(1, baseline)) * 100.0)
    return {
        "estimated_shelf_life_days": est_days,
        "unpackaged_baseline_days": baseline,
        "shelf_life_extension_pct": max(0, gain_pct),
        "meets_target": est_days >= desired and not comp["disqualifiers"],
    }


def build_feature_row(food: FoodCommodityInput, mat: dict[str, Any], specs: dict[str, Any]) -> dict[str, float]:
    """Create numeric ML feature vector for a (food, material) pair."""
    otr = max(float(mat["otr"]), 1e-4)
    wvtr = max(float(mat["wvtr"]), 1e-4)
    grease_map = {"Low": 1.0, "Low-Moderate": 2.0, "Moderate": 3.0, "Good": 3.5, "High": 4.0, "Very High": 5.0}
    moist_sens_map = {"Zero": 0.0, "Very Low": 1.0, "Low": 2.0, "Low-Moderate": 2.5, "Moderate": 3.0, "High": 4.0, "Very High": 5.0}

    ms_key = str(mat["moisture_sensitivity"]).split("(")[0].strip()
    seal_score = 3.0 if "Excellent" in str(mat["sealability"]) else (2.0 if "Good" in str(mat["sealability"]) else 1.0)
    mech_score = 3.0 if "high" in str(mat["mechanical_strength"]).lower() else (2.0 if "moderate" in str(mat["mechanical_strength"]).lower() else 1.0)
    resp_num = {"none": 0.0, "low": 1.0, "medium": 2.0, "high": 3.0, "very_high": 4.0}.get(food.respiration_rate, 0.0)
    trans_num = {"local_gentle": 1.0, "regional_standard": 2.0, "long_distance_rough": 3.0}.get(food.transportation_conditions, 2.0)

    return {
        "moisture_content_pct": float(food.moisture_content_pct),
        "fat_oil_content_pct": float(food.fat_oil_content_pct),
        "ph": float(food.ph),
        "respiration_level": resp_num,
        "desired_shelf_life_days": float(food.desired_shelf_life_days),
        "storage_temp_c": float(food.storage_temp_c),
        "relative_humidity_pct": float(food.relative_humidity_pct),
        "transport_stress": trans_num,
        "log10_target_otr_min": math.log10(max(specs["target_otr_min"], 1e-4)),
        "log10_target_otr_max": math.log10(max(specs["target_otr_max"], 1e-4)),
        "log10_target_wvtr_min": math.log10(max(specs["target_wvtr_min"], 1e-4)),
        "log10_target_wvtr_max": math.log10(max(specs["target_wvtr_max"], 1e-4)),
        "log10_mat_otr": math.log10(otr),
        "log10_mat_wvtr": math.log10(wvtr),
        "otr_gap_log": _log_interval_distance(otr, specs["target_otr_min"], specs["target_otr_max"]),
        "wvtr_gap_log": _log_interval_distance(wvtr, specs["target_wvtr_min"], specs["target_wvtr_max"]),
        "temp_in_range": float(float(mat["min_temp_c"]) <= food.storage_temp_c <= float(mat["max_temp_c"])),
        "grease_resistance_score": grease_map.get(str(mat["grease_resistance"]).split("(")[0].strip(), 3.0),
        "moisture_sensitivity_score": moist_sens_map.get(ms_key, 3.0),
        "sealability_score": seal_score,
        "mechanical_score": mech_score,
        "is_sustainable": float(bool(mat["sustainable"])),
        "is_recyclable": float(bool(mat["recyclable"])),
        "is_map_suitable": float(bool(mat["map_suitable"])),
        "uv_barrier_score": 2.0 if str(mat.get("uv_light_barrier")) == "Full" else (1.0 if str(mat.get("uv_light_barrier")) == "Partial" else 0.0),
        "is_rigid_container": float(str(mat.get("material_type", "")).lower() in {"rigid_glass", "rigid_map", "fiber_molded"}),
    }


def generate_tailored_benefits(
    food: FoodCommodityInput, mat: dict[str, Any], specs: dict[str, Any], comp: dict[str, Any], shelf: dict[str, Any]
) -> list[str]:
    """Generate commodity-specific packaging benefits and value drivers."""
    benefits: list[str] = []
    if comp["d_otr"] <= 0.25:
        benefits.append(
            f"Matches target O2 permeability ({mat['otr']} vs {specs['target_otr_min']}–{specs['target_otr_max']} cm3/m2/day)"
        )
    if comp["d_wvtr"] <= 0.25:
        benefits.append(
            f"Matches target moisture barrier ({mat['wvtr']} vs {specs['target_wvtr_min']}–{specs['target_wvtr_max']} g/m2/day)"
        )
    if shelf["shelf_life_extension_pct"] > 0:
        benefits.append(
            f"Estimated {shelf['estimated_shelf_life_days']} days shelf life (+{shelf['shelf_life_extension_pct']}% vs unpackaged baseline)"
        )
    if food.respiration_rate != "none" and float(mat["otr"]) >= specs["target_otr_min"]:
        benefits.append("Maintains aerobic respiration balance to prevent off-odors and premature decay")
    if food.fat_oil_content_pct >= 15.0 and mat["grease_resistance"] in {"High", "Very High"}:
        benefits.append(f"{mat['grease_resistance']} grease resistance prevents oil migration and seal weakening")
    if bool(mat["sustainable"]):
        benefits.append(f"Sustainable choice ({mat['end_of_life']})")
    elif bool(mat["recyclable"]):
        benefits.append(f"Recyclable structure ({mat['end_of_life']})")

    for b in str(mat["benefits"]).split(" | "):
        if b and b not in benefits and len(benefits) < 6:
            benefits.append(b)
    return benefits


def get_material_image_url(mat: dict[str, Any]) -> str:
    """Map each packaging material to its distinct studio product image."""
    mid = str(mat.get("material_id", "")).upper()
    base = str(mat.get("base_material", "")).lower()
    mtype = str(mat.get("material_type", "")).lower()

    if "VAC_PA_PE" in mid or "nylon" in base:
        return "/static/images/materials/vacuum_nylon_pouch.png"
    if "MAP_RIGID_TRAY" in mid or mtype == "rigid_map":
        return "/static/images/materials/map_meat_tray.png"
    if "GLASS_AMBER" in mid or mtype == "rigid_glass":
        return "/static/images/materials/glass_jar_packaging.png"
    if "KRAFT_VALVE" in mid or "valve" in base:
        return "/static/images/materials/kraft_valve_coffee_pouch.png"
    if "WOVEN_SACK" in mid or "FIBC_JUMBO" in mid or "woven" in base:
        return "/static/images/materials/woven_grain_sack.png"
    if "HDPE_DRUM_LINER" in mid or mtype == "bulk_drum":
        return "/static/images/materials/polyolefin_pe_bag.png"
    if "BAGASSE_BOX" in mid or mtype == "fiber_molded" or "bagasse" in base:
        return "/static/images/materials/bagasse_takeaway_box.png"
    if "MET_BOPP" in mid or "metallized" in base:
        return "/static/images/materials/met_bopp.png"
    if "ALU_LAM" in mid or "RETORT_POUCH" in mid or "aluminum foil" in base or "retort" in base:
        return "/static/images/materials/alu_foil.png"
    if mtype == "perforated" or "micro-perforated" in base or "polyurethane" in base:
        return "/static/images/materials/breathable_produce_film.png"
    if "greaseproof paper" in base or "paperboard" in base or "wax bio-coated" in base or mtype == "fiber_wrap":
        return "/static/images/materials/greaseproof_paper.png"
    if "polylactic acid" in base or "phbv" in base or "pla-pbat" in base:
        return "/static/images/materials/compostable_pla_film.png"
    if "evoh" in base or "polyethylene terephthalate" in base or "pet" in base:
        return "/static/images/materials/clear_barrier_film.png"
    if any(k in base for k in ("polyethylene", "ldpe", "hdpe", "polypropylene", "polyvinyl")):
        return "/static/images/materials/polyolefin_pe_bag.png"
    return "/static/images/materials/biopolymer_edible_film.png"


def compute_spoilage_risk_profile(food: FoodCommodityInput, specs: dict[str, Any]) -> list[dict[str, Any]]:
    """Compute 4-axis commodity spoilage risk scores (0-100) to explain packaging priorities."""
    cat = specs["inferred_category"]
    moisture_risk = 88 if food.moisture_content_pct <= 8.0 else (68 if cat in {"bakery", "grains_legumes"} else 45)
    if food.relative_humidity_pct >= 75.0 and food.moisture_content_pct <= 12.0:
        moisture_risk = min(98, moisture_risk + 8)

    ox_risk = 92 if (food.fat_oil_content_pct >= 20.0 or cat in {"spices_coffee_tea", "nuts_oily_snacks", "baby_food"}) else (72 if food.fat_oil_content_pct >= 10.0 or cat in {"fresh_meat", "cheese_dairy"} else 38)
    if food.desired_shelf_life_days >= 180 and cat not in {"grains_legumes"}:
        ox_risk = min(98, ox_risk + 5)

    micro_risk = 90 if (food.moisture_content_pct >= 50.0 and food.storage_type != "frozen" and food.ph >= 4.6) else (62 if food.moisture_content_pct >= 25.0 else 22)
    if cat == "bakery":
        micro_risk = 78

    resp_map = {"none": 10, "low": 55, "medium": 75, "high": 90, "very_high": 98}
    resp_risk = resp_map.get(food.respiration_rate, 15)

    return [
        {"factor": "Moisture Ingress / Loss", "score": moisture_risk, "mitigation": f"Target WVTR <= {specs['target_wvtr_max']} g/m2/day" if cat != "bakery" else f"Controlled breathable WVTR ({specs['target_wvtr_min']}-{specs['target_wvtr_max']})"},
        {"factor": "Lipid Oxidation & Rancidity", "score": ox_risk, "mitigation": f"OTR <= {specs['target_otr_max']} + {specs['recommended_map_gas_composition']}" if resp_risk < 30 else "Aerobic respiration balance"},
        {"factor": "Microbial / Mold Growth", "score": micro_risk, "mitigation": "Low-O2/CO2 headspace + cold chain or 121 C thermal retort" if food.moisture_content_pct >= 35 else "Low water activity maintenance"},
        {"factor": "Postharvest Respiration", "score": resp_risk, "mitigation": f"High O2 transmission (>={specs['target_otr_min']}) via micro-perforation" if resp_risk >= 40 else "Non-respiring commodity"},
    ]


def compute_compliance_and_sealing(food: FoodCommodityInput, best: dict[str, Any] | None, specs: dict[str, Any]) -> dict[str, Any]:
    """Build FDA/EU/FSSAI safety notes and production sealing setup for the top pick."""
    notes: list[str] = []
    if best:
        notes.append(f"Primary Compliance Reference: {best.get('fda_eu_compliance', 'FDA 21 CFR 177 / EU 10/2011 Food-Contact')}.")
    if food.ph <= 4.5 and food.moisture_content_pct >= 25.0:
        notes.append("High-acid wet matrix (pH <= 4.5): verify acid-resistant sealant (CPP/PE or inert glass) to prevent delamination and metal leaching.")
    if food.fat_oil_content_pct >= 20.0:
        notes.append("High-fat simulant testing (EU Food Simulant D2 / fatty contact): require PFAS-free grease barrier and heat-seal oil-through strength test.")
    if best and "wheat gluten" in str(best.get("base_material", "")).lower():
        notes.append("Allergen Notice: Wheat-gluten bio-film triggers gluten allergen declaration under FDA/FSSAI.")
    if best and best.get("recyclable"):
        notes.append(f"EPR & Circularity: Eligible for {best['end_of_life']}.")
    elif best and best.get("compostable"):
        notes.append(f"Biodegradability Standard: {best['end_of_life']}.")
    else:
        notes.append("Food-contact virgin inner layer recommended; multilayer structures require industrial recovery labeling under EPR rules.")

    sealing = {
        "format_type": best.get("format_type", "Flexible Barrier Pouch") if best else "Custom Pack",
        "seal_temp_c": best.get("seal_temp_c", "130 - 160 C") if best else "130 - 160 C",
        "equipment_type": best.get("equipment_type", "VFFS / Band Sealer") if best else "Standard Heat Sealer",
        "uv_light_barrier": best.get("uv_light_barrier", "Partial") if best else "Partial",
        "map_gas": specs["recommended_map_gas_composition"],
    }
    return {"compliance_notes": notes, "equipment_and_sealing": sealing}


def compute_batch_costing(food: FoodCommodityInput, best: dict[str, Any] | None) -> dict[str, Any]:
    """Estimate pack geometry, volume discounts, rolls/pallets, and enterprise batch budget."""
    weight_g = max(1.0, min(2_000_000.0, float(food.pack_weight_g or 250.0)))
    qty = max(1, min(100_000_000, int(food.batch_quantity or 1000)))
    if not best:
        return {}

    mtype = str(best.get("material_type", "")).lower()
    rel_cost = float(best.get("relative_cost_index", 1.2))
    # Continuous geometric scaling across 1 g sachets up to 1,500 kg FIBC/IBC bulk totes
    scale = (weight_g / 250.0) ** 0.64
    area_m2 = round(max(0.015, 0.082 * scale), 4)

    if qty >= 500_000:
        volume_discount = 0.35
        scale_tier = "Enterprise Contract / Mass Tonnage"
    elif qty >= 50_000:
        volume_discount = 0.24
        scale_tier = "Industrial Commercial Run"
    elif qty >= 5_000:
        volume_discount = 0.12
        scale_tier = "Mid-Scale Wholesale Run"
    else:
        volume_discount = 0.0
        scale_tier = "Retail / Pilot Batch"

    if weight_g >= 50_000:
        scale_tier = f"Heavy Bulk Industrial ({scale_tier})"
    elif weight_g >= 5_000:
        scale_tier = f"Wholesale Bulk ({scale_tier})"

    if mtype == "rigid_glass":
        raw_unit_usd = 0.28 * ((weight_g / 250.0) ** 0.45) * (rel_cost / 2.25)
        pkg_weight_g = round(140.0 * ((weight_g / 250.0) ** 0.62), 1)
        size_label = f"{int(round(weight_g))} g Rigid Glass Jar + Lug Cap"
    elif mtype in {"rigid_map", "fiber_molded"}:
        raw_unit_usd = 0.14 * ((weight_g / 250.0) ** 0.5) * (rel_cost / 1.45)
        pkg_weight_g = round(24.0 * ((weight_g / 250.0) ** 0.58), 1)
        size_label = f"{int(round(weight_g))} g Rigid Tray / Clamshell"
    elif mtype == "bulk_fibc":
        raw_unit_usd = max(5.2, area_m2 * 1.15 * rel_cost)
        pkg_weight_g = round(area_m2 * 195.0, 1)
        kg_lbl = round(weight_g / 1000.0, 1)
        size_label = f"FIBC Jumbo Tote ({kg_lbl:g} kg bulk payload)"
    elif mtype == "bulk_drum":
        raw_unit_usd = max(3.4, area_m2 * 1.05 * rel_cost)
        pkg_weight_g = round(area_m2 * 165.0, 1)
        kg_lbl = round(weight_g / 1000.0, 1)
        size_label = f"HDPE Drum / IBC Aseptic Liner ({kg_lbl:g} kg payload)"
    else:
        raw_unit_usd = max(0.008, area_m2 * 0.44 * rel_cost)
        density_g_m2 = 70.0 if weight_g < 5000 else (115.0 if weight_g < 25000 else 155.0)
        pkg_weight_g = round(area_m2 * density_g_m2, 1)
        w_mm = int(round(145 * ((weight_g / 250.0) ** 0.33)))
        h_mm = int(round(220 * ((weight_g / 250.0) ** 0.33)))
        weight_lbl = f"{round(weight_g/1000.0, 2):g} kg" if weight_g >= 1000 else f"{int(round(weight_g))} g"
        size_label = f"{w_mm} x {h_mm} mm ({weight_lbl} unit)"

    unit_usd = round(max(0.005, raw_unit_usd * (1.0 - volume_discount)), 4)
    inr_rate = 85.0
    unit_inr = round(unit_usd * inr_rate, 2)
    batch_usd = round(unit_usd * qty, 2)
    batch_inr = round(unit_inr * qty, 2)
    total_pkg_kg = round((pkg_weight_g * qty) / 1000.0, 2)
    total_commodity_kg = round((weight_g * qty) / 1000.0, 2)
    total_commodity_tonnes = round(total_commodity_kg / 1000.0, 3)
    est_film_rolls = int(math.ceil(total_pkg_kg / 25.0)) if mtype not in {"rigid_glass", "rigid_map", "fiber_molded"} else 0
    est_pallets = max(1, int(math.ceil(total_commodity_kg / 850.0)))

    return {
        "pack_weight_g": round(weight_g, 1),
        "batch_quantity": qty,
        "scale_tier": scale_tier,
        "volume_discount_pct": int(round(volume_discount * 100)),
        "recommended_pack_size": size_label,
        "film_area_m2_per_unit": area_m2,
        "est_unit_cost_usd": unit_usd,
        "est_unit_cost_inr": unit_inr,
        "total_batch_cost_usd": batch_usd,
        "total_batch_cost_inr": batch_inr,
        "est_pack_material_g": pkg_weight_g,
        "total_packaging_weight_kg": total_pkg_kg,
        "total_commodity_kg": total_commodity_kg,
        "total_commodity_tonnes": total_commodity_tonnes,
        "estimated_film_rolls_25kg": est_film_rolls,
        "estimated_pallets": est_pallets,
    }


def _parse_bool(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    return str(val).strip().lower() in {"true", "1", "yes"}


def load_materials_catalog(data_dir: Path = DATA_DIR) -> list[dict[str, Any]]:
    with (data_dir / "packaging_materials_catalog.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for fk in ("otr", "wvtr", "test_temp_c", "test_rh_pct", "min_temp_c", "max_temp_c", "relative_cost_index"):
            r[fk] = float(r[fk])
        r["git_observations"] = int(r["git_observations"])
        r["sustainability_score"] = int(float(r["sustainability_score"]))
        for bk in ("otr_imputed", "wvtr_imputed", "sustainable", "recyclable", "compostable", "map_suitable"):
            r[bk] = _parse_bool(r[bk])
    return rows


def load_food_requirements(data_dir: Path = DATA_DIR) -> list[dict[str, Any]]:
    with (data_dir / "food_requirements_git.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for fk in ("min_otr", "max_otr", "min_wvtr", "max_wvtr"):
            r[fk] = float(r[fk])
    return rows


def load_food_commodities(data_dir: Path = DATA_DIR) -> list[dict[str, Any]]:
    p = data_dir / "food_commodities_catalog.csv"
    if not p.exists():
        return []
    with p.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for fk in ("moisture_content_pct", "fat_oil_content_pct", "ph", "storage_temp_c", "relative_humidity_pct"):
            r[fk] = float(r[fk])
        r["desired_shelf_life_days"] = int(float(r["desired_shelf_life_days"]))
    return rows


def load_observations(data_dir: Path = DATA_DIR) -> list[dict[str, Any]]:
    with (data_dir / "cleaned_git_observations.csv").open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


class PackagingRecommender:
    """Hybrid scientific + ML packaging recommendation engine."""

    def __init__(self, data_dir: Path = DATA_DIR, model_path: Path = MODEL_PATH) -> None:
        self.data_dir = data_dir
        self.model_path = model_path
        self.materials = load_materials_catalog(data_dir)
        self.food_reqs = load_food_requirements(data_dir)
        self.food_commodities = load_food_commodities(data_dir)
        self.observations = load_observations(data_dir)
        self.model = RandomForestModel.load(model_path) if model_path.exists() else None

    def reload_model(self) -> None:
        self.model = RandomForestModel.load(self.model_path) if self.model_path.exists() else None

    def recommend(self, food: FoodCommodityInput, top_k: int = 5) -> dict[str, Any]:
        specs = compute_target_specifications(food, self.food_reqs)
        materials = self.materials

        feature_rows = [build_feature_row(food, m, specs) for m in materials]
        ml_probs = None
        ml_classes: list[str] = []
        if self.model is not None:
            feat_names = self.model.feature_names_
            X = np.array([[row[c] for c in feat_names] for row in feature_rows], dtype=np.float64)
            ml_probs = self.model.predict_proba(X)
            ml_classes = list(self.model.classes_)

        candidates: list[dict[str, Any]] = []
        uncertain_pool: list[dict[str, Any]] = []

        for idx, mat in enumerate(materials):
            comp = evaluate_material_compatibility(food, mat, specs)
            shelf = estimate_material_shelf_life(food, mat, specs, comp)

            uncertainty_margin = 1.0
            if ml_probs is not None:
                probs_arr = ml_probs[idx]
                prob_map = {cls: float(probs_arr[j]) for j, cls in enumerate(ml_classes)}
                ml_score = prob_map.get("Suitable", 0.0) + 0.45 * prob_map.get("Conditional", 0.0)
                ml_label = max(prob_map, key=prob_map.get)
                ml_conf = round(prob_map[ml_label] * 100.0, 1)
                sorted_p = sorted(probs_arr.tolist(), reverse=True)
                uncertainty_margin = sorted_p[0] - sorted_p[1] if len(sorted_p) > 1 else 1.0
                combined = 0.55 * comp["rule_score"] + 0.45 * ml_score
            else:
                ml_label = comp["rule_label"]
                ml_conf = round(comp["rule_score"] * 100.0, 1)
                combined = comp["rule_score"]

            if comp["disqualifiers"]:
                combined = min(combined, 0.25)

            pref_bonus = 0.0
            if not comp["disqualifiers"]:
                if food.sustainability_preference == "eco_first":
                    if bool(mat["sustainable"]):
                        pref_bonus = 0.14
                    elif bool(mat["recyclable"]):
                        pref_bonus = 0.06
                elif food.sustainability_preference == "cost_optimized":
                    # Reward lower relative cost index while keeping barrier intact
                    pref_bonus = max(0.0, (1.6 - float(mat["relative_cost_index"])) * 0.12)
                elif food.sustainability_preference == "balanced":
                    if bool(mat["sustainable"]):
                        pref_bonus = 0.025
                    elif bool(mat["recyclable"]):
                        pref_bonus = 0.015

            # Category-format rank precision so best-in-class structures separate cleanly even when barrier fits tie
            cat_inferred = specs["inferred_category"]
            mid_u = str(mat["material_id"]).upper()
            domain_nudge = 0.0
            if cat_inferred == "nuts_oily_snacks":
                if mid_u == "SUP_MET_BOPP":
                    domain_nudge = 0.055
                elif mid_u == "SUP_ALU_LAM":
                    domain_nudge = 0.035
                elif mid_u in {"SUP_KRAFT_VALVE", "SUP_GLASS_AMBER", "SUP_RETORT_POUCH"}:
                    domain_nudge = -0.05
            elif cat_inferred == "spices_coffee_tea":
                if mid_u == "SUP_KRAFT_VALVE":
                    domain_nudge = 0.06
                elif mid_u == "SUP_ALU_LAM":
                    domain_nudge = 0.03
            elif cat_inferred == "cheese_dairy":
                if mid_u == "SUP_VAC_PA_PE":
                    domain_nudge = 0.065
            elif cat_inferred == "baby_food":
                if mid_u == "SUP_ALU_LAM":
                    domain_nudge = 0.065
                elif mid_u in {"SUP_GLASS_AMBER", "SUP_RETORT_POUCH"}:
                    domain_nudge = -0.04
            elif cat_inferred == "sauces_pickles_oils":
                if mid_u == "SUP_HDPE_DRUM_LINER" and float(food.pack_weight_g or 250.0) >= 10_000:
                    domain_nudge = 0.09
                elif mid_u == "SUP_GLASS_AMBER":
                    domain_nudge = 0.075
                elif mid_u == "SUP_RETORT_POUCH":
                    domain_nudge = 0.045
            elif cat_inferred == "grains_legumes":
                if mid_u == "SUP_FIBC_JUMBO" and float(food.pack_weight_g or 250.0) >= 50_000:
                    domain_nudge = 0.09
                elif mid_u == "SUP_WOVEN_SACK":
                    domain_nudge = 0.06
            elif cat_inferred == "fresh_produce" and float(food.pack_weight_g or 250.0) >= 5_000:
                if mid_u == "SUP_CRATE_EMAP_LINER":
                    domain_nudge = 0.08
            if float(food.pack_weight_g or 250.0) >= 50_000 and mid_u == "SUP_FIBC_JUMBO":
                domain_nudge = max(domain_nudge, 0.09)
            elif float(food.pack_weight_g or 250.0) >= 5_000 and mid_u == "SUP_WOVEN_SACK":
                domain_nudge = max(domain_nudge, 0.07)

            # Prevent multiple valid materials from saturating flat at 100.0 so fit+efficiency cleanly ranks #1
            cost_tie = -0.008 * float(mat["relative_cost_index"]) if not comp["disqualifiers"] else 0.0
            base_blend = combined * 0.89 + pref_bonus + (domain_nudge if not comp["disqualifiers"] else 0.0) + cost_tie
            final_score = round(max(1.0, min(99.5, base_blend * 100.0)), 1)
            benefits = generate_tailored_benefits(food, mat, specs, comp, shelf)

            item = {
                "material_id": mat["material_id"],
                "display_name": mat["display_name"],
                "image_url": get_material_image_url(mat),
                "base_material": mat["base_material"],
                "category": mat["category"],
                "material_type": mat["material_type"],
                "secondary_material": mat["secondary_material"],
                "otr": float(mat["otr"]),
                "wvtr": float(mat["wvtr"]),
                "log10_otr": round(math.log10(max(float(mat["otr"]), 1e-4)), 3),
                "log10_wvtr": round(math.log10(max(float(mat["wvtr"]), 1e-4)), 3),
                "otr_imputed": bool(mat["otr_imputed"]),
                "wvtr_imputed": bool(mat["wvtr_imputed"]),
                "git_observations": int(mat["git_observations"]),
                "source": mat["source"],
                "source_studies": str(mat.get("source_studies") or ""),
                "sustainable": bool(mat["sustainable"]),
                "recyclable": bool(mat["recyclable"]),
                "compostable": bool(mat["compostable"]),
                "sustainability_score": int(mat["sustainability_score"]),
                "cost_tier": mat["cost_tier"],
                "relative_cost_index": float(mat["relative_cost_index"]),
                "end_of_life": mat["end_of_life"],
                "typical_thickness_um": mat["typical_thickness_um"],
                "uv_light_barrier": str(mat.get("uv_light_barrier", "None")),
                "format_type": str(mat.get("format_type", "Flexible Film / Pouch")),
                "seal_temp_c": str(mat.get("seal_temp_c", "130 - 160 C")),
                "equipment_type": str(mat.get("equipment_type", "Heat Sealer")),
                "fda_eu_compliance": str(mat.get("fda_eu_compliance", "FDA 21 CFR 177 / EU 10/2011")),
                "sealability": mat["sealability"],
                "mechanical_strength": mat["mechanical_strength"],
                "grease_resistance": mat["grease_resistance"],
                "map_suitable": bool(mat["map_suitable"]),
                "match_score_pct": final_score,
                "suitability_status": "Unsuitable" if comp["disqualifiers"] else comp["rule_label"],
                "ml_predicted_class": ml_label,
                "ml_confidence_pct": ml_conf,
                "estimated_shelf_life_days": shelf["estimated_shelf_life_days"],
                "unpackaged_baseline_days": shelf["unpackaged_baseline_days"],
                "shelf_life_extension_pct": shelf["shelf_life_extension_pct"],
                "meets_shelf_life_target": shelf["meets_target"],
                "benefits": benefits,
                "warnings": comp["warnings"],
                "disqualifiers": comp["disqualifiers"],
                "limitations": [x for x in str(mat["limitations"]).split(" | ") if x],
            }
            candidates.append(item)

            if uncertainty_margin < 0.45:
                uncertain_pool.append({
                    "material_id": mat["material_id"],
                    "display_name": mat["display_name"],
                    "ml_predicted_class": ml_label,
                    "ml_confidence_pct": ml_conf,
                    "uncertainty_margin": round(uncertainty_margin, 3),
                    "reason": "Close boundary between Suitable / Conditional / Unsuitable — ideal for expert lab verification.",
                })

        candidates.sort(key=lambda x: (x["suitability_status"] != "Unsuitable", x["match_score_pct"]), reverse=True)
        valid = [c for c in candidates if c["suitability_status"] != "Unsuitable"]
        top_recommendations = (valid if valid else candidates)[:top_k]
        sustainable_alternatives = [
            c for c in candidates
            if (c["sustainable"] or c["recyclable"]) and c["suitability_status"] != "Unsuitable"
        ][:4]

        best = top_recommendations[0] if top_recommendations else None
        best_eco = sustainable_alternatives[0] if sustainable_alternatives else None
        sustainability_summary = {
            "best_overall_material": best["display_name"] if best else None,
            "best_eco_material": best_eco["display_name"] if best_eco else None,
            "best_eco_score": best_eco["sustainability_score"] if best_eco else 0,
            "best_eco_end_of_life": best_eco["end_of_life"] if best_eco else "No viable eco alternative met barrier gates",
            "eco_matches_shelf_life": best_eco["meets_shelf_life_target"] if best_eco else False,
            "circularity_note": (
                f"{best_eco['display_name']} offers a {best_eco['sustainability_score']}/100 sustainability score ({best_eco['end_of_life']})."
                if best_eco
                else "Strict high-barrier requirements currently require multilayer laminates; consider recyclable mono-PE/EVOH for medium shelf life."
            ),
        }

        uncertain_pool.sort(key=lambda x: x["uncertainty_margin"])

        map_points = [
            {
                "material_id": c["material_id"],
                "display_name": c["display_name"],
                "otr": c["otr"],
                "wvtr": c["wvtr"],
                "log10_otr": c["log10_otr"],
                "log10_wvtr": c["log10_wvtr"],
                "suitability_status": c["suitability_status"],
                "sustainable": c["sustainable"],
                "recyclable": c["recyclable"],
                "match_score_pct": c["match_score_pct"],
            }
            for c in candidates
        ]

        spoilage_risk_profile = compute_spoilage_risk_profile(food, specs)
        comp_seal = compute_compliance_and_sealing(food, best, specs)
        batch_costing = compute_batch_costing(food, best)

        return {
            "input_summary": asdict(food),
            "target_specifications": specs,
            "top_recommendations": top_recommendations,
            "sustainable_alternatives": sustainable_alternatives,
            "unsuitable_examples": [c for c in candidates if c["suitability_status"] == "Unsuitable"][:5],
            "sustainability_analysis": sustainability_summary,
            "spoilage_risk_profile": spoilage_risk_profile,
            "compliance_notes": comp_seal["compliance_notes"],
            "equipment_and_sealing": comp_seal["equipment_and_sealing"],
            "batch_costing": batch_costing,
            "permeability_map_points": map_points,
            "active_learning_uncertain": uncertain_pool[:4],
            "traceability_payload": {
                "commodity": food.commodity_name,
                "recommended_material": best["display_name"] if best else "N/A",
                "target_otr": f"{specs['target_otr_min']}-{specs['target_otr_max']} {specs['otr_unit']}",
                "target_wvtr": f"{specs['target_wvtr_min']}-{specs['target_wvtr_max']} {specs['wvtr_unit']}",
                "thickness_um": best["typical_thickness_um"] if best else specs["recommended_thickness_um"],
                "map_gas": specs["recommended_map_gas_composition"],
                "estimated_shelf_life_days": best["estimated_shelf_life_days"] if best else food.desired_shelf_life_days,
            },
            "model_active": self.model is not None,
        }

    def recommend_batch(self, foods: list[FoodCommodityInput], top_k: int = 3) -> dict[str, Any]:
        """Process multiple commodities in a single vectorized ML batch pass for enterprise scale."""
        if not foods:
            return {"count": 0, "results": [], "totals": {"total_commodity_tonnes": 0.0, "total_packaging_weight_kg": 0.0, "total_batch_cost_usd": 0.0, "total_batch_cost_inr": 0.0}}

        materials = self.materials
        specs_list = [compute_target_specifications(f, self.food_reqs) for f in foods]

        # Single vectorized RandomForest predict_proba across all (food x material) pairs
        ml_probs_all = None
        ml_classes: list[str] = []
        if self.model is not None:
            feat_names = self.model.feature_names_
            all_rows = [
                build_feature_row(f, m, specs_list[idx])
                for idx, f in enumerate(foods)
                for m in materials
            ]
            X_all = np.array([[r[c] for c in feat_names] for r in all_rows], dtype=np.float64)
            ml_probs_all = self.model.predict_proba(X_all)
            ml_classes = list(self.model.classes_)

        n_mats = len(materials)
        results: list[dict[str, Any]] = []
        sum_tonnes = 0.0
        sum_pkg_kg = 0.0
        sum_cost_usd = 0.0
        sum_cost_inr = 0.0

        for f_idx, food in enumerate(foods):
            specs = specs_list[f_idx]
            slice_probs = ml_probs_all[f_idx * n_mats : (f_idx + 1) * n_mats] if ml_probs_all is not None else None
            # Reuse core scoring logic deterministically per item
            candidates = []
            for m_idx, mat in enumerate(materials):
                comp = evaluate_material_compatibility(food, mat, specs)
                shelf = estimate_material_shelf_life(food, mat, specs, comp)
                if slice_probs is not None:
                    probs_arr = slice_probs[m_idx]
                    prob_map = {cls: float(probs_arr[j]) for j, cls in enumerate(ml_classes)}
                    ml_score = prob_map.get("Suitable", 0.0) + 0.45 * prob_map.get("Conditional", 0.0)
                    combined = 0.55 * comp["rule_score"] + 0.45 * ml_score
                else:
                    combined = comp["rule_score"]
                if comp["disqualifiers"]:
                    combined = min(combined, 0.25)

                pref_bonus = 0.0
                if not comp["disqualifiers"]:
                    if food.sustainability_preference == "eco_first":
                        pref_bonus = 0.14 if bool(mat["sustainable"]) else (0.06 if bool(mat["recyclable"]) else 0.0)
                    elif food.sustainability_preference == "cost_optimized":
                        pref_bonus = max(0.0, (1.6 - float(mat["relative_cost_index"])) * 0.12)
                    elif food.sustainability_preference == "balanced":
                        pref_bonus = 0.025 if bool(mat["sustainable"]) else (0.015 if bool(mat["recyclable"]) else 0.0)

                cost_tie = -0.008 * float(mat["relative_cost_index"]) if not comp["disqualifiers"] else 0.0
                score = round(max(1.0, min(99.5, (combined * 0.89 + pref_bonus + cost_tie) * 100.0)), 1)
                candidates.append({
                    "material_id": mat["material_id"],
                    "display_name": mat["display_name"],
                    "format_type": str(mat.get("format_type", "Flexible Film / Pouch")),
                    "otr": float(mat["otr"]),
                    "wvtr": float(mat["wvtr"]),
                    "relative_cost_index": float(mat["relative_cost_index"]),
                    "material_type": mat["material_type"],
                    "match_score_pct": score,
                    "suitability_status": "Unsuitable" if comp["disqualifiers"] else comp["rule_label"],
                    "estimated_shelf_life_days": shelf["estimated_shelf_life_days"],
                    "image_url": get_material_image_url(mat),
                })

            candidates.sort(key=lambda x: (x["suitability_status"] != "Unsuitable", x["match_score_pct"]), reverse=True)
            valid = [c for c in candidates if c["suitability_status"] != "Unsuitable"]
            top = (valid if valid else candidates)[:top_k]
            best = top[0] if top else None
            costing = compute_batch_costing(food, best)

            sum_tonnes += float(costing.get("total_commodity_tonnes", 0.0))
            sum_pkg_kg += float(costing.get("total_packaging_weight_kg", 0.0))
            sum_cost_usd += float(costing.get("total_batch_cost_usd", 0.0))
            sum_cost_inr += float(costing.get("total_batch_cost_inr", 0.0))

            results.append({
                "commodity_name": food.commodity_name,
                "inferred_category": specs["inferred_category"],
                "recommended_material": best["display_name"] if best else "N/A",
                "format_type": best["format_type"] if best else "N/A",
                "match_score_pct": best["match_score_pct"] if best else 0.0,
                "estimated_shelf_life_days": best["estimated_shelf_life_days"] if best else food.desired_shelf_life_days,
                "target_otr": f"{specs['target_otr_min']}-{specs['target_otr_max']}",
                "target_wvtr": f"{specs['target_wvtr_min']}-{specs['target_wvtr_max']}",
                "batch_costing": costing,
                "alternatives": top[1:],
            })

        return {
            "count": len(results),
            "results": results,
            "totals": {
                "total_commodity_tonnes": round(sum_tonnes, 3),
                "total_packaging_weight_kg": round(sum_pkg_kg, 2),
                "total_batch_cost_usd": round(sum_cost_usd, 2),
                "total_batch_cost_inr": round(sum_cost_inr, 2),
            },
        }
