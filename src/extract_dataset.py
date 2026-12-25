"""Extract, clean, and enrich packaging and food datasets from cloned repositories.

1. Packaging materials & permeability observations:
   Extracted from ``external/Food-Pack-Mapper`` (``processed.csv``,
   ``semi-processed.csv``, ``food_requirements.csv``), resolving per-second unit
   conversion anomalies and filtering text-mining outliers.
2. Food commodities catalog:
   Extracted from ``external/food-composition-ch/data/generic-foods.csv``
   (Swiss Food Composition Database) with laboratory water (moisture %) and
   total fat (%), enriched with FDA approximate pH ranges and UC Davis / USDA
   Handbook 66 postharvest respiration classifications.
"""

from __future__ import annotations

import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
GIT_REPO_DIR = PROJECT_ROOT / "external" / "Food-Pack-Mapper"
FOOD_COMP_CSV = PROJECT_ROOT / "external" / "food-composition-ch" / "data" / "generic-foods.csv"
IFCT_CSV = PROJECT_ROOT / "external" / "ifct2017" / "compositions" / "index.csv"
OUT_DIR = PROJECT_ROOT / "data" / "processed"

MIN_VALID_OTR = 1e-2
MAX_VALID_OTR = 5e5
MIN_VALID_WVTR = 1e-1
MAX_VALID_WVTR = 5e5

EXCLUDED_ANOMALOUS_DOCS = {
    "The effect of pre-treatment and process conditions on the gas barrier properties of fibrillated cellulose films and coatings: A review",
    "Water vapor and oxygen-barrier performance of corn–zein coated polypropylene films",
    "Water vapour permeability of poly(lactic acid) nanocomposites",
}

MATERIAL_PROFILES: dict[str, dict[str, Any]] = {
    "polylactic acid": {
        "display_name": "PLA (Polylactic Acid)",
        "category": "Bio-based / Compostable Polymer",
        "sustainable": True,
        "recyclable": False,
        "compostable": True,
        "sustainability_score": 84,
        "cost_tier": "$$ (Moderate)",
        "relative_cost_index": 1.45,
        "end_of_life": "Industrial composting (EN 13432 / ASTM D6400)",
        "sealability": "Good (heat-sealable, moderate seal strength)",
        "mechanical_strength": "High stiffness, moderate impact resistance",
        "grease_resistance": "Good",
        "moisture_sensitivity": "Moderate",
        "min_temp_c": 0,
        "max_temp_c": 45,
        "typical_thickness_um": "25 - 60",
        "map_suitable": True,
        "benefits": [
            "Bio-based and industrially compostable alternative to PET/PS",
            "High optical clarity and gloss for retail produce and bakery display",
            "Good grease/oil resistance and aroma retention",
            "Supports nanocomposite or micro-perforation modification for MAP",
        ],
        "limitations": [
            "Moderate-to-high WVTR makes pure PLA unsuitable for long-term dry crunchy snacks",
            "Low heat distortion temperature (~55 C); avoid hot-fill applications",
        ],
    },
    "PHBV": {
        "display_name": "PHBV (Polyhydroxybutyrate-co-valerate)",
        "category": "Bio-based / Biodegradable Polyester",
        "sustainable": True,
        "recyclable": False,
        "compostable": True,
        "sustainability_score": 90,
        "cost_tier": "$$$ (Premium)",
        "relative_cost_index": 2.2,
        "end_of_life": "Home/industrial compostable & soil/marine biodegradable",
        "default_otr": 65.0,
        "sealability": "Moderate (narrow heat-seal window)",
        "mechanical_strength": "Rigid, moderate tensile strength",
        "grease_resistance": "High",
        "moisture_sensitivity": "Low-Moderate",
        "min_temp_c": -10,
        "max_temp_c": 50,
        "typical_thickness_um": "30 - 80",
        "map_suitable": True,
        "benefits": [
            "Lower water-vapor and oxygen permeability than unmodified PLA",
            "Biodegradable in soil, compost, and marine environments",
            "Good resistance to oils, fats, and hydrolytic degradation",
        ],
        "limitations": [
            "Higher resin cost and narrower heat-sealing window than polyolefins",
        ],
    },
    "chitosan": {
        "display_name": "Chitosan Bio-film / Coating",
        "category": "Bio-polymer / Antimicrobial Film",
        "sustainable": True,
        "recyclable": False,
        "compostable": True,
        "sustainability_score": 92,
        "cost_tier": "$$$ (Specialty)",
        "relative_cost_index": 2.1,
        "end_of_life": "Biodegradable / compostable marine-derived polymer",
        "sealability": "Poor alone (best as coating on PE or paper)",
        "mechanical_strength": "Moderate tensile strength; sensitive to high RH",
        "grease_resistance": "High",
        "moisture_sensitivity": "High (hydrophilic unless blended/coated)",
        "min_temp_c": 0,
        "max_temp_c": 35,
        "typical_thickness_um": "20 - 50",
        "map_suitable": False,
        "benefits": [
            "Intrinsic antimicrobial and antifungal activity extends chilled food shelf life",
            "Strong oxygen barrier at low-to-moderate relative humidity",
            "Derived from upcycled crustacean shell waste",
        ],
        "limitations": [
            "WVTR rises sharply at high RH (>75%) unless laminated or blended with lipids/PE",
        ],
    },
    "fish gelatin": {
        "display_name": "Fish Gelatin Bio-Film",
        "category": "Protein Bio-polymer",
        "sustainable": True,
        "recyclable": False,
        "compostable": True,
        "sustainability_score": 88,
        "cost_tier": "$$ (Moderate-High)",
        "relative_cost_index": 1.85,
        "end_of_life": "Biodegradable / edible protein matrix",
        "sealability": "Moderate (impulse/solvent sealable)",
        "mechanical_strength": "Good tensile strength when reinforced with nanoclay",
        "grease_resistance": "High",
        "moisture_sensitivity": "High",
        "min_temp_c": 0,
        "max_temp_c": 30,
        "typical_thickness_um": "40 - 100",
        "map_suitable": False,
        "benefits": [
            "Strong oxygen barrier (OTR ~1-4 cm3/m2/day) protects fat-rich foods from oxidation",
            "Nanoclay (montmorillonite) reduces both WVTR and OTR by ~50-70%",
            "Valorizes seafood processing by-products",
        ],
        "limitations": [
            "High WVTR (>700 g/m2/day); unsuitable for moisture-sensitive dry foods alone",
        ],
    },
    "polyethylene": {
        "display_name": "PE (Polyethylene / Coated PE)",
        "category": "Conventional Recyclable Polyolefin",
        "sustainable": False,
        "recyclable": True,
        "compostable": False,
        "sustainability_score": 52,
        "cost_tier": "$ (Economy)",
        "relative_cost_index": 1.0,
        "end_of_life": "Recyclable (#4 LDPE / #2 HDPE flexible film stream)",
        "default_otr": 3500.0,
        "sealability": "Excellent (wide heat-seal window, strong hermetic seals)",
        "mechanical_strength": "High toughness, puncture resistance, and flexibility",
        "grease_resistance": "Moderate (improved with chitosan coating)",
        "moisture_sensitivity": "Very Low",
        "min_temp_c": -40,
        "max_temp_c": 70,
        "typical_thickness_um": "25 - 80",
        "map_suitable": True,
        "benefits": [
            "Excellent moisture barrier and reliable heat-sealing across chilled and frozen chains",
            "High tear and puncture resistance for rough or heavy distribution",
            "Mono-material PE supports flexible-film recycling streams",
        ],
        "limitations": [
            "High OTR alone; requires EVOH, PVDC, or chitosan coating for oxygen-sensitive products",
        ],
    },
    "LDPE": {
        "display_name": "LDPE (Low-Density Polyethylene)",
        "category": "Conventional Recyclable Polyolefin",
        "sustainable": False,
        "recyclable": True,
        "compostable": False,
        "sustainability_score": 50,
        "cost_tier": "$ (Economy)",
        "relative_cost_index": 0.9,
        "end_of_life": "Recyclable (#4 LDPE film drop-off)",
        "default_otr": 5000.0,
        "sealability": "Excellent (low-temperature fast heat seal)",
        "mechanical_strength": "High flexibility, impact & cold-crack resistance",
        "grease_resistance": "Low-Moderate",
        "moisture_sensitivity": "Very Low",
        "min_temp_c": -50,
        "max_temp_c": 65,
        "typical_thickness_um": "30 - 100",
        "map_suitable": True,
        "benefits": [
            "Cost-effective moisture barrier with reliable sealing through minor dust/oil",
            "Retains flexibility at frozen (-20 C) and chilled (4 C) temperatures",
            "High gas permeability can support moderately respiring produce or bakery",
        ],
        "limitations": [
            "Poor oxygen and aroma barrier; unsuitable for long-shelf-life oily or oxygen-sensitive foods",
        ],
    },
    "HDPE": {
        "display_name": "HDPE (High-Density Polyethylene)",
        "category": "Conventional Recyclable Polyolefin",
        "sustainable": False,
        "recyclable": True,
        "compostable": False,
        "sustainability_score": 56,
        "cost_tier": "$ (Economy)",
        "relative_cost_index": 1.05,
        "end_of_life": "Widely recyclable (#2 HDPE)",
        "default_otr": 1800.0,
        "sealability": "Good (higher seal temperature than LDPE)",
        "mechanical_strength": "High rigidity, tensile strength, and puncture resistance",
        "grease_resistance": "Good",
        "moisture_sensitivity": "Very Low",
        "min_temp_c": -40,
        "max_temp_c": 90,
        "typical_thickness_um": "25 - 80",
        "map_suitable": False,
        "benefits": [
            "Stronger moisture and grease barrier than LDPE at lower thickness",
            "Rigid and durable for bulk dry grains, cereals, and chilled dairy",
            "Widely recycled (#2 HDPE)",
        ],
        "limitations": [
            "Moderate-to-high oxygen permeability; pair with barrier layers for oxidation-prone foods",
        ],
    },
    "polypropylene": {
        "display_name": "PP / BOPP (Polypropylene)",
        "category": "Conventional Recyclable Polyolefin",
        "sustainable": False,
        "recyclable": True,
        "compostable": False,
        "sustainability_score": 55,
        "cost_tier": "$ (Economy)",
        "relative_cost_index": 1.0,
        "end_of_life": "Recyclable (#5 PP mono-material)",
        "default_otr": 1600.0,
        "default_wvtr": 8.0,
        "sealability": "Good (co-extruded or heat-sealable BOPP)",
        "mechanical_strength": "High tensile strength, stiffness, and clarity",
        "grease_resistance": "High",
        "moisture_sensitivity": "Very Low",
        "min_temp_c": -10,
        "max_temp_c": 110,
        "typical_thickness_um": "20 - 50",
        "map_suitable": True,
        "benefits": [
            "Low WVTR keeps dry snacks, biscuits, and bakery products crisp",
            "Excellent grease/oil resistance and high heat tolerance",
            "Micro-perforated BOPP is an industry standard for respiring fresh produce",
        ],
        "limitations": [
            "Unmodified PP becomes brittle below -10 C and has moderate-high OTR",
        ],
    },
    "polyethylene terephthalate": {
        "display_name": "PET (Polyethylene Terephthalate)",
        "category": "Conventional Recyclable Polyester",
        "sustainable": False,
        "recyclable": True,
        "compostable": False,
        "sustainability_score": 58,
        "cost_tier": "$$ (Moderate)",
        "relative_cost_index": 1.25,
        "end_of_life": "Widely recyclable (#1 PET)",
        "default_otr": 45.0,
        "default_wvtr": 18.0,
        "sealability": "Fair alone (usually laminated with PE/CPP seal layer)",
        "mechanical_strength": "Very high tensile strength, puncture & dimensional stability",
        "grease_resistance": "Very High",
        "moisture_sensitivity": "Low",
        "min_temp_c": -40,
        "max_temp_c": 120,
        "typical_thickness_um": "12 - 50",
        "map_suitable": True,
        "benefits": [
            "Strong mechanical strength and puncture resistance for rough transport",
            "Good oxygen, CO2, and aroma barrier; enhanced further with nanoclay (OMMT)",
            "Widely recycled (#1 PET) with crystal-clear product visibility",
        ],
        "limitations": [
            "Requires a PE or CPP inner layer for reliable heat sealing in flexible pouches",
        ],
    },
    "EVOH": {
        "display_name": "EVOH Co-extruded High-Barrier Film",
        "category": "High-Barrier Multilayer Polymer",
        "sustainable": False,
        "recyclable": False,
        "compostable": False,
        "sustainability_score": 32,
        "cost_tier": "$$$ (Premium)",
        "relative_cost_index": 1.9,
        "end_of_life": "Multilayer (limited recyclability unless <5% EVOH in PE)",
        "default_otr": 0.5,
        "default_wvtr": 4.0,
        "sealability": "Excellent (when co-extruded with PE/PP outer skins)",
        "mechanical_strength": "High barrier integrity in multilayer structures",
        "grease_resistance": "Very High",
        "moisture_sensitivity": "Moderate (must be sandwiched inside PE/PP)",
        "min_temp_c": -30,
        "max_temp_c": 85,
        "typical_thickness_um": "50 - 90 (multilayer)",
        "map_suitable": True,
        "benefits": [
            "Ultra-low OTR (<1 cm3/m2/day) prevents lipid rancidity, staling, and color loss",
            "Ideal for MAP meat, cheese, roasted nuts, and shelf-stable sauces",
            "Transparent alternative to foil laminates for retail visibility",
        ],
        "limitations": [
            "EVOH layer loses oxygen barrier if exposed directly to high humidity without polyolefin skins",
        ],
    },
    "greaseproof paper": {
        "display_name": "Chitosan-Coated Greaseproof Paper",
        "category": "Fiber-Based Bio-Coated Packaging",
        "sustainable": True,
        "recyclable": True,
        "compostable": True,
        "sustainability_score": 91,
        "cost_tier": "$$ (Moderate)",
        "relative_cost_index": 1.35,
        "end_of_life": "Recyclable & compostable PFAS-free fiber",
        "default_wvtr": 900.0,
        "sealability": "Moderate (fold/adhesive or bio-wax seal)",
        "mechanical_strength": "Moderate tear resistance",
        "grease_resistance": "Very High",
        "moisture_sensitivity": "Moderate",
        "min_temp_c": 0,
        "max_temp_c": 50,
        "typical_thickness_um": "50 - 90",
        "map_suitable": False,
        "benefits": [
            "High WVTR prevents condensation and sogginess in warm bakery goods",
            "Excellent grease barrier without PFAS fluorochemicals",
            "Renewable fiber-based and biodegradable",
        ],
        "limitations": [
            "Not suitable for long-shelf-life dry snacks or oxygen-sensitive products",
        ],
    },
    "methylcellulose": {
        "display_name": "Methylcellulose Edible/Bio-Film",
        "category": "Cellulose Bio-polymer",
        "sustainable": True,
        "recyclable": False,
        "compostable": True,
        "sustainability_score": 86,
        "cost_tier": "$$$ (Specialty)",
        "relative_cost_index": 1.95,
        "end_of_life": "Edible / home compostable cellulose derivative",
        "sealability": "Poor (best as coating or inner wrap)",
        "mechanical_strength": "Moderate flexibility",
        "grease_resistance": "High",
        "moisture_sensitivity": "High",
        "min_temp_c": 0,
        "max_temp_c": 35,
        "typical_thickness_um": "25 - 60",
        "map_suitable": False,
        "benefits": [
            "Good oxygen and lipid barrier (~7 cm3/m2/day OTR)",
            "Edible/compostable cellulose derivative",
        ],
        "limitations": [
            "Very high WVTR (>4000 g/m2/day); unsuitable where moisture loss or gain must be prevented",
        ],
    },
    "carrot puree": {
        "display_name": "Carrot Puree / Hydrocolloid Bio-Film",
        "category": "Edible / Agricultural By-product Film",
        "sustainable": True,
        "recyclable": False,
        "compostable": True,
        "sustainability_score": 94,
        "cost_tier": "$$ (Moderate)",
        "relative_cost_index": 1.6,
        "end_of_life": "Edible / home compostable agricultural upcycle",
        "sealability": "Poor",
        "mechanical_strength": "Low-Moderate",
        "grease_resistance": "Moderate",
        "moisture_sensitivity": "Very High",
        "min_temp_c": 2,
        "max_temp_c": 25,
        "typical_thickness_um": "60 - 120",
        "map_suitable": False,
        "benefits": [
            "Good oxygen barrier (~12 cm3/m2/day) from food-grade agricultural upcycling",
            "High WVTR avoids condensation on fresh-cut produce",
        ],
        "limitations": [
            "Extremely high WVTR and low mechanical durability; unsuitable for humid transport",
        ],
    },
    "cellophane": {
        "display_name": "Regenerated Cellulose (Cellophane)",
        "category": "Bio-based Compostable Film",
        "sustainable": True,
        "recyclable": False,
        "compostable": True,
        "sustainability_score": 87,
        "cost_tier": "$$ (Moderate)",
        "relative_cost_index": 1.5,
        "end_of_life": "Home & industrial compostable cellulose",
        "default_otr": 12.0,
        "sealability": "Good (when nitrocellulose/PVDC coated)",
        "mechanical_strength": "High stiffness, dead-fold retention",
        "grease_resistance": "Very High",
        "moisture_sensitivity": "High (uncoated) / Moderate (coated)",
        "min_temp_c": 0,
        "max_temp_c": 50,
        "typical_thickness_um": "25 - 45",
        "map_suitable": False,
        "benefits": [
            "Breathable moisture vapor yet low oxygen transmission when dry",
            "Plastic-free compostable cellulose film with crisp twist/dead-fold properties",
        ],
        "limitations": [
            "Uncoated cellophane swells and loses barrier in high humidity",
        ],
    },
    "oat starch": {
        "display_name": "Oat Starch Bio-Film",
        "category": "Starch Bio-polymer",
        "sustainable": True,
        "recyclable": False,
        "compostable": True,
        "sustainability_score": 89,
        "cost_tier": "$$ (Moderate)",
        "relative_cost_index": 1.4,
        "end_of_life": "Home compostable starch bio-polymer",
        "default_otr": 35.0,
        "sealability": "Fair",
        "mechanical_strength": "Low-Moderate",
        "grease_resistance": "Moderate",
        "moisture_sensitivity": "High",
        "min_temp_c": 0,
        "max_temp_c": 30,
        "typical_thickness_um": "40 - 90",
        "map_suitable": False,
        "benefits": [
            "Lower WVTR than corn/wheat starch films while remaining fully biodegradable",
            "Supports short-shelf-life dry or bakery applications",
        ],
        "limitations": [
            "Sensitive to high humidity and heavy mechanical stress",
        ],
    },
    "starch": {
        "display_name": "Thermoplastic Starch Bio-Film",
        "category": "Starch Bio-polymer",
        "sustainable": True,
        "recyclable": False,
        "compostable": True,
        "sustainability_score": 90,
        "cost_tier": "$ (Low-Moderate)",
        "relative_cost_index": 1.25,
        "end_of_life": "Home & soil biodegradable",
        "default_wvtr": 1400.0,
        "sealability": "Fair (moisture-assisted heat seal)",
        "mechanical_strength": "Low-Moderate",
        "grease_resistance": "Good",
        "moisture_sensitivity": "High",
        "min_temp_c": 0,
        "max_temp_c": 35,
        "typical_thickness_um": "35 - 80",
        "map_suitable": False,
        "benefits": [
            "Low OTR when dry (<15 cm3/m2/day) at low cost from renewable crop starch",
            "Fully compostable and biodegradable",
        ],
        "limitations": [
            "High WVTR and humidity sensitivity require blending with PBAT/PLA for wet foods",
        ],
    },
    "wheat gluten": {
        "display_name": "Wheat Gluten Protein Bio-Film",
        "category": "Protein Bio-polymer",
        "sustainable": True,
        "recyclable": False,
        "compostable": True,
        "sustainability_score": 88,
        "cost_tier": "$$ (Moderate)",
        "relative_cost_index": 1.5,
        "end_of_life": "Biodegradable / compostable protein film",
        "default_otr": 25.0,
        "sealability": "Poor (best as paper coating)",
        "mechanical_strength": "Low-Moderate",
        "grease_resistance": "High",
        "moisture_sensitivity": "Very High",
        "min_temp_c": 0,
        "max_temp_c": 35,
        "typical_thickness_um": "30 - 70",
        "map_suitable": False,
        "benefits": [
            "Strong oxygen and aroma barrier at low-to-moderate humidity",
            "Excellent grease resistance for short-term bakery/dry wraps",
        ],
        "limitations": [
            "Very high WVTR and allergen labeling consideration (gluten)",
        ],
    },
    "whey protein isolate": {
        "display_name": "Whey Protein Isolate (WPI) Bio-Film",
        "category": "Dairy Protein Bio-polymer",
        "sustainable": True,
        "recyclable": False,
        "compostable": True,
        "sustainability_score": 87,
        "cost_tier": "$$ (Moderate-High)",
        "relative_cost_index": 1.75,
        "end_of_life": "Edible / biodegradable dairy-byproduct film",
        "default_wvtr": 3200.0,
        "sealability": "Fair",
        "mechanical_strength": "Moderate flexibility",
        "grease_resistance": "High",
        "moisture_sensitivity": "High",
        "min_temp_c": 0,
        "max_temp_c": 35,
        "typical_thickness_um": "40 - 80",
        "map_suitable": False,
        "benefits": [
            "Upcycles dairy whey waste into transparent edible oxygen-barrier coatings",
            "Good lipid/oil resistance for cheese or nut coatings",
        ],
        "limitations": [
            "High WVTR unless plasticized/laminated with beeswax or polyolefin",
        ],
    },
    "SPI": {
        "display_name": "Soy Protein Isolate (SPI) Bio-Film",
        "category": "Plant Protein Bio-polymer",
        "sustainable": True,
        "recyclable": False,
        "compostable": True,
        "sustainability_score": 88,
        "cost_tier": "$$ (Moderate)",
        "relative_cost_index": 1.55,
        "end_of_life": "Biodegradable / edible plant-protein matrix",
        "default_otr": 20.0,
        "sealability": "Poor",
        "mechanical_strength": "Low-Moderate",
        "grease_resistance": "High",
        "moisture_sensitivity": "Very High",
        "min_temp_c": 0,
        "max_temp_c": 35,
        "typical_thickness_um": "40 - 90",
        "map_suitable": False,
        "benefits": [
            "Low oxygen permeability when combined with corn zein bilayer",
            "Renewable plant-based film suitable for short-term dry/oily foods",
        ],
        "limitations": [
            "Very high WVTR (>40,000 g/m2/day); swells in humid storage",
        ],
    },
    "soluble soybean polysaccharide": {
        "display_name": "Soluble Soybean Polysaccharide Film",
        "category": "Polysaccharide Bio-polymer",
        "sustainable": True,
        "recyclable": False,
        "compostable": True,
        "sustainability_score": 89,
        "cost_tier": "$$ (Moderate)",
        "relative_cost_index": 1.65,
        "end_of_life": "Edible / biodegradable agricultural film",
        "default_otr": 45.0,
        "sealability": "Poor",
        "mechanical_strength": "Moderate",
        "grease_resistance": "Good",
        "moisture_sensitivity": "High",
        "min_temp_c": 0,
        "max_temp_c": 35,
        "typical_thickness_um": "35 - 70",
        "map_suitable": False,
        "benefits": [
            "Transparent biodegradable film derived from soybean processing residue",
            "Good oxygen barrier at low RH",
        ],
        "limitations": [
            "High WVTR (>10,000 g/m2/day) limits use for dry moisture-sensitive products",
        ],
    },
    "polyurethane": {
        "display_name": "Polyurethane (PU) Breathable Membrane",
        "category": "Specialty Gas-Permeable Polymer",
        "sustainable": False,
        "recyclable": False,
        "compostable": False,
        "sustainability_score": 30,
        "cost_tier": "$$$ (Specialty)",
        "relative_cost_index": 2.3,
        "end_of_life": "Industrial recovery / non-recyclable",
        "default_wvtr": 450.0,
        "sealability": "Good (heat & RF sealable)",
        "mechanical_strength": "Very high elasticity and puncture toughness",
        "grease_resistance": "Very High",
        "moisture_sensitivity": "Low",
        "min_temp_c": -30,
        "max_temp_c": 80,
        "typical_thickness_um": "25 - 60",
        "map_suitable": True,
        "benefits": [
            "High OTR (5,000-10,000+ cm3/m2/day) supports respiring produce EMAP without perforations",
            "Silica/OMMT nanocomposites allow fine tuning of CO2/O2 selectivity",
        ],
        "limitations": [
            "Higher cost and non-recyclable compared with micro-perforated BOPP or PLA",
        ],
    },
    "polyvinyl chloride": {
        "display_name": "PVC Cling / Barrier Film",
        "category": "Conventional Polymer",
        "sustainable": False,
        "recyclable": False,
        "compostable": False,
        "sustainability_score": 20,
        "cost_tier": "$ (Economy)",
        "relative_cost_index": 0.95,
        "end_of_life": "Non-recyclable (#3 PVC, discouraged in circular packaging)",
        "default_otr": 150.0,
        "sealability": "Good (cling & heat seal)",
        "mechanical_strength": "Good stretch, clarity, and puncture resistance",
        "grease_resistance": "Good",
        "moisture_sensitivity": "Low",
        "min_temp_c": -15,
        "max_temp_c": 60,
        "typical_thickness_um": "15 - 40",
        "map_suitable": True,
        "benefits": [
            "High optical clarity and anti-fog cling for retail chilled trays",
        ],
        "limitations": [
            "Low sustainability score (#3 PVC); PE or PLA stretch films are preferred",
        ],
    },
}

SUPPLEMENTAL_STRUCTURES: list[dict[str, Any]] = [
    {
        "material_id": "SUP_MET_BOPP",
        "base_material": "metallized BOPP laminate",
        "display_name": "Metallized BOPP / PE Laminate (Met-BOPP)",
        "material_type": "laminate",
        "secondary_material": "aluminum metallization + PE seal",
        "category": "High-Barrier Metallized Laminate",
        "otr": 1.2,
        "wvtr": 1.0,
        "sustainable": False,
        "recyclable": False,
        "compostable": False,
        "sustainability_score": 34,
        "cost_tier": "$$ (Moderate)",
        "relative_cost_index": 1.35,
        "end_of_life": "Multilayer recovery (not curbside recyclable)",
        "sealability": "Excellent (high-speed fin & lap heat sealing)",
        "mechanical_strength": "High tensile strength and flex-crack resistance",
        "grease_resistance": "Very High",
        "moisture_sensitivity": "Very Low",
        "min_temp_c": -20,
        "max_temp_c": 60,
        "typical_thickness_um": "40 - 65",
        "map_suitable": True,
        "source": "packaging_science_reference",
        "source_studies": "Standard snack & dry food barrier laminate reference",
        "benefits": [
            "Blocks light, oxygen (OTR ~1.2), and moisture (WVTR ~1.0) to prevent lipid rancidity and crispness loss",
            "Significantly lower cost and material weight than full aluminum foil laminates",
            "Ideal for potato chips, fried snacks, roasted nuts, and dry powders",
        ],
        "limitations": [
            "Multilayer metallized structure is not recyclable in standard mono-material streams",
        ],
    },
    {
        "material_id": "SUP_ALU_LAM",
        "base_material": "aluminum foil laminate",
        "display_name": "Aluminum Foil Laminate (PET / Al / PE)",
        "material_type": "laminate",
        "secondary_material": "aluminum foil + PET/PE",
        "category": "Ultra-High Barrier Laminate",
        "otr": 0.15,
        "wvtr": 0.25,
        "sustainable": False,
        "recyclable": False,
        "compostable": False,
        "sustainability_score": 25,
        "cost_tier": "$$$ (Premium)",
        "relative_cost_index": 2.15,
        "end_of_life": "Non-recyclable multilayer laminate",
        "sealability": "Excellent (hermetic PE/CPP inner seal layer)",
        "mechanical_strength": "Very high puncture and burst strength",
        "grease_resistance": "Very High",
        "moisture_sensitivity": "Zero",
        "min_temp_c": -40,
        "max_temp_c": 121,
        "typical_thickness_um": "75 - 120",
        "map_suitable": True,
        "source": "packaging_science_reference",
        "source_studies": "Ultra-high barrier retort & hygroscopic dry-food laminate reference",
        "benefits": [
            "Near-zero OTR and WVTR preserves vitamins, aroma, and crispness for 6-18+ months",
            "Complete UV/light protection prevents photo-oxidation in baby food, coffee, and nuts",
            "Supports vacuum, nitrogen-flushed, and retort applications",
        ],
        "limitations": [
            "Opaque (no product visibility), higher cost, and difficult to recycle",
        ],
    },
    {
        "material_id": "SUP_MONO_PE_EVOH",
        "base_material": "recyclable PE-EVOH mono-material",
        "display_name": "Recyclable High-Barrier PE/EVOH (<5% EVOH)",
        "material_type": "coextruded",
        "secondary_material": "EVOH barrier core (<5%)",
        "category": "Recyclable High-Barrier Mono-Polyolefin",
        "otr": 1.8,
        "wvtr": 2.2,
        "sustainable": False,
        "recyclable": True,
        "compostable": False,
        "sustainability_score": 74,
        "cost_tier": "$$ (Moderate-High)",
        "relative_cost_index": 1.55,
        "end_of_life": "Recyclable in #4 PE flexible-film streams (APR/CEFLEX compliant)",
        "sealability": "Excellent (hermetic PE-to-PE heat seal)",
        "mechanical_strength": "High toughness, puncture & cold resistance",
        "grease_resistance": "High",
        "moisture_sensitivity": "Very Low",
        "min_temp_c": -35,
        "max_temp_c": 75,
        "typical_thickness_um": "50 - 80",
        "map_suitable": True,
        "source": "packaging_science_reference",
        "source_studies": "CEFLEX / APR recyclable mono-PE high-barrier flexible pouch standard",
        "benefits": [
            "Combines <2 OTR/WVTR high barrier with #4 PE mono-material recyclability",
            "Strong cold-chain toughness for frozen/chilled foods, coffee, cheese, and snacks",
            "Transparent or printable alternative to non-recyclable metallized/foil laminates",
        ],
        "limitations": [
            "No light/UV barrier unless printed; slightly higher OTR than aluminum foil for 18+ month storage",
        ],
    },
    {
        "material_id": "SUP_MICROPERF_PLA",
        "base_material": "micro-perforated PLA",
        "display_name": "Micro-Perforated Breathable PLA Film",
        "material_type": "perforated",
        "secondary_material": "laser micro-perforations",
        "category": "Breathable Bio-based MAP Film",
        "otr": 35000.0,
        "wvtr": 450.0,
        "sustainable": True,
        "recyclable": False,
        "compostable": True,
        "sustainability_score": 86,
        "cost_tier": "$$ (Moderate-High)",
        "relative_cost_index": 1.65,
        "end_of_life": "Industrially compostable bio-based EMAP film",
        "sealability": "Good (heat-sealable tray lidding or flow-wrap)",
        "mechanical_strength": "Good clarity and stiffness",
        "grease_resistance": "Good",
        "moisture_sensitivity": "Moderate",
        "min_temp_c": 0,
        "max_temp_c": 35,
        "typical_thickness_um": "25 - 40",
        "map_suitable": True,
        "source": "Food-Pack-Mapper (materials.csv) + EMAP literature",
        "source_studies": "Design of biodegradable EMAP for fresh produce using micro-perforated PLA",
        "benefits": [
            "Engineered high OTR (10,000-100,000+) prevents anaerobic spoilage in respiring produce",
            "Balances O2/CO2 headspace to slow senescence while limiting wilting",
            "Compostable bio-based alternative to micro-perforated BOPP",
        ],
        "limitations": [
            "Perforation density must be matched to produce respiration rate; unsuitable for dry foods",
        ],
    },
    {
        "material_id": "SUP_MICROPERF_BOPP",
        "base_material": "micro-perforated BOPP",
        "display_name": "Micro-Perforated Breathable BOPP Film",
        "material_type": "perforated",
        "secondary_material": "laser micro-perforations",
        "category": "Breathable Recyclable MAP Film",
        "otr": 45000.0,
        "wvtr": 15.0,
        "sustainable": False,
        "recyclable": True,
        "compostable": False,
        "sustainability_score": 60,
        "cost_tier": "$ (Economy-Moderate)",
        "relative_cost_index": 1.15,
        "end_of_life": "Recyclable (#5 PP mono-material)",
        "sealability": "Excellent (high-speed flow wrap & anti-fog sealing)",
        "mechanical_strength": "High clarity, stiffness, and puncture resistance",
        "grease_resistance": "High",
        "moisture_sensitivity": "Very Low",
        "min_temp_c": -5,
        "max_temp_c": 50,
        "typical_thickness_um": "25 - 40",
        "map_suitable": True,
        "source": "packaging_science_reference",
        "source_studies": "Fresh produce & crusty bakery micro-perforated BOPP standard",
        "benefits": [
            "Controlled gas exchange prevents anaerobic off-odors in fresh fruits, vegetables, and salads",
            "Retains hydration while avoiding condensation fog with anti-fog treatment",
            "Mono-material PP supports polyolefin recycling",
        ],
        "limitations": [
            "Not suitable for oxygen-sensitive non-respiring products",
        ],
    },
    {
        "material_id": "SUP_PET_STD",
        "base_material": "polyethylene terephthalate",
        "display_name": "PET / PE Standard Laminate (Clear)",
        "material_type": "laminate",
        "secondary_material": "PE inner heat-seal layer",
        "category": "Conventional Recyclable Polyester",
        "otr": 45.0,
        "wvtr": 18.0,
        "sustainable": False,
        "recyclable": True,
        "compostable": False,
        "sustainability_score": 54,
        "cost_tier": "$$ (Moderate)",
        "relative_cost_index": 1.25,
        "end_of_life": "Partially recyclable (mono-PET tray preferred)",
        "sealability": "Excellent (PE heat-seal inner layer)",
        "mechanical_strength": "Very high tensile strength and puncture resistance",
        "grease_resistance": "Very High",
        "moisture_sensitivity": "Low",
        "min_temp_c": -40,
        "max_temp_c": 110,
        "typical_thickness_um": "35 - 65",
        "map_suitable": True,
        "source": "packaging_science_reference",
        "source_studies": "Standard clear PET/PE flexible barrier pouch reference",
        "benefits": [
            "Good oxygen, aroma, and moisture barrier with crystal-clear product visibility",
            "High puncture and drop resistance for long-distance distribution",
            "Reliable hermetic heat-sealing across ambient, chilled, and frozen conditions",
        ],
        "limitations": [
            "Insufficient oxygen barrier for >6 months ultra-sensitive oily snacks compared with Met-BOPP or EVOH",
        ],
    },
    {
        "material_id": "SUP_PLA_PBAT",
        "base_material": "PLA-PBAT compostable blend",
        "display_name": "PLA / PBAT Flexible Compostable Film",
        "material_type": "blend",
        "secondary_material": "PBAT toughener",
        "category": "Bio-based / Compostable Flexible Film",
        "otr": 180.0,
        "wvtr": 95.0,
        "sustainable": True,
        "recyclable": False,
        "compostable": True,
        "sustainability_score": 85,
        "cost_tier": "$$ (Moderate-High)",
        "relative_cost_index": 1.6,
        "end_of_life": "Certified compostable flexible pouch/bag",
        "sealability": "Good (stronger tear & seal toughness than pure PLA)",
        "mechanical_strength": "High flexibility and tear resistance",
        "grease_resistance": "Good",
        "moisture_sensitivity": "Low-Moderate",
        "min_temp_c": -10,
        "max_temp_c": 45,
        "typical_thickness_um": "30 - 60",
        "map_suitable": True,
        "source": "packaging_science_reference",
        "source_studies": "Compostable PLA/PBAT flexible packaging blend standard",
        "benefits": [
            "Overcomes pure PLA brittleness with ~20x lower WVTR than unmodified PLA",
            "Certified compostable flexible pouch for dry grains, bakery, and short-term produce",
            "Good heat-seal toughness for automated vertical form-fill-seal lines",
        ],
        "limitations": [
            "Not sufficient barrier for 6-12 month fatty snacks or hygroscopic powders",
        ],
    },
    {
        "material_id": "SUP_VAC_PA_PE",
        "base_material": "nylon PA/PE vacuum pouch",
        "display_name": "Vacuum PA / PE Nylon High-Barrier Pouch",
        "material_type": "laminate",
        "secondary_material": "polyamide (nylon) + PE seal",
        "category": "High-Barrier Vacuum & Puncture-Resistant Film",
        "otr": 9.5,
        "wvtr": 4.2,
        "sustainable": False,
        "recyclable": False,
        "compostable": False,
        "sustainability_score": 38,
        "cost_tier": "$$ (Moderate)",
        "relative_cost_index": 1.45,
        "end_of_life": "Multilayer industrial recovery",
        "sealability": "Excellent (wide vacuum chamber seal window)",
        "mechanical_strength": "Very high puncture, bone-guard & flex strength",
        "grease_resistance": "Very High",
        "moisture_sensitivity": "Very Low",
        "min_temp_c": -40,
        "max_temp_c": 95,
        "typical_thickness_um": "70 - 110",
        "map_suitable": True,
        "uv_light_barrier": "None",
        "format_type": "Vacuum Barrier Pouch",
        "seal_temp_c": "140 - 175 C",
        "equipment_type": "Chamber Vacuum Sealer / Thermoformer",
        "fda_eu_compliance": "FDA 21 CFR 177.1500 & 177.1520 / EU 10/2011 / FSSAI",
        "source": "packaging_science_reference",
        "source_studies": "Standard PA/PE cheese, cured meat & bone-in chilled/frozen vacuum pouch",
        "benefits": [
            "Superior puncture and flex resistance for sharp cheese blocks, cured meats, and frozen cuts",
            "Tight oxygen exclusion (<10 OTR) suppresses aerobic mold and freezer burn",
            "Crystal-clear retail presentation with wide hermetic chamber seals",
        ],
        "limitations": [
            "Opaque UV blockers not included unless pigmented; nylon+PE multilayer is not curbside recyclable",
        ],
    },
    {
        "material_id": "SUP_MAP_RIGID_TRAY",
        "base_material": "rigid APET/PP MAP tray with lidding",
        "display_name": "Rigid APET / PP MAP Tray + Anti-Fog Lidding",
        "material_type": "rigid_map",
        "secondary_material": "PE/EVOH anti-fog peelable lid",
        "category": "Rigid Modified Atmosphere Tray System",
        "otr": 24.0,
        "wvtr": 3.0,
        "sustainable": False,
        "recyclable": True,
        "compostable": False,
        "sustainability_score": 66,
        "cost_tier": "$$ (Moderate-High)",
        "relative_cost_index": 1.60,
        "end_of_life": "Mono-PET (#1) or Mono-PP (#5) tray widely recyclable once lidding is peeled",
        "sealability": "Excellent (hermetic peel/weld tray lidding)",
        "mechanical_strength": "Very high rigid crush & stack protection",
        "grease_resistance": "Very High",
        "moisture_sensitivity": "Very Low",
        "min_temp_c": -25,
        "max_temp_c": 85,
        "typical_thickness_um": "350 - 550 (tray) + 45 (lid)",
        "map_suitable": True,
        "uv_light_barrier": "Partial",
        "format_type": "Rigid MAP Tray + Lidding Film",
        "seal_temp_c": "145 - 180 C tray flange",
        "equipment_type": "Automated Tray Sealer with High-O2 / CO2 MAP Gas Flush",
        "fda_eu_compliance": "FDA 21 CFR 177.1630 / EU 10/2011 / FSSAI Food-Contact",
        "source": "packaging_science_reference",
        "source_studies": "Fresh meat & chilled seafood rigid MAP tray + anti-fog lidding standard",
        "benefits": [
            "Matched to Fresh Meat MAP permeability (OTR ~24, WVTR ~3.0) with high-O2 color stability",
            "Rigid thermoformed walls prevent product crushing and drip-loss pooling",
            "Anti-fog barrier lidding keeps chilled case display crystal clear",
        ],
        "limitations": [
            "Higher pallet volume than flexible pouches prior to filling",
        ],
    },
    {
        "material_id": "SUP_KRAFT_VALVE",
        "base_material": "kraft paper aluminum PE valve pouch",
        "display_name": "Kraft Paper / Al / PE Stand-Up Pouch (Zip + Valve)",
        "material_type": "laminate",
        "secondary_material": "kraft outer + foil barrier + PE zip",
        "category": "High-Barrier Aroma & Specialty Stand-Up Pouch",
        "otr": 0.45,
        "wvtr": 0.85,
        "sustainable": False,
        "recyclable": False,
        "compostable": False,
        "sustainability_score": 44,
        "cost_tier": "$$ (Moderate-High)",
        "relative_cost_index": 1.68,
        "end_of_life": "Paper-hybrid recovery pouch (bio-PE liner variants available)",
        "sealability": "Excellent (PE inner heat-seal + resealable zipper)",
        "mechanical_strength": "High stand-up stiffness and puncture resistance",
        "grease_resistance": "Very High",
        "moisture_sensitivity": "Low",
        "min_temp_c": -10,
        "max_temp_c": 60,
        "typical_thickness_um": "95 - 135",
        "map_suitable": True,
        "uv_light_barrier": "Full",
        "format_type": "Stand-Up Pouch with Zip & Valve",
        "seal_temp_c": "140 - 170 C",
        "equipment_type": "Pre-made Stand-Up Pouch Fill & Ultrasonic/Band Sealer",
        "fda_eu_compliance": "FDA 21 CFR 176.170 & 177.1520 / FSSAI Spice & Coffee Safe",
        "source": "packaging_science_reference",
        "source_studies": "Specialty roasted coffee, whole/ground spices & tea aroma-barrier stand-up pouch",
        "benefits": [
            "Locks volatile essential oils and aromatics inside (OTR <0.5, WVTR <1.0) with 100% UV blocking",
            "Optional one-way degassing valve vents roasted coffee CO2 without admitting oxygen",
            "Press-to-close zipper extends multi-use freshness after opening",
        ],
        "limitations": [
            "Aluminum/PE core prevents curbside paper recycling without separation",
        ],
    },
    {
        "material_id": "SUP_GLASS_AMBER",
        "base_material": "amber glass jar metal lug cap",
        "display_name": "Amber Glass Jar + Metal Vacuum Lug Cap",
        "material_type": "rigid_glass",
        "secondary_material": "plastisol-lined steel lug cap",
        "category": "Zero-Permeation Chemically Inert Rigid Container",
        "otr": 0.02,
        "wvtr": 0.05,
        "sustainable": True,
        "recyclable": True,
        "compostable": False,
        "sustainability_score": 82,
        "cost_tier": "$$$ (Premium)",
        "relative_cost_index": 2.25,
        "end_of_life": "100% infinitely recyclable glass & steel cap",
        "sealability": "Excellent (hermetic steam/vacuum lug cap seal)",
        "mechanical_strength": "Rigid compression strength (requires divider padding in transit)",
        "grease_resistance": "Very High",
        "moisture_sensitivity": "Zero",
        "min_temp_c": -5,
        "max_temp_c": 135,
        "typical_thickness_um": "2500 - 4000 (glass wall)",
        "map_suitable": False,
        "uv_light_barrier": "Full",
        "format_type": "Rigid Glass Jar + Lug Cap",
        "seal_temp_c": "75 - 95 C steam capper",
        "equipment_type": "Piston Liquid/Paste Filler + Steam Vacuum Lug Capper",
        "fda_eu_compliance": "FDA GRAS / EU 1935/2004 / Zero Plasticizer Migration (FSSAI)",
        "source": "packaging_science_reference",
        "source_studies": "Reference amber glass container for oils, pickles, saffron, acidic sauces & baby puree",
        "benefits": [
            "Zero plastic migration, impermeable to gases/moisture, and unaffected by vinegar, brine, or hot oils",
            "Amber tint blocks >95% UV light to protect saffron carotenoids, cold-pressed oils, and spices",
            "Supports hot-fill pasteurization and infinite glass recycling",
        ],
        "limitations": [
            "Heavy shipping weight and breakable without corrugated partitions",
        ],
    },
    {
        "material_id": "SUP_RETORT_POUCH",
        "base_material": "retort pouch PET Al CPP",
        "display_name": "Sterilized Retort Pouch (PET / Al / CPP, 121 C)",
        "material_type": "laminate",
        "secondary_material": "cast PP retort inner layer",
        "category": "Thermal-Sterilizable Ultra-Barrier Pouch",
        "otr": 0.1,
        "wvtr": 0.18,
        "sustainable": False,
        "recyclable": False,
        "compostable": False,
        "sustainability_score": 28,
        "cost_tier": "$$$ (Premium)",
        "relative_cost_index": 2.0,
        "end_of_life": "Non-recyclable multilayer laminate (lower transport carbon vs cans)",
        "sealability": "Excellent (high-strength wide retort CPP heat seal)",
        "mechanical_strength": "Very high burst, thermal shock & puncture resistance",
        "grease_resistance": "Very High",
        "moisture_sensitivity": "Zero",
        "min_temp_c": -20,
        "max_temp_c": 135,
        "typical_thickness_um": "95 - 125",
        "map_suitable": True,
        "uv_light_barrier": "Full",
        "format_type": "Thermal Retort Pouch",
        "seal_temp_c": "175 - 205 C heavy jaw seal",
        "equipment_type": "Retort Pouch Filler + Autoclave Sterilizer (121 C)",
        "fda_eu_compliance": "FDA 21 CFR 177.1390 (121 C Retort) / EU 10/2011 / FSSAI",
        "source": "packaging_science_reference",
        "source_studies": "Ready-to-eat curries, wet sauces, cooked lentils & infant puree retort pouch",
        "benefits": [
            "Withstands 121 C autoclave sterilization for 12-18 month ambient shelf stability without preservatives",
            "85% lighter and faster to heat-sterilize than metal cans or glass jars",
            "Complete oxygen, moisture, oil, and UV light barrier",
        ],
        "limitations": [
            "Opaque and requires retort-rated autoclave sealing control",
        ],
    },
    {
        "material_id": "SUP_WOVEN_SACK",
        "base_material": "woven HDPE kraft lined sack",
        "display_name": "Woven HDPE / Kraft-Lined Bulk Grain Sack",
        "material_type": "laminate",
        "secondary_material": "polyolefin inner liner",
        "category": "Heavy-Duty Bulk Dry Commodity Sack",
        "otr": 950.0,
        "wvtr": 11.0,
        "sustainable": False,
        "recyclable": True,
        "compostable": False,
        "sustainability_score": 65,
        "cost_tier": "$ (Bulk Economy)",
        "relative_cost_index": 0.65,
        "end_of_life": "Recyclable (#2 HDPE / #5 PP woven sack stream)",
        "sealability": "Good (double-stitched top + inner PE liner heat seal)",
        "mechanical_strength": "Very high heavy-load drop, tear & stacking strength",
        "grease_resistance": "Good",
        "moisture_sensitivity": "Very Low",
        "min_temp_c": -30,
        "max_temp_c": 65,
        "typical_thickness_um": "110 - 165",
        "map_suitable": False,
        "uv_light_barrier": "Full",
        "format_type": "Bulk Woven / Kraft-Lined Sack",
        "seal_temp_c": "Stitched crest + 135 C PE liner",
        "equipment_type": "Auger/Gravity Bagger + Stitching & Liner Sealer",
        "fda_eu_compliance": "FDA 21 CFR 177.1520 / FSSAI Virgin Food-Grade Polyolefin",
        "source": "packaging_science_reference",
        "source_studies": "Bulk grains, basmati rice, rolled oats, pulses & flour packaging standard",
        "benefits": [
            "Lowest unit cost per kg with unmatched drop/puncture resistance for sharp grains and pulses",
            "Inner PE liner blocks monsoon humidity (WVTR ~11) to prevent caking and insect ingress",
            "Recyclable polyolefin construction handles 1 kg to 25 kg distribution",
        ],
        "limitations": [
            "Moderate-to-high OTR makes it unsuitable for high-fat fried snacks or long-term nuts",
        ],
    },
    {
        "material_id": "SUP_BAGASSE_BOX",
        "base_material": "molded sugarcane bagasse PLA kraft tray",
        "display_name": "Molded Sugarcane Bagasse Clamshell / PLA-Kraft Tray",
        "material_type": "fiber_molded",
        "secondary_material": "PFAS-free bio-barrier liner",
        "category": "Compostable Molded Fiber & Takeaway Container",
        "otr": 1200.0,
        "wvtr": 780.0,
        "sustainable": True,
        "recyclable": False,
        "compostable": True,
        "sustainability_score": 95,
        "cost_tier": "$$ (Moderate)",
        "relative_cost_index": 1.30,
        "end_of_life": "100% home & industrial compostable sugarcane agricultural residue",
        "sealability": "Fair (interlocking clamshell tabs or compostable bio-lidding)",
        "mechanical_strength": "High rigid crush protection for delicate baked/fresh items",
        "grease_resistance": "High",
        "moisture_sensitivity": "Moderate",
        "min_temp_c": -10,
        "max_temp_c": 120,
        "typical_thickness_um": "600 - 1100",
        "map_suitable": False,
        "uv_light_barrier": "Full",
        "format_type": "Molded Fiber Box / Clamshell",
        "seal_temp_c": "Snap-lock closure or 140 C bio-lid",
        "equipment_type": "Manual Pack / Automated Denester & Bio-Lidding Unit",
        "fda_eu_compliance": "EN 13432 / ASTM D6400 / PFAS-Free Food-Contact",
        "source": "packaging_science_reference",
        "source_studies": "Upcycled sugarcane bagasse rigid food container for bakery & short-shelf meals",
        "benefits": [
            "Ventilated moisture permeability avoids soggy crusts on warm bakery & cooked foods",
            "Rigid crush-proof walls made from upcycled sugarcane bagasse (zero plastic waste)",
            "Microwave-safe and oil-resistant without PFAS fluorochemicals",
        ],
        "limitations": [
            "Not hermetic; designed for 1-14 day distribution rather than months-long shelf storage",
        ],
    },
    {
        "material_id": "SUP_WAX_KRAFT",
        "base_material": "wax bio-coated kraft bakery wrap",
        "display_name": "Bio-Barrier Coated Kraft Bakery Wrap / Liner",
        "material_type": "fiber_wrap",
        "secondary_material": "beeswax/carnauba bio-emulsion",
        "category": "Breathable Renewable Fiber Bakery Wrap",
        "otr": 850.0,
        "wvtr": 680.0,
        "sustainable": True,
        "recyclable": False,
        "compostable": True,
        "sustainability_score": 89,
        "cost_tier": "$ (Economy-Moderate)",
        "relative_cost_index": 1.12,
        "end_of_life": "Compostable PFAS-free plant-waxed unbleached kraft fiber",
        "sealability": "Good (heat-tack bio-wax fold & label seal)",
        "mechanical_strength": "Good tear resistance and dead-fold wrap conformation",
        "grease_resistance": "Very High",
        "moisture_sensitivity": "Moderate",
        "min_temp_c": 0,
        "max_temp_c": 70,
        "typical_thickness_um": "55 - 85",
        "map_suitable": False,
        "uv_light_barrier": "Full",
        "format_type": "Fold / Flow-Wrap Bakery Paper",
        "seal_temp_c": "95 - 125 C low-heat tack or fold",
        "equipment_type": "Paper Flow-Wrapper / Semi-Auto Fold & Tape Sealer",
        "fda_eu_compliance": "FDA 21 CFR 176.170 / BfR XXXVI / PFAS-Free",
        "source": "packaging_science_reference",
        "source_studies": "Breathable butter/pastry & artisan bread coated kraft packaging reference",
        "benefits": [
            "Calibrated WVTR (~680) lets warm bakery steam escape so croissants and breads stay flaky",
            "Stops butter/shortening oil bleed-through cleanly without synthetic plastics",
            "Unbleached renewable kraft blocks light and composts rapidly",
        ],
        "limitations": [
            "Unsuitable for long-shelf-life dry snacks, powders, or wet meat MAP",
        ],
    },
    {
        "material_id": "SUP_FIBC_JUMBO",
        "base_material": "FIBC woven PP jumbo bulk bag LDPE liner",
        "display_name": "FIBC Woven PP Jumbo Bulk Bag + Moisture Liner (250-1500 kg)",
        "material_type": "bulk_fibc",
        "secondary_material": "UV-stabilized PP fabric + moisture-barrier LDPE inner liner",
        "category": "Industrial Tonnage Bulk FIBC / Super Sack",
        "otr": 650.0,
        "wvtr": 4.5,
        "sustainable": False,
        "recyclable": True,
        "compostable": False,
        "sustainability_score": 68,
        "cost_tier": "$ (Tonnage Economy)",
        "relative_cost_index": 0.42,
        "end_of_life": "Reusable multi-trip FIBC (5:1 / 6:1 SF) & #5 PP industrial recycling",
        "sealability": "Good (swan-neck tie / heat-sealed inner LDPE liner)",
        "mechanical_strength": "Ultra-high industrial tensile, forklift loop & multi-tonne stack strength",
        "grease_resistance": "Good",
        "moisture_sensitivity": "Very Low",
        "min_temp_c": -30,
        "max_temp_c": 65,
        "typical_thickness_um": "180 - 280 (woven + liner)",
        "map_suitable": False,
        "uv_light_barrier": "Full",
        "format_type": "FIBC Jumbo Bulk Bag (250-1,500 kg)",
        "seal_temp_c": "Gooseneck liner heat-seal (140 C) + spout tie",
        "equipment_type": "Overhead FIBC Spout Weigh-Filler + Pallet Forklift Line",
        "fda_eu_compliance": "FDA 21 CFR 177.1520 / ISO 21898 Food-Grade FIBC / FSSAI",
        "source": "packaging_science_reference",
        "source_studies": "Industrial bulk grain, sugar, flour, dry milk powder & pulse tonnage transport",
        "benefits": [
            "Lowest packaging cost per kg for 250 kg to 1,500 kg industrial tonnage shipments",
            "Inner LDPE moisture liner (WVTR ~4.5) prevents monsoon caking across ocean/rail freight",
            "Eliminates hundreds of individual small bags and lowers warehouse pallet handling",
        ],
        "limitations": [
            "Not designed for retail <25 kg packs or oxygen-sensitive high-fat fried snacks",
        ],
    },
    {
        "material_id": "SUP_HDPE_DRUM_LINER",
        "base_material": "200L HDPE drum IBC EVOH aseptic liner",
        "display_name": "Food-Grade HDPE Drum / IBC EVOH Aseptic Liner (25-1000 kg)",
        "material_type": "bulk_drum",
        "secondary_material": "HDPE rigid shell + PE/EVOH aseptic barrier bag",
        "category": "Industrial Liquid & Paste Bulk Containment",
        "otr": 0.25,
        "wvtr": 0.35,
        "sustainable": False,
        "recyclable": True,
        "compostable": False,
        "sustainability_score": 71,
        "cost_tier": "$$ (Bulk Value)",
        "relative_cost_index": 0.78,
        "end_of_life": "Reusable HDPE drum / IBC cage + #2/#4 recyclable barrier liner",
        "sealability": "Excellent (aseptic gland fitment & double impulse heat seal)",
        "mechanical_strength": "Ultra-high rigid liquid slosh, compression & export fork-handling strength",
        "grease_resistance": "Very High",
        "moisture_sensitivity": "Zero",
        "min_temp_c": -20,
        "max_temp_c": 95,
        "typical_thickness_um": "160 - 260 (liner) in rigid drum/tote",
        "map_suitable": True,
        "uv_light_barrier": "Full",
        "format_type": "200L HDPE Drum / 1000L IBC Barrier Liner",
        "seal_temp_c": "Aseptic cap / N2 headspace purge + 150 C impulse",
        "equipment_type": "Automated Drum / IBC Bag-in-Box Piston Filler + N2 Purger",
        "fda_eu_compliance": "FDA 21 CFR 177.1520 / UN Liquid Food Grade / FSSAI Acid & Oil Safe",
        "source": "packaging_science_reference",
        "source_studies": "Bulk edible oils, pickles, sauces, fruit pulps, liquid honey & concentrates",
        "benefits": [
            "Ultra-low OTR/WVTR and total UV shield protect bulk oils, sauces, and concentrates for 12+ months",
            "Replaces dozens of fragile glass jars cleanly for wholesale and industrial factories",
            "Reusable outer HDPE drum/tote slashes packaging waste per metric tonne by >70%",
        ],
        "limitations": [
            "Intended for >= 15 kg wholesale/industrial liquid or paste quantities rather than consumer retail",
        ],
    },
    {
        "material_id": "SUP_CRATE_EMAP_LINER",
        "base_material": "micro-perforated export pallet crate EMAP liner",
        "display_name": "Bulk Export Crate / Pallet Micro-Perforated EMAP Liner (10-100 kg)",
        "material_type": "perforated",
        "secondary_material": "LLDPE + laser micro-perforated breather zones",
        "category": "Wholesale Fresh Produce Cold-Chain Liner",
        "otr": 38000.0,
        "wvtr": 12.0,
        "sustainable": False,
        "recyclable": True,
        "compostable": False,
        "sustainability_score": 67,
        "cost_tier": "$ (Wholesale Economy)",
        "relative_cost_index": 0.72,
        "end_of_life": "Recyclable (#4 LLDPE) packhouse film stream",
        "sealability": "Good (gusset twist-tie, clip, or wide carton-liner heat seal)",
        "mechanical_strength": "High cold-chain puncture, tear & crate abrasion resistance",
        "grease_resistance": "Good",
        "moisture_sensitivity": "Very Low",
        "min_temp_c": -5,
        "max_temp_c": 45,
        "typical_thickness_um": "40 - 70",
        "map_suitable": True,
        "uv_light_barrier": "Partial",
        "format_type": "Wholesale Carton / Crate EMAP Liner",
        "seal_temp_c": "Clip/fold gusset or 130 C crate liner seal",
        "equipment_type": "Packhouse Crate / Carton Lining & Forced-Air Precool Line",
        "fda_eu_compliance": "FDA 21 CFR 177.1520 / EU 10/2011 / GlobalGAP Packhouse Safe",
        "source": "packaging_science_reference",
        "source_studies": "10 kg - 50 kg mango, banana, guava, tomato & leafy export carton EMAP liners",
        "benefits": [
            "Engineered for 10 kg - 100 kg wholesale cartons and pallet hoods without anaerobic build-up",
            "Maintains 90-95% internal crate humidity to halt weight loss during sea/truck transit",
            "High tear toughness withstands rough crate edges and multi-stack cold storage",
        ],
        "limitations": [
            "High oxygen permeability makes it unsuitable for non-respiring oxygen-sensitive foods",
        ],
    },
]


def _safe_float(val: str | None) -> float | None:
    if val is None:
        return None
    s = str(val).strip()
    if not s:
        return None
    try:
        num = float(s)
        if math.isnan(num) or math.isinf(num):
            return None
        return num
    except ValueError:
        return None


def extract_clean_git_observations() -> list[dict[str, Any]]:
    """Load processed.csv + semi-processed.csv and resolve unit anomalies."""
    processed_path = GIT_REPO_DIR / "processed.csv"
    semi_path = GIT_REPO_DIR / "semi-processed.csv"

    with processed_path.open(encoding="utf-8", errors="replace") as f:
        proc_rows = list(csv.DictReader(f))
    with semi_path.open(encoding="utf-8", errors="replace") as f:
        semi_rows = list(csv.DictReader(f))

    cleaned: list[dict[str, Any]] = []
    for idx, r in enumerate(proc_rows):
        semi = semi_rows[idx] if idx < len(semi_rows) else {}
        doc = (r.get("Doc") or "").strip()
        if doc in EXCLUDED_ANOMALOUS_DOCS:
            continue
        base = (r.get("Base Material") or "").strip()
        if not base:
            continue
        mtype = (r.get("Type") or "individual").strip().lower()
        if mtype == "indiviudal":
            mtype = "individual"
        sec = (r.get("Secondary Material") or "None").strip()
        if sec.lower() in {"", "none", "nan"}:
            sec = "None"

        otr = _safe_float(r.get("OTR_Updated_Num"))
        wvtr = _safe_float(r.get("WVTR_Updated_Num"))
        thick_m = _safe_float(r.get("thickness_Updated_Num"))

        semi_otr_unit = (semi.get("OTR_Unit") or "").strip()
        semi_wvtr_unit = (semi.get("WVTR_Unit") or "").strip()
        if otr is not None and semi_otr_unit == "cm3cm/m2s":
            thick_cm = (thick_m * 100.0) if (thick_m and thick_m > 0) else 0.01
            otr = (otr * 86400.0) / thick_cm
        if wvtr is not None and semi_wvtr_unit == "g/m2s":
            wvtr = wvtr * 86400.0

        if otr is not None and not (MIN_VALID_OTR <= otr <= MAX_VALID_OTR):
            otr = None
        if wvtr is not None and not (MIN_VALID_WVTR <= wvtr <= MAX_VALID_WVTR):
            wvtr = None

        if otr is None and wvtr is None:
            continue

        temp = _safe_float(r.get("OTR_temperature_Num")) or _safe_float(r.get("temperature_Updated_Num"))
        rh = _safe_float(r.get("OTR_RH_Num")) or _safe_float(r.get("RH_Updated_Num"))

        cleaned.append({
            "row_index": idx,
            "doc": doc,
            "base_material": base,
            "material_type": mtype,
            "secondary_material": sec,
            "otr_cm3_m2_day": round(otr, 4) if otr is not None else None,
            "wvtr_g_m2_day": round(wvtr, 4) if wvtr is not None else None,
            "thickness_um": round(thick_m * 1e6, 2) if (thick_m and thick_m < 0.05) else None,
            "test_temp_c": temp,
            "test_rh_pct": rh,
            "plasticizer": (r.get("Plasticizer") or "").strip(),
        })
    return cleaned


def _infer_material_meta(base: str, mtype: str, display_name: str, prof: dict[str, Any]) -> dict[str, str]:
    """Derive default UV barrier, packaging format, sealing params, and compliance metadata."""
    bl = f"{base} {display_name}".lower()
    if any(k in bl for k in ("foil", "metallized", "met-bopp", "kraft", "retort", "amber", "bagasse", "greaseproof", "wax")):
        uv = "Full"
    elif any(k in bl for k in ("woven", "hdpe", "phbv")):
        uv = "Partial"
    else:
        uv = "None"

    if mtype == "perforated" or "micro-perforated" in bl or "polyurethane" in bl:
        fmt = "Breathable Micro-Perforated Film / EMAP"
        seal_t = "125 - 155 C flow-wrap / tray lid"
        equip = "HFFS Flow-Wrapper with Laser Perforator"
    elif "greaseproof" in bl or "wax" in bl:
        fmt = "Grease-Barrier Fiber Sheet / Bag"
        seal_t = "Fold-glued or 110 - 135 C bio-seal"
        equip = "Paper Bag Former / Twist-Fold Sealer"
    elif "metallized" in bl:
        fmt = "Metallized Pillow / Fin-Seal Pouch"
        seal_t = "125 - 155 C impulse/rotary jaw"
        equip = "High-Speed VFFS + Nitrogen Flush"
    elif "foil" in bl:
        fmt = "High-Barrier Foil Stand-Up / Flat Pouch"
        seal_t = "155 - 190 C heavy fin seal"
        equip = "VFFS / Pouch Filler with N2 Purge"
    elif "evoh" in bl or "pet" in bl:
        fmt = "Clear Barrier Stand-Up Pouch / Flow-Wrap"
        seal_t = "130 - 165 C fin heat seal"
        equip = "VFFS / Pre-Made Pouch Sealer"
    elif "pla" in bl or "phbv" in bl:
        fmt = "Compostable Bio-Film Pouch / Overwrap"
        seal_t = "105 - 130 C (narrow low-temp jaw)"
        equip = "Temperature-Controlled Flow Wrapper"
    elif "polyethylene" in bl or "ldpe" in bl or "hdpe" in bl or "polypropylene" in bl:
        fmt = "Mono-Polyolefin Poly Bag / Gusset Pouch"
        seal_t = "115 - 145 C impulse band seal"
        equip = "Standard Impulse / Band Sealer"
    else:
        fmt = "Bio-Polymer Coating / Inner Film"
        seal_t = "Cold-fold / Paper Substrate Carrier"
        equip = "Inline Coating or Lamination Line"

    comp_txt = (
        "EN 13432 / ASTM D6400 Compostable & FDA Food-Contact"
        if prof.get("compostable")
        else ("FDA 21 CFR 177 / EU 10/2011 / FSSAI Food-Contact (Recyclable)" if prof.get("recyclable") else "FDA 21 CFR 177.1390 / EU 10/2011 Multilayer Food-Contact")
    )
    return {
        "uv_light_barrier": uv,
        "format_type": fmt,
        "seal_temp_c": seal_t,
        "equipment_type": equip,
        "fda_eu_compliance": comp_txt,
    }


def build_material_catalog(observations: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate cleaned git observations into unified material profiles."""
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for obs in observations:
        grouped[(obs["base_material"], obs["material_type"], obs["secondary_material"])].append(obs)

    catalog: list[dict[str, Any]] = []
    for (base, mtype, sec), items in sorted(grouped.items()):
        prof = MATERIAL_PROFILES.get(base)
        if prof is None:
            continue

        otr_vals = [x["otr_cm3_m2_day"] for x in items if x["otr_cm3_m2_day"] is not None]
        wvtr_vals = [x["wvtr_g_m2_day"] for x in items if x["wvtr_g_m2_day"] is not None]
        temps = [x["test_temp_c"] for x in items if x["test_temp_c"] is not None]
        rhs = [x["test_rh_pct"] for x in items if x["test_rh_pct"] is not None]
        docs = sorted({x["doc"] for x in items if x["doc"]})

        git_otr = round(statistics.median(otr_vals), 3) if otr_vals else None
        git_wvtr = round(statistics.median(wvtr_vals), 3) if wvtr_vals else None

        eff_otr = git_otr if git_otr is not None else prof.get("default_otr")
        eff_wvtr = git_wvtr if git_wvtr is not None else prof.get("default_wvtr")

        if eff_otr is None or eff_wvtr is None:
            continue

        sec_label = "" if sec == "None" else f" + {sec}"
        type_label = "" if mtype == "individual" else f" [{mtype}]"
        display_name = f"{prof['display_name']}{sec_label}{type_label}"
        mat_id = f"GIT_{base.upper().replace(' ', '_')}_{mtype.upper()}_{sec.upper().replace(' ', '_').replace(',', '')}"
        meta = _infer_material_meta(base, mtype, display_name, prof)

        catalog.append({
            "material_id": mat_id,
            "base_material": base,
            "display_name": display_name,
            "material_type": mtype,
            "secondary_material": sec,
            "category": prof["category"],
            "otr": eff_otr,
            "wvtr": eff_wvtr,
            "git_otr": git_otr,
            "git_wvtr": git_wvtr,
            "otr_imputed": git_otr is None,
            "wvtr_imputed": git_wvtr is None,
            "git_observations": len(items),
            "test_temp_c": round(statistics.median(temps), 1) if temps else 23.0,
            "test_rh_pct": round(statistics.median(rhs), 1) if rhs else 50.0,
            "sustainable": prof["sustainable"],
            "recyclable": prof["recyclable"],
            "compostable": prof["compostable"],
            "sustainability_score": prof["sustainability_score"],
            "cost_tier": prof["cost_tier"],
            "relative_cost_index": prof["relative_cost_index"],
            "end_of_life": prof["end_of_life"],
            "sealability": prof["sealability"],
            "mechanical_strength": prof["mechanical_strength"],
            "grease_resistance": prof["grease_resistance"],
            "moisture_sensitivity": prof["moisture_sensitivity"],
            "min_temp_c": prof["min_temp_c"],
            "max_temp_c": prof["max_temp_c"],
            "typical_thickness_um": prof["typical_thickness_um"],
            "map_suitable": prof["map_suitable"],
            "uv_light_barrier": meta["uv_light_barrier"],
            "format_type": meta["format_type"],
            "seal_temp_c": meta["seal_temp_c"],
            "equipment_type": meta["equipment_type"],
            "fda_eu_compliance": meta["fda_eu_compliance"],
            "source": "Food-Pack-Mapper (git)",
            "source_studies": " | ".join(docs[:3]),
            "benefits": " | ".join(prof["benefits"]),
            "limitations": " | ".join(prof["limitations"]),
        })

    for sup in SUPPLEMENTAL_STRUCTURES:
        meta = _infer_material_meta(sup["base_material"], sup["material_type"], sup["display_name"], sup)
        catalog.append({
            **meta,
            **sup,
            "git_otr": None,
            "git_wvtr": None,
            "otr_imputed": False,
            "wvtr_imputed": False,
            "git_observations": 0,
            "test_temp_c": 23.0,
            "test_rh_pct": 50.0,
            "benefits": " | ".join(sup["benefits"]),
            "limitations": " | ".join(sup["limitations"]),
        })

    return catalog


def _classify_swiss_food(name: str, cat_e: str, moisture: float, fat: float) -> dict[str, Any]:
    """Map Swiss FCD category/name + water/fat to packaging-relevant attributes."""
    nl = name.lower()
    cl = cat_e.lower()

    # Determine packaging category, pH (FDA approximate), respiration (UC Davis), storage
    if "fruit/fresh" in cl:
        ph = 3.5 if any(k in nl for k in ("lemon", "lime", "berry", "strawberr", "orange", "grapefruit", "grape", "apple", "currant", "plum", "peach")) else (4.8 if "banana" in nl else 5.5)
        resp = "high" if any(k in nl for k in ("strawberr", "raspberr", "blueberr", "blackberr", "avocado", "cherry")) else ("medium" if any(k in nl for k in ("banana", "peach", "pear", "mango", "kiwi", "melon")) else "low")
        return {"category": "fresh_produce", "ph": ph, "respiration_rate": resp, "shelf": 10 if resp == "high" else 14, "temp": 4.0, "storage_type": "chilled", "rh": 90.0}

    if "vegetables/fresh" in cl or "mushrooms" in cl:
        ph = 4.4 if "tomato" in nl else 6.0
        resp = "very_high" if any(k in nl for k in ("lettuce", "spinach", "broccoli", "asparagus", "mushroom", "salad", "sweet corn", "peas")) else ("high" if any(k in nl for k in ("bean", "avocado", "cauliflower")) else ("medium" if any(k in nl for k in ("carrot", "cucumber", "pepper", "zucchini", "cabbage")) else "low"))
        return {"category": "fresh_produce", "ph": ph, "respiration_rate": resp, "shelf": 10 if resp in {"very_high", "high"} else 18, "temp": 4.0, "storage_type": "chilled", "rh": 92.0}

    if "spices" in cl or "coffee" in nl or "tea" in cl:
        return {"category": "spices_coffee_tea", "ph": 5.5, "respiration_rate": "none", "shelf": 365, "temp": 25.0, "storage_type": "ambient", "rh": 60.0}

    if "dried" in cl or "dried" in nl or "powder" in nl:
        return {"category": "dry_hygroscopic_powder", "ph": 5.5, "respiration_rate": "none", "shelf": 365, "temp": 25.0, "storage_type": "ambient", "rh": 60.0}

    if "nuts, seeds" in cl or "savoury snacks" in cl or "cookies/biscuits" in cl:
        if moisture <= 12.0:
            return {"category": "nuts_oily_snacks", "ph": 6.2, "respiration_rate": "none", "shelf": 180 if fat >= 15 else 120, "temp": 25.0, "storage_type": "ambient", "rh": 60.0}
        return {"category": "bakery", "ph": 6.0, "respiration_rate": "none", "shelf": 14, "temp": 22.0, "storage_type": "ambient", "rh": 60.0}

    if "bread" in cl or "cakes and tarts" in cl or "dough" in cl:
        return {"category": "bakery", "ph": 5.7, "respiration_rate": "none", "shelf": 7, "temp": 22.0, "storage_type": "ambient", "rh": 55.0}

    if "cheese" in cl or "cream and butter" in cl or "milk and dairy" in cl:
        ph = 4.3 if "yogurt" in nl or "yoghurt" in nl or "kefir" in nl else (5.3 if "cheese" in cl else 6.5)
        return {"category": "cheese_dairy", "ph": ph, "respiration_rate": "none", "shelf": 45 if "cheese" in cl else 14, "temp": 4.0, "storage_type": "chilled", "rh": 82.0}

    if "sausages and cold meats" in cl:
        return {"category": "processed_meat_map", "ph": 6.0, "respiration_rate": "none", "shelf": 30, "temp": 4.0, "storage_type": "chilled", "rh": 80.0}

    if "meat and offal" in cl or "fish/" in cl or "eggs" in cl:
        if "frozen" in nl:
            return {"category": "fresh_meat", "ph": 5.9, "respiration_rate": "none", "shelf": 180, "temp": -18.0, "storage_type": "frozen", "rh": 85.0}
        return {"category": "fresh_meat", "ph": 6.0, "respiration_rate": "none", "shelf": 10 if "fish/" in cl else 14, "temp": 2.0, "storage_type": "chilled", "rh": 85.0}

    if "rice" in cl or "pasta" in cl or "pulses" in cl or "flour" in cl or "flakes" in cl or "muesli" in cl:
        if moisture <= 15.0:
            return {"category": "grains_legumes", "ph": 6.3, "respiration_rate": "none", "shelf": 365, "temp": 25.0, "storage_type": "ambient", "rh": 65.0}
        return {"category": "general", "ph": 6.2, "respiration_rate": "none", "shelf": 7, "temp": 4.0, "storage_type": "chilled", "rh": 80.0}

    if "fats and oils/oils" in cl or "fats and oils/fats" in cl or "sauces" in cl or "pickles" in cl:
        return {"category": "sauces_pickles_oils", "ph": 5.8, "respiration_rate": "none", "shelf": 270, "temp": 22.0, "storage_type": "ambient", "rh": 55.0}

    if moisture <= 10.0:
        return {"category": "dry_hygroscopic_powder" if fat < 12 else "nuts_oily_snacks", "ph": 5.8, "respiration_rate": "none", "shelf": 180, "temp": 25.0, "storage_type": "ambient", "rh": 60.0}

    return {"category": "general", "ph": 5.8, "respiration_rate": "none", "shelf": 14, "temp": 4.0, "storage_type": "chilled", "rh": 80.0}


def _classify_ifct_food(name: str, grup: str, moisture: float, fat: float) -> dict[str, Any]:
    """Map IFCT 2017 Indian food groups + moisture/fat to packaging attributes."""
    nl = name.lower()
    gl = grup.lower()

    if "fruits" in gl or "vegetables" in gl or "tubers" in gl or "mushrooms" in gl:
        if moisture <= 30.0 or "dry" in nl or "raisin" in nl:
            return {"category": "dry_hygroscopic_powder" if fat < 8 else "nuts_oily_snacks", "ph": 5.2, "respiration_rate": "none", "shelf": 270, "temp": 25.0, "storage_type": "ambient", "rh": 60.0}
        if "green leafy" in gl or "mushroom" in gl:
            return {"category": "fresh_produce", "ph": 6.1, "respiration_rate": "very_high", "shelf": 7, "temp": 4.0, "storage_type": "chilled", "rh": 94.0}
        if "roots and tubers" in gl:
            return {"category": "fresh_produce", "ph": 6.0, "respiration_rate": "low", "shelf": 30, "temp": 12.0, "storage_type": "ambient", "rh": 85.0}
        ph = 3.8 if any(k in nl for k in ("lemon", "lime", "tamarind", "amla", "gooseberry", "orange", "pineapple", "tomato", "mango, green")) else (4.7 if any(k in nl for k in ("guava", "banana", "plantain")) else 5.2)
        resp = "high" if any(k in nl for k in ("berry", "strawberr", "litchi", "sapota", "custard", "papaya")) else ("medium" if any(k in nl for k in ("guava", "mango", "banana", "plantain", "jackfruit", "fig", "pear")) else "low")
        return {"category": "fresh_produce", "ph": ph, "respiration_rate": resp, "shelf": 10 if resp in {"high", "medium"} else 18, "temp": 8.0 if any(k in nl for k in ("banana", "plantain", "mango", "guava", "papaya")) else 4.0, "storage_type": "chilled", "rh": 90.0}

    if "condiments and spices" in gl:
        if moisture <= 25.0:
            return {"category": "spices_coffee_tea", "ph": 5.6, "respiration_rate": "none", "shelf": 365, "temp": 25.0, "storage_type": "ambient", "rh": 60.0}
        return {"category": "fresh_produce", "ph": 5.5, "respiration_rate": "medium", "shelf": 14, "temp": 6.0, "storage_type": "chilled", "rh": 88.0}

    if "cereals and millets" in gl or "grain legumes" in gl:
        return {"category": "grains_legumes", "ph": 6.3, "respiration_rate": "none", "shelf": 365, "temp": 25.0, "storage_type": "ambient", "rh": 65.0}

    if "nuts and oil seeds" in gl:
        if moisture >= 30.0:
            return {"category": "fresh_produce", "ph": 6.1, "respiration_rate": "low", "shelf": 14, "temp": 4.0, "storage_type": "chilled", "rh": 88.0}
        return {"category": "nuts_oily_snacks", "ph": 6.3, "respiration_rate": "none", "shelf": 180, "temp": 25.0, "storage_type": "ambient", "rh": 60.0}

    if "edible oils and fats" in gl:
        return {"category": "sauces_pickles_oils", "ph": 6.0, "respiration_rate": "none", "shelf": 365, "temp": 25.0, "storage_type": "ambient", "rh": 55.0}

    if "milk and milk products" in gl:
        ph = 5.4 if any(k in nl for k in ("paneer", "cheese", "chhena")) else 6.4
        return {"category": "cheese_dairy", "ph": ph, "respiration_rate": "none", "shelf": 21 if moisture < 65 else 7, "temp": 4.0, "storage_type": "chilled", "rh": 85.0}

    if any(k in gl for k in ("fish", "shellfish", "mollusks", "animal meat", "poultry", "egg")):
        return {"category": "fresh_meat", "ph": 6.1, "respiration_rate": "none", "shelf": 7 if "fish" in gl else 12, "temp": 2.0, "storage_type": "chilled", "rh": 85.0}

    if "sugars" in gl:
        return {"category": "dry_hygroscopic_powder" if moisture < 12 else "sauces_pickles_oils", "ph": 5.5, "respiration_rate": "none", "shelf": 365, "temp": 25.0, "storage_type": "ambient", "rh": 60.0}

    return {"category": "general", "ph": 5.8, "respiration_rate": "none", "shelf": 180 if moisture <= 15 else 14, "temp": 25.0 if moisture <= 15 else 4.0, "storage_type": "ambient" if moisture <= 15 else "chilled", "rh": 65.0}


def extract_food_commodities(curated_presets: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Extract real food commodities from curated benchmarks, IFCT 2017, and Swiss FCD."""
    foods: list[dict[str, Any]] = []
    seen_names: set[str] = set()

    for name, item in curated_presets.items():
        seen_names.add(name.lower())
        foods.append({
            "commodity_id": f"PRESET_{len(foods)+1:04d}",
            "commodity_name": item["commodity_name"],
            "source_category": item["commodity_category"],
            "aliases": item.get("aliases", ""),
            "commodity_category": item["commodity_category"],
            "moisture_content_pct": item["moisture_content_pct"],
            "fat_oil_content_pct": item["fat_oil_content_pct"],
            "ph": item["ph"],
            "respiration_rate": item["respiration_rate"],
            "desired_shelf_life_days": item["desired_shelf_life_days"],
            "storage_temp_c": item["storage_temp_c"],
            "storage_type": item["storage_type"],
            "relative_humidity_pct": item["relative_humidity_pct"],
            "transportation_conditions": item["transportation_conditions"],
            "data_source": "Curated Packaging Benchmark",
        })

    if IFCT_CSV.exists():
        with IFCT_CSV.open(encoding="utf-8", errors="replace") as f:
            for row in csv.DictReader(f):
                name = (row.get("name") or "").strip()
                grup = (row.get("grup") or "").strip()
                water = _safe_float(row.get("water"))
                fat = _safe_float(row.get("fatce"))
                if not name or water is None or fat is None:
                    continue
                if "toddy" in name.lower():
                    continue
                if name.lower() in seen_names:
                    continue
                seen_names.add(name.lower())
                meta = _classify_ifct_food(name, grup, water, fat)
                langs = (row.get("lang") or "").strip()[:140]
                foods.append({
                    "commodity_id": f"IFCT_{(row.get('code') or str(len(foods)+1)).strip()}",
                    "commodity_name": name,
                    "source_category": grup,
                    "aliases": langs,
                    "commodity_category": meta["category"],
                    "moisture_content_pct": round(water, 1),
                    "fat_oil_content_pct": round(fat, 1),
                    "ph": meta["ph"],
                    "respiration_rate": meta["respiration_rate"],
                    "desired_shelf_life_days": meta["shelf"],
                    "storage_temp_c": meta["temp"],
                    "storage_type": meta["storage_type"],
                    "relative_humidity_pct": meta["rh"],
                    "transportation_conditions": "regional_standard",
                    "data_source": "IFCT 2017 (Indian Food Composition)",
                })

    if FOOD_COMP_CSV.exists():
        with FOOD_COMP_CSV.open(encoding="utf-8", errors="replace") as f:
            reader = csv.reader(f)
            next(reader, None)
            for row in reader:
                if len(row) <= 61:
                    continue
                name = row[9].strip()
                cat_e = row[14].strip()
                water = _safe_float(row[36])
                fat = _safe_float(row[61])
                if not name or water is None or fat is None:
                    continue
                # Skip alcoholic beverages and prepared liquid drinks not relevant to solid food film packaging
                if cat_e.startswith("Alcoholic beverages") or "Soft drinks" in cat_e or "Water" in cat_e:
                    continue
                if name.lower() in seen_names:
                    continue
                seen_names.add(name.lower())

                meta = _classify_swiss_food(name, cat_e, water, fat)
                foods.append({
                    "commodity_id": f"CH_{row[0].strip() or len(foods)+1}",
                    "commodity_name": name,
                    "source_category": cat_e,
                    "aliases": "",
                    "commodity_category": meta["category"],
                    "moisture_content_pct": round(water, 1),
                    "fat_oil_content_pct": round(fat, 1),
                    "ph": meta["ph"],
                    "respiration_rate": meta["respiration_rate"],
                    "desired_shelf_life_days": meta["shelf"],
                    "storage_temp_c": meta["temp"],
                    "storage_type": meta["storage_type"],
                    "relative_humidity_pct": meta["rh"],
                    "transportation_conditions": "regional_standard",
                    "data_source": "Swiss FCD (food-composition-ch)",
                })

    return foods


def extract_food_requirements() -> list[dict[str, Any]]:
    path = GIT_REPO_DIR / "food_requirements.csv"
    with path.open(encoding="utf-8", errors="replace") as f:
        return [
            {
                "food_category": r["Food_Category"].strip(),
                "min_otr": float(r["Min_OTR"]),
                "max_otr": float(r["Max_OTR"]),
                "min_wvtr": float(r["Min_WVTR"]),
                "max_wvtr": float(r["Max_WVTR"]),
                "description": (r.get("Description") or "").strip(),
            }
            for r in csv.DictReader(f)
        ]


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    from recommender import PRESET_COMMODITIES  # local import avoids circular startup

    observations = extract_clean_git_observations()
    catalog = build_material_catalog(observations)
    food_reqs = extract_food_requirements()
    foods_catalog = extract_food_commodities(PRESET_COMMODITIES)

    write_csv(OUT_DIR / "cleaned_git_observations.csv", observations)
    write_csv(OUT_DIR / "packaging_materials_catalog.csv", catalog)
    write_csv(OUT_DIR / "food_requirements_git.csv", food_reqs)
    write_csv(OUT_DIR / "food_commodities_catalog.csv", foods_catalog)

    git_count = sum(1 for c in catalog if c["source"] == "Food-Pack-Mapper (git)")
    print(f"Extracted {len(observations)} cleaned git observations from Food-Pack-Mapper.")
    print(f"Built catalog with {len(catalog)} materials ({git_count} aggregated from git, {len(catalog) - git_count} reference laminates/films).")
    print(f"Extracted {len(food_reqs)} food barrier categories and {len(foods_catalog)} food commodities.")


if __name__ == "__main__":
    main()
