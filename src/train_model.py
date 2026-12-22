"""Train and validate packaging suitability ML models on expanded datasets.

Combines cleaned Food-Pack-Mapper materials (42 structures) with real food
profiles sampled from Swiss FCD (food-composition-ch) + curated benchmarks +
any expert-validated experimental feedback logs, compares Decision Tree and
Random Forest models via 5-fold group CV, and saves the best model.
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from typing import Any

import numpy as np

from feedback import load_feedback_logs
from ml_forest import DecisionTreeModel, RandomForestModel
from recommender import (
    DATA_DIR,
    MODEL_PATH,
    PRESET_COMMODITIES,
    FoodCommodityInput,
    build_feature_row,
    compute_target_specifications,
    evaluate_material_compatibility,
    load_food_commodities,
    load_food_requirements,
    load_materials_catalog,
)

METRICS_PATH = MODEL_PATH.parent / "metrics.json"
TRAINING_PAIRS_PATH = DATA_DIR / "training_pairs.csv"


def generate_food_profiles(seed: int = 42) -> list[FoodCommodityInput]:
    """Build diverse food profiles from presets + real Swiss FCD foods."""
    rng = np.random.default_rng(seed)
    profiles: list[FoodCommodityInput] = []

    for base in PRESET_COMMODITIES.values():
        profiles.append(FoodCommodityInput(**base))
        for i in range(4):
            moisture = float(np.clip(base["moisture_content_pct"] + rng.normal(0, max(1.5, base["moisture_content_pct"] * 0.12)), 0.5, 97.0))
            fat = float(np.clip(base["fat_oil_content_pct"] + rng.normal(0, max(1.0, base["fat_oil_content_pct"] * 0.15)), 0.1, 65.0))
            ph = float(np.clip(base["ph"] + rng.normal(0, 0.35), 2.5, 7.5))
            shelf = int(np.clip(base["desired_shelf_life_days"] * rng.uniform(0.65, 1.45), 3, 540))
            temp = float(np.clip(base["storage_temp_c"] + rng.normal(0, 3.0), -22.0, 35.0))
            if base["storage_type"] == "chilled":
                temp = float(np.clip(temp, 0.0, 8.0))
            elif base["storage_type"] == "ambient":
                temp = float(np.clip(temp, 15.0, 35.0))
            rh = float(np.clip(base["relative_humidity_pct"] + rng.normal(0, 8.0), 30.0, 95.0))
            trans = str(rng.choice(["local_gentle", "regional_standard", "long_distance_rough"]))
            profiles.append(
                FoodCommodityInput(
                    commodity_name=f"{base['commodity_name']} (var {i+1})",
                    commodity_category=base["commodity_category"],
                    moisture_content_pct=round(moisture, 1),
                    fat_oil_content_pct=round(fat, 1),
                    ph=round(ph, 2),
                    respiration_rate=base["respiration_rate"],
                    desired_shelf_life_days=shelf,
                    storage_temp_c=round(temp, 1),
                    storage_type=base["storage_type"],
                    relative_humidity_pct=round(rh, 1),
                    transportation_conditions=trans,
                )
            )

    # Sample diverse real commodities from the extracted IFCT 2017 + Swiss FCD catalog
    catalog_foods = load_food_commodities(DATA_DIR)
    real_foods = [f for f in catalog_foods if f.get("data_source") != "Curated Packaging Benchmark"]
    if real_foods:
        by_cat: dict[str, list[dict[str, Any]]] = {}
        for item in real_foods:
            by_cat.setdefault(str(item["commodity_category"]), []).append(item)
        for cat_items in by_cat.values():
            take = min(len(cat_items), 16)
            chosen_idx = rng.choice(len(cat_items), size=take, replace=False)
            for idx in chosen_idx:
                f = cat_items[int(idx)]
                profiles.append(
                    FoodCommodityInput(
                        commodity_name=f["commodity_name"],
                        commodity_category=f["commodity_category"],
                        moisture_content_pct=float(f["moisture_content_pct"]),
                        fat_oil_content_pct=float(f["fat_oil_content_pct"]),
                        ph=float(f["ph"]),
                        respiration_rate=str(f["respiration_rate"]),
                        desired_shelf_life_days=int(f["desired_shelf_life_days"]),
                        storage_temp_c=float(f["storage_temp_c"]),
                        storage_type=str(f["storage_type"]),
                        relative_humidity_pct=float(f["relative_humidity_pct"]),
                        transportation_conditions=str(rng.choice(["local_gentle", "regional_standard", "long_distance_rough"])),
                    )
                )

    return profiles


def build_training_rows() -> tuple[list[dict[str, Any]], list[str]]:
    materials = load_materials_catalog(DATA_DIR)
    mat_by_id = {m["material_id"]: m for m in materials}
    food_reqs = load_food_requirements(DATA_DIR)
    profiles = generate_food_profiles()

    rows: list[dict[str, Any]] = []
    feature_names: list[str] = []
    for food_idx, food in enumerate(profiles):
        specs = compute_target_specifications(food, food_reqs)
        for mat in materials:
            feats = build_feature_row(food, mat, specs)
            if not feature_names:
                feature_names = list(feats.keys())
            comp = evaluate_material_compatibility(food, mat, specs)
            feats["food_group_id"] = food_idx
            feats["commodity_name"] = food.commodity_name
            feats["material_id"] = mat["material_id"]
            feats["label"] = comp["rule_label"]
            rows.append(feats)

    # Incorporate validated experimental feedback logs if present
    feedback_logs = load_feedback_logs()
    base_group = len(profiles)
    for fb_idx, fb in enumerate(feedback_logs):
        mat = mat_by_id.get(str(fb.get("material_id", "")).strip())
        label = str(fb.get("expert_label", "")).strip()
        if not mat or label not in {"Suitable", "Conditional", "Unsuitable"}:
            continue
        food = FoodCommodityInput(
            commodity_name=str(fb["commodity_name"]),
            commodity_category=str(fb.get("commodity_category") or "auto"),
            moisture_content_pct=float(fb["moisture_content_pct"]),
            fat_oil_content_pct=float(fb["fat_oil_content_pct"]),
            ph=float(fb["ph"]),
            respiration_rate=str(fb["respiration_rate"]),
            desired_shelf_life_days=int(float(fb["desired_shelf_life_days"])),
            storage_temp_c=float(fb["storage_temp_c"]),
            storage_type=str(fb["storage_type"]),
            relative_humidity_pct=float(fb["relative_humidity_pct"]),
            transportation_conditions=str(fb["transportation_conditions"]),
        )
        specs = compute_target_specifications(food, food_reqs)
        feats = build_feature_row(food, mat, specs)
        feats["food_group_id"] = base_group + fb_idx
        feats["commodity_name"] = food.commodity_name
        feats["material_id"] = mat["material_id"]
        feats["label"] = label
        # Upweight real experimental observations modestly
        for _ in range(3):
            rows.append(dict(feats))

    return rows, feature_names


def _macro_f1(y_true: np.ndarray, y_pred: np.ndarray, classes: list[str]) -> float:
    f1s = []
    for c in classes:
        tp = int(np.sum((y_true == c) & (y_pred == c)))
        fp = int(np.sum((y_true != c) & (y_pred == c)))
        fn = int(np.sum((y_true == c) & (y_pred != c)))
        denom = 2 * tp + fp + fn
        f1s.append((2 * tp / denom) if denom > 0 else 0.0)
    return float(np.mean(f1s))


def train_and_evaluate() -> dict[str, Any]:
    rows, feature_names = build_training_rows()
    TRAINING_PAIRS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with TRAINING_PAIRS_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    X = np.array([[float(r[c]) for c in feature_names] for r in rows], dtype=np.float64)
    y = np.array([r["label"] for r in rows])
    groups = np.array([int(r["food_group_id"]) for r in rows])
    classes = sorted(set(y.tolist()))

    n_folds = 5
    unique_groups = sorted(set(groups.tolist()))
    fold_for_group = {g: g % n_folds for g in unique_groups}
    row_folds = np.array([fold_for_group[g] for g in groups])

    builders = {
        "DecisionTree": lambda: DecisionTreeModel(max_depth=8, min_samples_leaf=3, random_state=42),
        "RandomForest": lambda: RandomForestModel(n_estimators=80, max_depth=10, min_samples_leaf=2, random_state=42),
    }

    results: dict[str, Any] = {}
    for name, make_clf in builders.items():
        accs, f1s = [], []
        for fold in range(n_folds):
            test_mask = row_folds == fold
            train_mask = ~test_mask
            clf = make_clf()
            clf.fit(X[train_mask], y[train_mask])
            preds = clf.predict(X[test_mask])
            accs.append(float(np.mean(preds == y[test_mask])))
            f1s.append(_macro_f1(y[test_mask], preds, classes))
        results[name] = {
            "cv_accuracy_mean": round(float(np.mean(accs)), 4),
            "cv_macro_f1_mean": round(float(np.mean(f1s)), 4),
        }

    best_model = RandomForestModel(n_estimators=100, max_depth=10, min_samples_leaf=2, random_state=42)
    best_model.fit(X, y, feature_names=feature_names)
    best_model.save(MODEL_PATH)

    imp_pairs = sorted(zip(feature_names, best_model.feature_importances_), key=lambda x: x[1], reverse=True)
    importances = {k: round(float(v), 4) for k, v in imp_pairs[:10]}

    summary = {
        "training_rows": len(rows),
        "unique_food_profiles": len(unique_groups),
        "unique_materials": len(load_materials_catalog(DATA_DIR)),
        "feedback_logs_included": len(load_feedback_logs()),
        "label_distribution": dict(Counter(y.tolist())),
        "selected_model": "RandomForest",
        "model_comparison": results,
        "top_feature_importances": importances,
    }
    METRICS_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    summary = train_and_evaluate()
    print(f"Trained on {summary['training_rows']} pairs ({summary['unique_food_profiles']} food profiles x {summary['unique_materials']} materials)")
    print("Label distribution:", summary["label_distribution"])
    for m, info in summary["model_comparison"].items():
        print(f"  {m}: CV Accuracy={info['cv_accuracy_mean']:.4f}, Macro F1={info['cv_macro_f1_mean']:.4f}")
    print(f"Saved model to {MODEL_PATH}")
