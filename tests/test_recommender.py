"""Automated accuracy, safety-gate, dataset, and API verification tests."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from api import AIChatRequest, AIParseRequest, AIVoiceParseRequest, BatchRecommendRequest, RecommendRequest, ai_chat, ai_parse_query, ai_parse_voice, get_foods, get_materials, get_metrics, health, recommend_batch, recommend_packaging  # noqa: E402
from ai_assistant import _clean_audio_mime  # noqa: E402
from feedback import append_feedback_log, load_feedback_logs  # noqa: E402
from recommender import PRESET_COMMODITIES, FoodCommodityInput, PackagingRecommender  # noqa: E402


class TestPackagingRecommender(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.rec = PackagingRecommender()

    def test_expanded_datasets_loaded_and_cleaned(self) -> None:
        self.assertGreaterEqual(len(self.rec.observations), 180)
        self.assertGreaterEqual(len(self.rec.materials), 48)
        self.assertGreaterEqual(len(self.rec.food_commodities), 1400)
        self.assertEqual(len(self.rec.food_reqs), 8)
        for m in self.rec.materials:
            self.assertLessEqual(m["otr"], 5e5)
            self.assertGreaterEqual(m["otr"], 1e-2)
            self.assertLessEqual(m["wvtr"], 5e5)
            self.assertGreaterEqual(m["wvtr"], 0.01)

    def test_potato_chips_high_barrier_and_shelf_life(self) -> None:
        res = self.rec.recommend(
            FoodCommodityInput(
                commodity_name="Potato Chips",
                moisture_content_pct=2.0,
                fat_oil_content_pct=35.0,
                ph=6.0,
                respiration_rate="none",
                desired_shelf_life_days=120,
                storage_temp_c=25.0,
                storage_type="ambient",
                relative_humidity_pct=60.0,
                transportation_conditions="long_distance_rough",
            )
        )
        top_names = [m["display_name"] for m in res["top_recommendations"][:3]]
        self.assertTrue(
            any("Metallized BOPP" in n or "Aluminum Foil" in n or "PE/EVOH" in n for n in top_names),
            f"Expected high-barrier snack film in top 3, got {top_names}",
        )
        top = res["top_recommendations"][0]
        self.assertGreater(top["estimated_shelf_life_days"], top["unpackaged_baseline_days"])
        self.assertIn("image_url", top)
        self.assertTrue(top["image_url"].startswith("/static/images/materials/"))
        self.assertIn("sustainability_analysis", res)
        self.assertEqual(len(res["permeability_map_points"]), len(self.rec.materials))
        rec_ids = {m["material_id"] for m in res["top_recommendations"]}
        self.assertFalse(any("LDPE" in x or "CARROT" in x or "METHYLCELLULOSE" in x for x in rec_ids))

    def test_fresh_strawberries_require_breathable_map(self) -> None:
        res = self.rec.recommend(
            FoodCommodityInput(
                commodity_name="Fresh Strawberries",
                commodity_category="fresh_produce",
                moisture_content_pct=90.0,
                fat_oil_content_pct=0.3,
                ph=3.5,
                respiration_rate="high",
                desired_shelf_life_days=10,
                storage_temp_c=4.0,
                storage_type="chilled",
                relative_humidity_pct=90.0,
                sustainability_preference="eco_first",
            )
        )
        specs = res["target_specifications"]
        self.assertGreaterEqual(specs["target_otr_min"], 10000.0)
        self.assertIn("O2", specs["recommended_map_gas_composition"])
        self.assertGreaterEqual(res["top_recommendations"][0]["otr"], 10000.0)

    def test_frozen_storage_blocks_brittle_materials(self) -> None:
        res = self.rec.recommend(
            FoodCommodityInput(
                commodity_name="Frozen Peas",
                moisture_content_pct=78.0,
                fat_oil_content_pct=0.5,
                ph=6.5,
                respiration_rate="none",
                desired_shelf_life_days=240,
                storage_temp_c=-18.0,
                storage_type="frozen",
                relative_humidity_pct=85.0,
            )
        )
        for rec in res["top_recommendations"]:
            self.assertNotIn("Polylactic Acid", rec["display_name"])
            self.assertNotIn("Chitosan Bio-film", rec["display_name"])

    def test_fastapi_endpoints_and_food_search(self) -> None:
        h = health()
        self.assertEqual(h["status"], "ok")
        self.assertGreaterEqual(h["materials_loaded"], 48)
        self.assertGreaterEqual(h["foods_loaded"], 1400)
        self.assertTrue(h["model_active"])

        for q in ("walnut", "guava", "dates", "turmeric"):
            foods = get_foods(search=q, category=None, storage_type=None, limit=20)
            self.assertGreaterEqual(foods["matched_count"], 1, f"Missing food search match for '{q}'")

        mats = get_materials(source="Food-Pack-Mapper", sustainable_only=False, search=None)
        self.assertGreaterEqual(mats["count"], 30)

        all_mats = get_materials(source=None, sustainable_only=False, search=None)
        static_root = Path(__file__).resolve().parent.parent / "src"
        for m in all_mats["materials"]:
            rel = m["image_url"].lstrip("/")
            self.assertTrue((static_root / rel).exists(), f"Missing image file for {m['material_id']}: {rel}")

        met = get_metrics()
        self.assertTrue(met["available"])

        rec = recommend_packaging(
            RecommendRequest(
                commodity_name="Instant Coffee",
                moisture_content_pct=3.0,
                fat_oil_content_pct=0.5,
                ph=5.0,
                respiration_rate="none",
                desired_shelf_life_days=365,
                storage_temp_c=25.0,
                storage_type="ambient",
                relative_humidity_pct=65.0,
                transportation_conditions="long_distance_rough",
                sustainability_preference="cost_optimized",
                pack_weight_g=500.0,
                batch_quantity=2000,
            )
        )
        self.assertLessEqual(rec["target_specifications"]["target_wvtr_max"], 3.0)
        self.assertIn("traceability_payload", rec)
        self.assertEqual(rec["batch_costing"]["batch_quantity"], 2000)
        self.assertGreater(rec["batch_costing"]["total_batch_cost_inr"], 0)
        self.assertEqual(len(rec["spoilage_risk_profile"]), 4)
        self.assertGreaterEqual(len(rec["compliance_notes"]), 1)
        self.assertIn("seal_temp_c", rec["equipment_and_sealing"])

        parsed = ai_parse_query(AIParseRequest(description="Fresh strawberries for chilled transport 10 days"))
        self.assertIn("fields", parsed)
        self.assertIn("commodity_name", parsed["fields"])
        chat = ai_chat(AIChatRequest(question="Why is barrier important?", analysis_result=rec))
        self.assertIn("answer", chat)

    def test_category_recommendation_and_visual_diversity(self) -> None:
        top_materials: set[str] = set()
        top_images: set[str] = set()
        for preset in PRESET_COMMODITIES.values():
            out = self.rec.recommend(FoodCommodityInput(**preset))
            top = out["top_recommendations"][0]
            top_materials.add(top["material_id"])
            top_images.add(top["image_url"])
        self.assertGreaterEqual(len(top_materials), 6, f"Expected diverse winners across categories, got {top_materials}")
        self.assertGreaterEqual(len(top_images), 6, f"Expected diverse packaging photos across categories, got {top_images}")

    def test_multilingual_ai_parsing_and_voice_validation(self) -> None:
        self.assertEqual(_clean_audio_mime("audio/webm;codecs=opus"), "audio/webm")
        self.assertEqual(_clean_audio_mime("audio/x-wav"), "audio/wav")

        # Telugu & Hindi prompt extraction must return complete structured 12+ fields
        telugu_res = ai_parse_query(
            AIParseRequest(description="తాజా మామిడికాయలు 10 రోజులు ఫ్రిజ్ లో పెట్టాలి")
        )
        hindi_res = ai_parse_query(
            AIParseRequest(description="आलू चिप्स 4 महीने के लिए नमी से बचाना है")
        )
        for parsed in (telugu_res, hindi_res):
            fields = parsed["fields"]
            self.assertIn("commodity_name", fields)
            self.assertIn(fields["storage_type"], {"ambient", "chilled", "frozen"})
            self.assertGreaterEqual(fields["desired_shelf_life_days"], 1)

        # Verify AIVoiceParseRequest model validation works cleanly
        req = AIVoiceParseRequest(audio_base64="UklGRiQAAABXQVZFZm10IBAAAAABAAEAQB8AAEAfAAABAAgAZGF0YQAAAAA=", mime_type="audio/wav;codecs=1")
        self.assertEqual(req.mime_type, "audio/wav;codecs=1")

    def test_large_scale_bulk_packaging_and_batch_api(self) -> None:
        # 500 kg FIBC jumbo bulk grains
        fibc_out = self.rec.recommend(
            FoodCommodityInput(
                commodity_name="Basmati Rice Bulk Tonnage",
                commodity_category="grains_legumes",
                moisture_content_pct=11.0,
                fat_oil_content_pct=2.0,
                ph=6.4,
                respiration_rate="none",
                desired_shelf_life_days=365,
                storage_temp_c=25.0,
                storage_type="ambient",
                relative_humidity_pct=70.0,
                transportation_conditions="long_distance_rough",
                sustainability_preference="cost_optimized",
                pack_weight_g=500_000.0,
                batch_quantity=200,
            )
        )
        self.assertEqual(fibc_out["top_recommendations"][0]["material_id"], "SUP_FIBC_JUMBO")
        self.assertEqual(fibc_out["batch_costing"]["total_commodity_tonnes"], 100.0)
        self.assertGreater(fibc_out["batch_costing"]["estimated_pallets"], 100)

        # 200 kg drum / IBC liquid oil containment
        drum_out = self.rec.recommend(
            FoodCommodityInput(
                commodity_name="Bulk Groundnut Oil",
                commodity_category="sauces_pickles_oils",
                moisture_content_pct=5.0,
                fat_oil_content_pct=95.0,
                ph=6.0,
                respiration_rate="none",
                desired_shelf_life_days=365,
                storage_temp_c=25.0,
                storage_type="ambient",
                relative_humidity_pct=65.0,
                transportation_conditions="long_distance_rough",
                pack_weight_g=200_000.0,
                batch_quantity=100,
            )
        )
        self.assertEqual(drum_out["top_recommendations"][0]["material_id"], "SUP_HDPE_DRUM_LINER")

        # Enterprise batch endpoint + pagination checks
        batch = recommend_batch(
            BatchRecommendRequest(
                items=[
                    RecommendRequest(commodity_name="Potato Chips", commodity_category="nuts_oily_snacks", moisture_content_pct=2.0, fat_oil_content_pct=35.0, ph=6.0, desired_shelf_life_days=150, pack_weight_g=50.0, batch_quantity=600_000),
                    RecommendRequest(commodity_name="Bulk Wheat", commodity_category="grains_legumes", moisture_content_pct=11.0, fat_oil_content_pct=2.0, ph=6.3, desired_shelf_life_days=365, pack_weight_g=500_000.0, batch_quantity=50),
                ]
            )
        )
        self.assertEqual(batch["count"], 2)
        self.assertEqual(batch["results"][0]["batch_costing"]["volume_discount_pct"], 35)
        self.assertGreater(batch["totals"]["total_commodity_tonnes"], 50.0)
        page2 = get_foods(search=None, category=None, storage_type=None, limit=50, offset=50)
        self.assertEqual(len(page2["foods"]), 50)
        self.assertEqual(page2["offset"], 50)

    def test_feedback_logging_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fb_file = Path(tmp) / "logs.csv"
            append_feedback_log(
                {
                    "commodity_name": "Roasted Cashews",
                    "material_id": "SUP_MET_BOPP",
                    "material_name": "Metallized BOPP",
                    "observed_shelf_life_days": 180,
                    "expert_label": "Suitable",
                },
                path=fb_file,
            )
            logs = load_feedback_logs(path=fb_file)
            self.assertEqual(len(logs), 1)
            self.assertEqual(logs[0]["commodity_name"], "Roasted Cashews")


if __name__ == "__main__":
    unittest.main(verbosity=2)
