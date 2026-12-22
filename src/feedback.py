"""Experimental feedback logging and Active Learning persistence."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FEEDBACK_CSV = PROJECT_ROOT / "data" / "feedback" / "experimental_logs.csv"

FIELDNAMES = [
    "timestamp_utc",
    "commodity_name",
    "commodity_category",
    "moisture_content_pct",
    "fat_oil_content_pct",
    "ph",
    "respiration_rate",
    "desired_shelf_life_days",
    "storage_temp_c",
    "storage_type",
    "relative_humidity_pct",
    "transportation_conditions",
    "material_id",
    "material_name",
    "observed_shelf_life_days",
    "moisture_issue",
    "oxidation_issue",
    "expert_label",
    "notes",
]


def load_feedback_logs(path: Path = FEEDBACK_CSV) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def append_feedback_log(entry: dict[str, Any], path: Path = FEEDBACK_CSV) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {k: entry.get(k, "") for k in FIELDNAMES}
    record["timestamp_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    write_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        if write_header:
            writer.writeheader()
        writer.writerow(record)
    return record
