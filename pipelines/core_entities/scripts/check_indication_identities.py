# NOTE: This file was partially generated using AI assistance.
"""Check local indications-list records for the on-label pairs in MATRIX #2347."""

import argparse
import json
import re
from pathlib import Path

# Every Cure Indications List (CC BY 4.0), ac939696, projected to the
# reported EC/target pairs. See check_indication_identities.md for provenance.
REPORTED = {
    "EC:01053": "MONDO:0013187",
    "EC:01177": "MONDO:0007037",
    "EC:01247": "MONDO:0013187",
}


def check(records: list[dict]) -> dict:
    """Return exact on-label hits and coverage gaps without interpreting other targets."""
    if not isinstance(records, list):
        raise ValueError("expected a JSON array of records")
    seen = set()
    hits = []
    for position, row in enumerate(records, start=1):
        if not isinstance(row, dict) or type(row.get("on_label")) is not bool:
            raise ValueError(f"record {position} needs a boolean on_label")
        ec_id = row.get("ec_id")
        if not isinstance(ec_id, str) or not re.fullmatch(r"EC:[0-9]+", ec_id):
            raise ValueError(f"record {position} needs an EC identifier")
        if not row["on_label"] or ec_id not in REPORTED:
            continue
        target = row.get("target")
        if not isinstance(target, str) or not re.fullmatch(r"MONDO:[0-9]{7}", target):
            raise ValueError(f"record {position} needs a MONDO target for {ec_id}")
        seen.add(ec_id)
        if target == REPORTED[ec_id]:
            hits.append({"ec_id": ec_id, "target": target, "record": position})
    return {"records": len(records), "hits": hits, "missing_on_label": sorted(REPORTED.keys() - seen)}


def main() -> int:
    """Report every occurrence, even if other watched IDs are missing."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path, help="Local JSON array with ec_id, target and boolean on_label")
    args = parser.parse_args()
    try:
        result = check(json.loads(args.records.read_text(encoding="utf-8")))
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2))
    if result["missing_on_label"]:
        return 2
    return int(bool(result["hits"]))


if __name__ == "__main__":
    raise SystemExit(main())
