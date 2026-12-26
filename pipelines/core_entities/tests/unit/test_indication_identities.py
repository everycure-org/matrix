# NOTE: This file was partially generated using AI assistance.
"""Offline CLI tests for the three reported pairs. See scripts/check_indication_identities.md."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "check_indication_identities.py"


def run_check(tmp_path, rows):
    path = tmp_path / "records.json"
    path.write_text(json.dumps(rows), encoding="utf-8")
    return subprocess.run([sys.executable, str(SCRIPT), str(path)], capture_output=True, text=True)


@pytest.fixture
def reported():
    return [
        {"ec_id": "EC:01053", "target": "MONDO:0013187", "on_label": True},
        {"ec_id": "EC:01177", "target": "MONDO:0007037", "on_label": True},
        {"ec_id": "EC:01247", "target": "MONDO:0013187", "on_label": True},
    ]


def test_reordered_records_with_renamed_disease_still_trigger_review(tmp_path, reported):
    # Given the same join keys in another order with changed display text
    reported[0]["disease_name"] = "Anderson-Fabry disease"
    # When checking without any original index column
    result = run_check(tmp_path, reported[::-1])
    # Then each occurrence is located in the supplied array
    assert result.returncode == 1
    assert json.loads(result.stdout)["hits"] == [
        {"ec_id": "EC:01247", "target": "MONDO:0013187", "record": 1},
        {"ec_id": "EC:01177", "target": "MONDO:0007037", "record": 2},
        {"ec_id": "EC:01053", "target": "MONDO:0013187", "record": 3},
    ]


def test_synonyms_off_label_and_other_subjects_do_not_trigger_review(tmp_path, reported):
    # Given synthetic rows with stable identifiers and two names for MONDO:0010526
    rows = [
        {"ec_id": "EC:01053", "target": "MONDO:0010526", "on_label": True, "disease_name": name}
        for name in ("Fabry disease", "Anderson-Fabry disease")
    ]
    rows += [
        {"ec_id": "EC:01177", "target": "MONDO:0100464", "on_label": True},
        {"ec_id": "EC:01247", "target": "MONDO:0010526", "on_label": True},
        {**reported[0], "on_label": False},
        {**reported[1], "ec_id": "EC:99999"},
    ]
    # When all three watched subjects are represented
    result = run_check(tmp_path, rows)
    # Then no reported on-label pair recurs
    assert result.returncode == 0
    assert json.loads(result.stdout) == {"records": 6, "hits": [], "missing_on_label": []}


def test_missing_subject_does_not_hide_hits_or_pass(tmp_path, reported):
    # Given an incomplete export containing a repeated hit
    rows = [reported[0], reported[0], {**reported[1], "on_label": False}]
    # When coverage is checked
    result = run_check(tmp_path, rows)
    # Then gaps and hits are reported independently
    assert result.returncode == 2
    summary = json.loads(result.stdout)
    assert summary["missing_on_label"] == ["EC:01177", "EC:01247"]
    assert [hit["record"] for hit in summary["hits"]] == [1, 2]


@pytest.mark.parametrize("bad", [{"on_label": "false"}, {"on_label": 1}, {"target": None}, {"ec_id": " EC:01053"}])
def test_invalid_input_is_not_a_clean_result(tmp_path, reported, bad):
    # Given a malformed record
    reported[0].update(bad)
    # When the export is checked
    result = run_check(tmp_path, reported)
    # Then the affected record is identified
    assert result.returncode == 2
    assert "record 1" in result.stderr


def test_empty_export_requires_review(tmp_path):
    # Given an export with no records
    rows = []
    # When no pair can be evaluated
    result = run_check(tmp_path, rows)
    # Then every subject is missing
    assert result.returncode == 2
    assert json.loads(result.stdout)["missing_on_label"] == ["EC:01053", "EC:01177", "EC:01247"]
