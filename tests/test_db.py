"""SQLite audit persistence."""

from __future__ import annotations

from app import db


def test_insert_list_get_audit(tmp_runtime):
    result = {
        "n_detections": 12,
        "shelf_share": {
            "olympic_pct": 25.0,
            "competitor_pct": 70.0,
            "unknown_pct": 5.0,
        },
        "oos": False,
        "latency_ms": 123.4,
        "side_counts": {"olympic": 3, "competitor": 8, "unknown": 1},
    }
    audit_id = db.insert_audit(
        source_type="image",
        source_name="shelf.jpg",
        result=result,
        annotated_path="/tmp/ann.jpg",
        report_md_path="/tmp/r.md",
    )
    assert audit_id >= 1

    rows = db.list_audits(10)
    assert rows
    assert rows[0]["id"] == audit_id
    assert rows[0]["n_detections"] == 12
    assert abs(rows[0]["olympic_pct"] - 25.0) < 1e-6
    assert rows[0]["oos"] == 0

    got = db.get_audit(audit_id)
    assert got is not None
    assert got["source_name"] == "shelf.jpg"
    assert got["result"]["n_detections"] == 12
    assert db.get_audit(999_999) is None
