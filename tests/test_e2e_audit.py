"""End-to-end API smokes: multipart upload → pipeline → DB (needs HF weights)."""

from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SHELF_IMAGE = ROOT / "data" / "shelves" / "filled_eval" / "olympic_positive" / "001.jpg"
DEMO_VIDEO = ROOT / "artifacts" / "samples" / "demo_shelf.mp4"


@pytest.mark.e2e
def test_e2e_health_artifacts_ready(e2e_client):
    res = e2e_client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["artifacts_ready"] is True


@pytest.mark.e2e
def test_e2e_audit_image_upload(e2e_client, e2e_runtime):
    assert SHELF_IMAGE.is_file(), f"missing smoke image: {SHELF_IMAGE}"
    with SHELF_IMAGE.open("rb") as fh:
        res = e2e_client.post(
            "/api/audit/image",
            files={"file": (SHELF_IMAGE.name, fh, "image/jpeg")},
        )
    assert res.status_code == 200, res.text
    payload = res.json()
    assert payload["audit_id"] >= 1
    result = payload["result"]
    assert int(result["n_detections"]) >= 1
    share = result["shelf_share"]
    assert "olympic_pct" in share and "competitor_pct" in share and "unknown_pct" in share
    assert payload["annotated_url"]
    assert payload["report_md_url"]

    # annotated file exists under isolated outputs
    ann = Path(result["annotated"])
    assert ann.is_file() and ann.stat().st_size > 0

    # persisted in SQLite
    got = e2e_client.get(f"/api/audits/{payload['audit_id']}")
    assert got.status_code == 200
    row = got.json()
    assert row["source_type"] == "image"
    assert row["n_detections"] == result["n_detections"]


@pytest.mark.e2e
@pytest.mark.e2e_video
def test_e2e_audit_video_upload(e2e_client, e2e_runtime):
    if not DEMO_VIDEO.is_file():
        pytest.skip(f"missing demo video (download artifacts): {DEMO_VIDEO}")

    with DEMO_VIDEO.open("rb") as fh:
        res = e2e_client.post(
            "/api/audit/video",
            files={"file": (DEMO_VIDEO.name, fh, "video/mp4")},
        )
    assert res.status_code == 200, res.text
    payload = res.json()
    assert payload["audit_id"] >= 1
    result = payload["result"]
    assert int(result.get("frames_audited", 0)) >= 1
    assert int(result["n_detections"]) >= 0
    assert "shelf_share" in result
    # annotated video and/or frame scrubber assets
    assert payload.get("annotated_video_url") or payload.get("annotated_frame_urls")
    if result.get("annotated_video"):
        assert Path(result["annotated_video"]).is_file()
