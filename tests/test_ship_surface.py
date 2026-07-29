"""Guardrails for what assessors should find in the repo."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_demo_and_training_present():
    assert (ROOT / "demo.mp4").is_file()
    assert (ROOT / "training_scripts" / "train.ipynb").is_file()
    for name in ("i1.ipynb", "i2.ipynb", "i3.ipynb"):
        assert (ROOT / "training_scripts" / "investigations" / name).is_file()


def test_filled_eval_shelves_present():
    filled = ROOT / "data" / "shelves" / "filled_eval"
    jpgs = list(filled.rglob("*.jpg"))
    assert len(jpgs) >= 5


def test_no_internal_handoff_or_curation_scripts():
    assert not (ROOT / "HANDOFF.md").exists()
    assert not (ROOT / "data" / "synthetic").exists()
    banned = {
        "audit_gallery.py",
        "download_gallery_links.py",
        "normalize_gallery_and_sync.py",
        "sync_manifests_from_disk.py",
    }
    present = {p.name for p in (ROOT / "scripts").glob("*.py")}
    assert banned.isdisjoint(present)
    assert "download_artifacts.py" in present


def test_ci_workflows_exist():
    assert (ROOT / ".github" / "workflows" / "ci.yml").is_file()
    assert (ROOT / ".github" / "workflows" / "cd.yml").is_file()
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "e2e-image" in ci and "e2e-video" in ci
    assert not (ROOT / ".github" / "workflows" / "e2e.yml").exists()
