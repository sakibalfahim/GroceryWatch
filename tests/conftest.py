"""Shared pytest fixtures — isolate runtime dirs from developer machine state."""

from __future__ import annotations

import importlib
import os
from pathlib import Path

import pytest


@pytest.fixture()
def tmp_runtime(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    artifacts = tmp_path / "artifacts"
    outputs = tmp_path / "outputs"
    app_data = tmp_path / "app_data"
    for p in (artifacts, outputs, app_data):
        p.mkdir(parents=True, exist_ok=True)

    monkeypatch.setenv("ARTIFACTS_DIR", str(artifacts))
    monkeypatch.setenv("OUTPUTS_DIR", str(outputs))
    monkeypatch.setenv("APP_DATA_DIR", str(app_data))
    monkeypatch.setenv("DEVICE", "cpu")
    monkeypatch.setenv(
        "DATABASE_URL",
        f"sqlite:///{(app_data / 'audits.db').as_posix()}",
    )

    import app.config as cfg

    importlib.reload(cfg)
    cfg.ARTIFACTS_DIR = artifacts
    cfg.OUTPUTS_DIR = outputs
    cfg.APP_DATA_DIR = app_data
    cfg.DATABASE_URL = os.environ["DATABASE_URL"]
    cfg.DEVICE = "cpu"
    cfg.DETECTOR_WEIGHTS = artifacts / "detector" / "best.pt"
    cfg.CLIP_WEIGHTS = artifacts / "clip" / "openclip_vitl14_ft.pt"
    cfg.GALLERY_EMB = artifacts / "clip" / "gallery_emb.npy"
    cfg.GALLERY_META = artifacts / "clip" / "gallery_meta.csv"
    cfg.MATCH_THRESHOLDS = artifacts / "clip" / "match_thresholds.json"
    cfg.LOCKED_STACK = artifacts / "config" / "locked_stack.json"
    cfg.ensure_dirs()

    import app.db as db

    importlib.reload(db)
    db.DB_PATH = app_data / "audits.db"
    db.init_db()

    import app.pipeline.audit as audit

    importlib.reload(audit)
    audit.OUTPUTS_DIR = outputs
    audit.DETECTOR_WEIGHTS = cfg.DETECTOR_WEIGHTS
    audit.CLIP_WEIGHTS = cfg.CLIP_WEIGHTS
    audit.GALLERY_EMB = cfg.GALLERY_EMB
    audit.GALLERY_META = cfg.GALLERY_META
    audit.MATCH_THRESHOLDS = cfg.MATCH_THRESHOLDS
    audit.DEVICE = "cpu"

    return {
        "artifacts": artifacts,
        "outputs": outputs,
        "app_data": app_data,
        "root": tmp_path,
    }
