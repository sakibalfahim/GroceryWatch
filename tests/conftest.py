"""Shared pytest fixtures — isolate runtime dirs from developer machine state."""

from __future__ import annotations

import importlib
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
REPO_ARTIFACTS = ROOT / "artifacts"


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


def _artifacts_complete(artifacts: Path) -> bool:
    required = [
        artifacts / "detector" / "best.pt",
        artifacts / "clip" / "openclip_vitl14_ft.pt",
        artifacts / "clip" / "gallery_emb.npy",
        artifacts / "clip" / "gallery_meta.csv",
        artifacts / "clip" / "match_thresholds.json",
    ]
    return all(p.is_file() for p in required)


@pytest.fixture()
def e2e_runtime(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Real HF weights + isolated outputs/DB for full audit API smokes."""
    if not _artifacts_complete(REPO_ARTIFACTS):
        pytest.skip(
            "HF artifacts missing. Run: python scripts/download_artifacts.py "
            "(or the e2e GitHub Actions job)."
        )

    outputs = tmp_path / "outputs"
    app_data = tmp_path / "app_data"
    for p in (outputs, app_data):
        p.mkdir(parents=True, exist_ok=True)

    monkeypatch.setenv("ARTIFACTS_DIR", str(REPO_ARTIFACTS))
    monkeypatch.setenv("OUTPUTS_DIR", str(outputs))
    monkeypatch.setenv("APP_DATA_DIR", str(app_data))
    monkeypatch.setenv("DEVICE", os.getenv("DEVICE", "cpu"))
    monkeypatch.setenv(
        "DATABASE_URL",
        f"sqlite:///{(app_data / 'audits.db').as_posix()}",
    )
    monkeypatch.setenv("VIDEO_FRAME_STRIDE", os.getenv("VIDEO_FRAME_STRIDE", "30"))
    monkeypatch.setenv("VIDEO_MAX_FRAMES", os.getenv("VIDEO_MAX_FRAMES", "2"))

    import app.config as cfg

    importlib.reload(cfg)
    cfg.ARTIFACTS_DIR = REPO_ARTIFACTS
    cfg.OUTPUTS_DIR = outputs
    cfg.APP_DATA_DIR = app_data
    cfg.DATABASE_URL = os.environ["DATABASE_URL"]
    cfg.DEVICE = os.environ["DEVICE"]
    cfg.VIDEO_FRAME_STRIDE = int(os.environ["VIDEO_FRAME_STRIDE"])
    cfg.VIDEO_MAX_FRAMES = int(os.environ["VIDEO_MAX_FRAMES"])
    cfg.DETECTOR_WEIGHTS = REPO_ARTIFACTS / "detector" / "best.pt"
    cfg.CLIP_WEIGHTS = REPO_ARTIFACTS / "clip" / "openclip_vitl14_ft.pt"
    cfg.GALLERY_EMB = REPO_ARTIFACTS / "clip" / "gallery_emb.npy"
    cfg.GALLERY_META = REPO_ARTIFACTS / "clip" / "gallery_meta.csv"
    cfg.MATCH_THRESHOLDS = REPO_ARTIFACTS / "clip" / "match_thresholds.json"
    cfg.LOCKED_STACK = REPO_ARTIFACTS / "config" / "locked_stack.json"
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
    audit.DEVICE = cfg.DEVICE
    if hasattr(audit, "_BUNDLE"):
        audit._BUNDLE = None

    return {
        "artifacts": REPO_ARTIFACTS,
        "outputs": outputs,
        "app_data": app_data,
        "root": tmp_path,
    }


@pytest.fixture()
def e2e_client(e2e_runtime):
    from fastapi.staticfiles import StaticFiles
    from fastapi.testclient import TestClient

    import app.config as cfg
    import app.main as main

    importlib.reload(main)
    main.OUTPUTS_DIR = cfg.OUTPUTS_DIR
    main.VIDEO_FRAME_STRIDE = cfg.VIDEO_FRAME_STRIDE
    main.VIDEO_MAX_FRAMES = cfg.VIDEO_MAX_FRAMES
    for route in list(main.app.routes):
        if getattr(route, "path", None) == "/outputs":
            main.app.routes.remove(route)
    main.app.mount(
        "/outputs",
        StaticFiles(directory=str(cfg.OUTPUTS_DIR)),
        name="outputs",
    )

    with TestClient(main.app) as client:
        yield client
