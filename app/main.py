"""GroceryWatch FastAPI app — upload shelf media, run audit, view results."""

from __future__ import annotations

import shutil
import uuid
import zipfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from app import db
from app.config import (
    OUTPUTS_DIR,
    VIDEO_FRAME_STRIDE,
    VIDEO_MAX_FRAMES,
    ensure_dirs,
)
from app.pipeline import (
    artifacts_ready,
    audit_image,
    audit_video,
    load_pipeline,
    write_markdown_report,
)

APP_DIR = Path(__file__).resolve().parent
IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
VID_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    ensure_dirs()
    db.init_db()
    if artifacts_ready():
        load_pipeline()
    yield


app = FastAPI(
    title="GroceryWatch",
    description="Market-audit computer vision for shelf detection, brand/SKU ID, and inventory reports.",
    version="1.0.0",
    lifespan=lifespan,
)

app.mount("/static", StaticFiles(directory=str(APP_DIR / "static")), name="static")
app.mount("/outputs", StaticFiles(directory=str(OUTPUTS_DIR)), name="outputs")
templates = Jinja2Templates(directory=str(APP_DIR / "templates"))


def _save_upload(file: UploadFile, dest_dir: Path) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    suffix = Path(file.filename or "upload.bin").suffix.lower()
    name = f"{uuid.uuid4().hex}{suffix}"
    path = dest_dir / name
    with path.open("wb") as f:
        shutil.copyfileobj(file.file, f)
    return path


def _public_output_path(path: str | None) -> str | None:
    if not path:
        return None
    p = Path(path)
    try:
        rel = p.resolve().relative_to(OUTPUTS_DIR.resolve())
        return f"/outputs/{rel.as_posix()}"
    except Exception:
        return None


def _run_and_store(source_type: str, source_name: str, result: dict) -> dict:
    md_path = OUTPUTS_DIR / "reports" / f"{uuid.uuid4().hex}.md"
    write_markdown_report(result, md_path)
    audit_id = db.insert_audit(
        source_type=source_type,
        source_name=source_name,
        result=result,
        annotated_path=result.get("annotated"),
        report_md_path=str(md_path),
    )
    frame_urls = []
    for fr in result.get("annotated_frames") or []:
        frame_urls.append(
            {
                "index": fr.get("index"),
                "url": _public_output_path(fr.get("path")),
                "n_detections": fr.get("n_detections"),
                "shelf_share": fr.get("shelf_share"),
                "oos": fr.get("oos"),
            }
        )
    return {
        "audit_id": audit_id,
        "result": result,
        "annotated_url": _public_output_path(result.get("annotated")),
        "annotated_video_url": _public_output_path(result.get("annotated_video")),
        "annotated_frame_urls": frame_urls,
        "report_md_url": _public_output_path(str(md_path)),
    }


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "artifacts_ready": artifacts_ready(),
            "recent": db.list_audits(20),
        },
    )


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "artifacts_ready": artifacts_ready(),
    }


@app.get("/api/audits")
async def api_list_audits(limit: int = 50):
    return db.list_audits(limit=limit)


@app.get("/api/audits/{audit_id}")
async def api_get_audit(audit_id: int):
    row = db.get_audit(audit_id)
    if row is None:
        raise HTTPException(404, "Audit not found")
    row["annotated_url"] = _public_output_path(row.get("annotated_path"))
    row["report_md_url"] = _public_output_path(row.get("report_md_path"))
    return row


@app.get("/audits/{audit_id}", response_class=HTMLResponse)
async def audit_page(request: Request, audit_id: int):
    row = db.get_audit(audit_id)
    if row is None:
        raise HTTPException(404, "Audit not found")
    import json as _json

    result = row.get("result") or {}
    frame_urls = []
    for fr in result.get("annotated_frames") or []:
        frame_urls.append(
            {
                "index": fr.get("index"),
                "url": _public_output_path(fr.get("path")),
                "n_detections": fr.get("n_detections"),
                "shelf_share": fr.get("shelf_share"),
                "oos": fr.get("oos"),
            }
        )
    return templates.TemplateResponse(
        request=request,
        name="result.html",
        context={
            "audit": row,
            "result_json": _json.dumps(result, indent=2),
            "annotated_url": _public_output_path(row.get("annotated_path")),
            "annotated_video_url": _public_output_path(result.get("annotated_video")),
            "annotated_frame_urls": frame_urls,
            "report_md_url": _public_output_path(row.get("report_md_path")),
            "is_video": row.get("source_type") == "video" or bool(result.get("annotated_video")),
        },
    )


@app.post("/api/audit/image")
async def api_audit_image(file: Annotated[UploadFile, File(...)]):
    if not artifacts_ready():
        raise HTTPException(503, "Artifacts not downloaded. Run scripts/download_artifacts.py")
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in IMG_EXT:
        raise HTTPException(400, f"Unsupported image type: {suffix}")
    path = _save_upload(file, OUTPUTS_DIR / "uploads")
    try:
        result = audit_image(path, save_annotated=True)
        payload = _run_and_store("image", file.filename or path.name, result)
        return JSONResponse(payload)
    except Exception as e:
        raise HTTPException(500, f"Audit failed: {e}") from e


@app.post("/api/audit/video")
async def api_audit_video(file: Annotated[UploadFile, File(...)]):
    if not artifacts_ready():
        raise HTTPException(503, "Artifacts not downloaded. Run scripts/download_artifacts.py")
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in VID_EXT:
        raise HTTPException(400, f"Unsupported video type: {suffix}")
    path = _save_upload(file, OUTPUTS_DIR / "uploads")
    try:
        result = audit_video(
            path,
            frame_stride=VIDEO_FRAME_STRIDE,
            max_frames=VIDEO_MAX_FRAMES,
        )
        payload = _run_and_store("video", file.filename or path.name, result)
        return JSONResponse(payload)
    except Exception as e:
        raise HTTPException(500, f"Video audit failed: {e}") from e


@app.post("/api/audit/batch")
async def api_audit_batch(file: Annotated[UploadFile, File(...)]):
    """Upload a .zip of shelf images; returns per-image audits + aggregate."""
    if not artifacts_ready():
        raise HTTPException(503, "Artifacts not downloaded. Run scripts/download_artifacts.py")
    suffix = Path(file.filename or "").suffix.lower()
    if suffix != ".zip":
        raise HTTPException(400, "Batch upload must be a .zip of images")
    zip_path = _save_upload(file, OUTPUTS_DIR / "uploads")
    extract_dir = OUTPUTS_DIR / "uploads" / f"batch_{uuid.uuid4().hex}"
    extract_dir.mkdir(parents=True, exist_ok=True)
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)
        images = [p for p in extract_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXT]
        if not images:
            raise HTTPException(400, "No images found in zip")
        items = []
        for img in sorted(images)[:100]:
            result = audit_image(img, save_annotated=True)
            items.append(_run_and_store("batch_image", img.name, result))
        agg_sides: dict[str, int] = {}
        for it in items:
            for k, v in it["result"].get("side_counts", {}).items():
                agg_sides[k] = agg_sides.get(k, 0) + int(v)
        total = max(1, sum(agg_sides.values()))
        return {
            "n_images": len(items),
            "aggregate_side_counts": agg_sides,
            "aggregate_shelf_share": {
                "olympic_pct": 100.0 * agg_sides.get("olympic", 0) / total,
                "competitor_pct": 100.0 * agg_sides.get("competitor", 0) / total,
                "unknown_pct": 100.0 * agg_sides.get("unknown", 0) / total,
            },
            "items": items,
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(500, f"Batch audit failed: {e}") from e
