"""Market-audit CV pipeline: detect → identify → inventory metrics → report."""

from __future__ import annotations

import json
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageOps

from app.config import (
    CLIP_WEIGHTS,
    DETECTOR_WEIGHTS,
    DEVICE,
    GALLERY_EMB,
    GALLERY_META,
    MATCH_THRESHOLDS,
    OUTPUTS_DIR,
    YOLO_CONF,
    YOLO_IMGSZ,
    YOLO_IOU,
    YOLO_WORKERS,
    ensure_dirs,
)


def _resolve_torch_device() -> torch.device:
    if DEVICE.startswith("cuda") and torch.cuda.is_available():
        return torch.device("cuda:0")
    return torch.device("cpu")


def pad_square(im: Image.Image, fill=(255, 255, 255)) -> Image.Image:
    s = max(im.size)
    return ImageOps.expand(
        im,
        border=(
            (s - im.size[0]) // 2,
            (s - im.size[1]) // 2,
            (s - im.size[0] + 1) // 2,
            (s - im.size[1] + 1) // 2,
        ),
        fill=fill,
    )


@dataclass
class PipelineBundle:
    detector: Any
    clip_model: Any
    preprocess: Any
    gal_emb: np.ndarray
    gmeta: pd.DataFrame
    id_list: list[str]
    key_to_idx: dict[str, list[int]]
    brand_to_idx: dict[str, list[int]]
    side_to_idx: dict[str, list[int]]
    t_best: float
    t_margin: float
    stocked_med: float
    oos_cut: int
    device: torch.device


_BUNDLE: PipelineBundle | None = None


def artifacts_ready() -> bool:
    return all(
        p.exists()
        for p in (DETECTOR_WEIGHTS, CLIP_WEIGHTS, GALLERY_EMB, GALLERY_META, MATCH_THRESHOLDS)
    )


def load_pipeline(force: bool = False) -> PipelineBundle:
    global _BUNDLE
    if _BUNDLE is not None and not force:
        return _BUNDLE
    if not artifacts_ready():
        raise FileNotFoundError("Artifacts missing. Run: python -m scripts.download_artifacts")

    import open_clip
    from ultralytics import YOLO

    device = _resolve_torch_device()
    thr = json.loads(MATCH_THRESHOLDS.read_text(encoding="utf-8"))
    gmeta = pd.read_csv(GALLERY_META)
    gal_emb = np.load(GALLERY_EMB)
    if len(gmeta) != len(gal_emb):
        raise RuntimeError("gallery_meta / gallery_emb length mismatch")

    detector = YOLO(str(DETECTOR_WEIGHTS))
    model, _, preprocess = open_clip.create_model_and_transforms(
        thr.get("model_id", "ViT-L-14"),
        pretrained=thr.get("pretrained", "openai"),
    )
    ckpt = torch.load(CLIP_WEIGHTS, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model = model.to(device).eval()

    id_list = gmeta["id_key"].tolist()
    key_to_idx: dict[str, list[int]] = defaultdict(list)
    brand_to_idx: dict[str, list[int]] = defaultdict(list)
    side_to_idx: dict[str, list[int]] = defaultdict(list)
    for i in range(len(gmeta)):
        r = gmeta.iloc[i]
        key_to_idx[r["id_key"]].append(i)
        brand_to_idx[r["brand"]].append(i)
        side_to_idx[r["side"]].append(i)

    # OOS calibration: use detection counts on a few gallery-unrelated heuristic defaults
    # Prefer values baked into thresholds if present; else sensible defaults from prod.
    stocked_med = float(thr.get("oos_stocked_med", 8.0))
    oos_cut = int(thr.get("oos_cut", 3))

    _BUNDLE = PipelineBundle(
        detector=detector,
        clip_model=model,
        preprocess=preprocess,
        gal_emb=gal_emb,
        gmeta=gmeta,
        id_list=id_list,
        key_to_idx=dict(key_to_idx),
        brand_to_idx=dict(brand_to_idx),
        side_to_idx=dict(side_to_idx),
        t_best=float(thr.get("t_best", 0.18)),
        t_margin=float(thr.get("t_margin", 0.01)),
        stocked_med=stocked_med,
        oos_cut=oos_cut,
        device=device,
    )
    return _BUNDLE


def _agg_max(bundle: PipelineBundle, q: np.ndarray, indices: list[int]) -> dict[str, float]:
    idxs = np.asarray(indices, dtype=np.int64)
    sims = (q @ bundle.gal_emb[idxs].T)[0]
    best: dict[str, float] = {}
    for j, gi in enumerate(idxs):
        k = bundle.id_list[int(gi)]
        s = float(sims[j])
        if k not in best or s > best[k]:
            best[k] = s
    return best


def _predict_raw(bundle: PipelineBundle, q: np.ndarray):
    side_scores = {
        s: max(_agg_max(bundle, q, idxs).values()) for s, idxs in bundle.side_to_idx.items()
    }
    side = max(side_scores, key=side_scores.get)
    brand_scores = {}
    for b, idxs in bundle.brand_to_idx.items():
        if bundle.gmeta.iloc[idxs[0]]["side"] != side:
            continue
        brand_scores[b] = max(_agg_max(bundle, q, idxs).values())
    brand = max(brand_scores, key=brand_scores.get)
    sm = _agg_max(bundle, q, bundle.brand_to_idx[brand])
    ranked = sorted(sm.items(), key=lambda kv: -kv[1])
    best_key, best = ranked[0]
    margin = best - (ranked[1][1] if len(ranked) > 1 else -1.0)
    flat = sorted(
        _agg_max(bundle, q, list(range(len(bundle.gmeta)))).items(),
        key=lambda kv: -kv[1],
    )
    return (
        best_key,
        float(best),
        float(margin),
        flat[0][0],
        float(flat[0][1]),
        float(flat[0][1] - (flat[1][1] if len(flat) > 1 else -1.0)),
    )


def _identify(bundle: PipelineBundle, q: np.ndarray) -> dict[str, Any]:
    hk, bestv, margin, fk, fbest, fmargin = _predict_raw(bundle, q)
    pred, pbest, pm = hk, bestv, margin
    # flat rescue when hierarchical is uncertain
    if (bestv < bundle.t_best) or (margin < bundle.t_margin):
        if (
            fbest >= bundle.t_best
            and fmargin >= bundle.t_margin
            and fk.split("|", 1)[0] == hk.split("|", 1)[0]
        ):
            pred, pbest, pm = fk, fbest, fmargin
    unk = (pbest < bundle.t_best) or (pm < bundle.t_margin)
    if unk:
        return {
            "side": "unknown",
            "brand": "unknown",
            "sku_slug": "unknown",
            "id_key": None,
            "product_type": "unknown",
            "size_variant": "unknown",
            "best": pbest,
            "margin": pm,
            "unknown": True,
        }
    side, brand, sku = pred.split("|", 2)
    # product_type from gallery meta if available
    rows = bundle.gmeta[bundle.gmeta["id_key"] == pred]
    ptype = (
        str(rows.iloc[0]["product_type"]) if len(rows) and "product_type" in rows.columns else ""
    )
    return {
        "side": side,
        "brand": brand,
        "sku_slug": sku,
        "id_key": pred,
        "product_type": ptype or "unknown",
        "size_variant": "large" if sku.endswith("_large") else "standard",
        "best": pbest,
        "margin": pm,
        "unknown": False,
    }


@torch.inference_mode()
def _embed_pils(bundle: PipelineBundle, pils: list[Image.Image], bs: int = 32) -> np.ndarray:
    vecs = []
    for i in range(0, len(pils), bs):
        batch = torch.stack(
            [bundle.preprocess(pad_square(im.convert("RGB"))) for im in pils[i : i + bs]]
        ).to(bundle.device)
        feat = F.normalize(bundle.clip_model.encode_image(batch).float(), dim=-1)
        vecs.append(feat.cpu().numpy())
    return np.concatenate(vecs, axis=0)


def _gap_oos(xyxy: np.ndarray, w: int, h: int) -> tuple[bool, float]:
    if len(xyxy) == 0:
        return True, 1.0
    yc = (xyxy[:, 1] + xyxy[:, 3]) / 2.0
    bands = np.digitize(yc, np.linspace(0, h, 4)[1:-1])
    scores = []
    for b in range(3):
        xs = xyxy[bands == b]
        if len(xs) == 0:
            scores.append(1.0)
            continue
        intervals = sorted([(float(a), float(c)) for a, _, c, _ in xs])
        merged: list[list[float]] = []
        for a, c in intervals:
            if not merged or a > merged[-1][1]:
                merged.append([a, c])
            else:
                merged[-1][1] = max(merged[-1][1], c)
        covered = sum(c - a for a, c in merged)
        scores.append(max(0.0, 1.0 - covered / max(1.0, float(w))))
    score = float(np.mean(scores))
    return score >= 0.55, score


def _shelf_rows(xyxy: np.ndarray, h: int, n_rows: int = 3) -> list[int]:
    if len(xyxy) == 0:
        return []
    yc = (xyxy[:, 1] + xyxy[:, 3]) / 2.0
    edges = np.linspace(0, h, n_rows + 1)
    return [int(np.digitize(y, edges[1:-1])) for y in yc]


def _draw_detections(im: Image.Image, dets: list[dict[str, Any]]) -> Image.Image:
    out = im.copy()
    draw = ImageDraw.Draw(out)
    for d in dets:
        x1, y1, x2, y2 = d["bbox"]
        color = {
            "olympic": (0, 140, 0),
            "competitor": (200, 90, 0),
            "unknown": (90, 90, 90),
        }[d["side"]]
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
        label = d["sku_slug"] if d["side"] != "unknown" else "unknown"
        draw.text((x1 + 2, max(0, y1 - 12)), str(label)[:28], fill=color)
    return out


def audit_image(
    image_path: Path | str,
    *,
    save_annotated: bool = True,
    out_stem: str | None = None,
    return_pil: bool = False,
) -> dict[str, Any]:
    """Run full shelf audit on one image."""
    ensure_dirs()
    bundle = load_pipeline()
    image_path = Path(image_path)
    t0 = time.time()

    yolo_device = 0 if bundle.device.type == "cuda" else "cpu"
    pred = bundle.detector.predict(
        source=str(image_path),
        imgsz=YOLO_IMGSZ,
        conf=YOLO_CONF,
        iou=YOLO_IOU,
        device=yolo_device,
        verbose=False,
        workers=YOLO_WORKERS,
    )[0]

    im = Image.open(image_path).convert("RGB")
    w, h = im.size
    n = 0 if pred.boxes is None else len(pred.boxes)
    xyxy = pred.boxes.xyxy.cpu().numpy() if n else np.zeros((0, 4))
    confs = pred.boxes.conf.cpu().numpy().tolist() if n else []

    crops: list[Image.Image] = []
    boxes: list[tuple[int, int, int, int]] = []
    for b in xyxy:
        x1, y1, x2, y2 = map(int, b.tolist())
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 > x1 and y2 > y1:
            crops.append(im.crop((x1, y1, x2, y2)))
            boxes.append((x1, y1, x2, y2))

    ids = []
    if crops:
        emb = _embed_pils(bundle, crops)
        ids = [_identify(bundle, emb[i : i + 1]) for i in range(len(crops))]

    rows = _shelf_rows(np.array(boxes) if boxes else np.zeros((0, 4)), h)
    side_counts: dict[str, int] = defaultdict(int)
    brand_counts: dict[str, int] = defaultdict(int)
    sku_counts: dict[str, int] = defaultdict(int)
    type_counts: dict[str, int] = defaultdict(int)
    dets: list[dict[str, Any]] = []
    for box, ident, row in zip(boxes, ids, rows, strict=True):
        side_counts[ident["side"]] += 1
        brand_counts[ident["brand"]] += 1
        sku_counts[ident["sku_slug"]] += 1
        type_counts[ident.get("product_type", "unknown")] += 1
        dets.append({"bbox": list(box), "row": int(row), **ident})

    nn = max(1, len(dets))
    olympic = side_counts.get("olympic", 0)
    competitor = side_counts.get("competitor", 0)
    unknown = side_counts.get("unknown", 0)
    known = olympic + competitor
    share = {
        "olympic_pct": 100.0 * olympic / nn,
        "competitor_pct": 100.0 * competitor / nn,
        "unknown_pct": 100.0 * unknown / nn,
        "olympic_among_known_pct": (100.0 * olympic / known) if known else 0.0,
    }

    gap_flag, gap_score = _gap_oos(xyxy, w, h)
    low_count = n <= bundle.oos_cut
    oos = bool(low_count or (gap_flag and n < bundle.stocked_med * 0.35))

    annotated_path = None
    pil_ann = _draw_detections(im, dets)
    if save_annotated:
        stem = out_stem or image_path.stem
        annotated_path = str(OUTPUTS_DIR / "annotated" / f"{stem}_ann.jpg")
        Path(annotated_path).parent.mkdir(parents=True, exist_ok=True)
        pil_ann.save(annotated_path, quality=92)

    latency_ms = (time.time() - t0) * 1000.0
    out = {
        "image": str(image_path),
        "n_detections": len(dets),
        "side_counts": dict(side_counts),
        "brand_counts": dict(brand_counts),
        "sku_counts": dict(sku_counts),
        "type_counts": dict(type_counts),
        "shelf_share": share,
        "oos": oos,
        "oos_parts": {
            "low_count": low_count,
            "gap_flag": gap_flag,
            "gap_score": gap_score,
            "mean_conf": float(np.mean(confs)) if confs else 0.0,
            "raw_det_count": n,
        },
        "detections": dets,
        "annotated": annotated_path,
        "latency_ms": latency_ms,
    }
    if return_pil:
        out["_pil_annotated"] = pil_ann
    return out


def audit_video(
    video_path: Path | str,
    *,
    frame_stride: int = 6,
    max_frames: int = 40,
) -> dict[str, Any]:
    """Sample frames, build scrubbable annotated MP4 + per-frame stills."""
    ensure_dirs()
    video_path = Path(video_path)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0) or 25.0
    frame_reports: list[dict[str, Any]] = []
    annotated_frames_meta: list[dict[str, Any]] = []
    written_bgr: list[np.ndarray] = []
    fi = 0
    kept = 0
    t0 = time.time()
    stem = f"{video_path.stem}_{int(time.time())}"
    frames_dir = OUTPUTS_DIR / "annotated" / f"{stem}_frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = OUTPUTS_DIR / "uploads" / "_video_frames"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    try:
        while kept < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            if fi % frame_stride == 0:
                tmp = tmp_dir / f"{video_path.stem}_{fi:05d}.jpg"
                cv2.imwrite(str(tmp), frame)
                report = audit_image(
                    tmp,
                    save_annotated=True,
                    out_stem=f"{stem}_f{fi:05d}",
                    return_pil=True,
                )
                pil_ann = report.pop("_pil_annotated")
                # save scrubber still
                still_name = f"frame_{kept:04d}.jpg"
                still_path = frames_dir / still_name
                pil_ann.save(still_path, quality=90)
                annotated_frames_meta.append(
                    {
                        "index": kept,
                        "source_frame": fi,
                        "path": str(still_path),
                        "n_detections": report["n_detections"],
                        "shelf_share": report["shelf_share"],
                        "oos": report["oos"],
                    }
                )
                # hold this annotated frame for `frame_stride` timeline slots
                bgr = cv2.cvtColor(np.array(pil_ann.convert("RGB")), cv2.COLOR_RGB2BGR)
                hold = max(1, frame_stride)
                for _ in range(hold):
                    written_bgr.append(bgr)
                frame_reports.append(report)
                kept += 1
            fi += 1
    finally:
        cap.release()

    if not frame_reports or not written_bgr:
        raise RuntimeError("No frames audited from video")

    h, w = written_bgr[0].shape[:2]
    out_fps = max(1.0, src_fps)  # timeline roughly matches source when holding stride frames
    video_out = OUTPUTS_DIR / "annotated" / f"{stem}_ann.mp4"
    video_out.parent.mkdir(parents=True, exist_ok=True)

    writer = None
    for fourcc_name in ("avc1", "H264", "mp4v", "XVID"):
        fourcc = cv2.VideoWriter_fourcc(*fourcc_name[:4].ljust(4))
        candidate = video_out if fourcc_name != "XVID" else video_out.with_suffix(".avi")
        writer = cv2.VideoWriter(str(candidate), fourcc, out_fps, (w, h))
        if writer.isOpened():
            video_out = candidate
            break
        writer.release()
        writer = None
    if writer is None:
        raise RuntimeError("Could not open VideoWriter for annotated video")

    for fr in written_bgr:
        if fr.shape[1] != w or fr.shape[0] != h:
            fr = cv2.resize(fr, (w, h))
        writer.write(fr)
    writer.release()

    side_tot: dict[str, int] = defaultdict(int)
    for r in frame_reports:
        for k, v in r["side_counts"].items():
            side_tot[k] += int(v)
    total = max(1, sum(side_tot.values()))
    share = {
        "olympic_pct": 100.0 * side_tot.get("olympic", 0) / total,
        "competitor_pct": 100.0 * side_tot.get("competitor", 0) / total,
        "unknown_pct": 100.0 * side_tot.get("unknown", 0) / total,
    }

    return {
        "video": str(video_path),
        "frames_audited": len(frame_reports),
        "frame_stride": frame_stride,
        "n_detections": int(np.mean([r["n_detections"] for r in frame_reports])),
        "side_counts": dict(side_tot),
        "brand_counts": {},
        "sku_counts": {},
        "shelf_share": share,
        "oos": bool(np.mean([1 if r["oos"] else 0 for r in frame_reports]) >= 0.5),
        "latency_ms": (time.time() - t0) * 1000.0,
        "mean_frame_latency_ms": float(np.mean([r["latency_ms"] for r in frame_reports])),
        "annotated": frame_reports[0].get("annotated"),
        "annotated_video": str(video_out),
        "annotated_frames": annotated_frames_meta,
        "annotated_frames_dir": str(frames_dir),
        "output_fps": out_fps,
        "frames": [
            {k: v for k, v in r.items() if k not in ("detections", "_pil_annotated")}
            for r in frame_reports
        ],
        "detections": frame_reports[0].get("detections", []),
    }


def write_markdown_report(result: dict[str, Any], out_path: Path) -> Path:
    share = result.get("shelf_share", {})
    lines = [
        "# GroceryWatch Market Audit Report",
        "",
        f"- Source: `{result.get('image') or result.get('video')}`",
        f"- Detections: **{result.get('n_detections', 0)}**",
        f"- Latency: **{result.get('latency_ms', 0):.0f} ms**",
        f"- OOS flag: **{result.get('oos')}**",
        "",
        "## Shelf share",
        f"- Olympic: **{share.get('olympic_pct', 0):.1f}%**",
        f"- Competitor: **{share.get('competitor_pct', 0):.1f}%**",
        f"- Unknown: **{share.get('unknown_pct', 0):.1f}%**",
        "",
        "## Side counts",
        f"`{result.get('side_counts', {})}`",
        "",
        "## Brand counts",
        f"`{result.get('brand_counts', {})}`",
        "",
        "## SKU counts",
        f"`{result.get('sku_counts', {})}`",
        "",
    ]
    if result.get("annotated_video"):
        lines += ["## Annotated video", f"`{result['annotated_video']}`", ""]
    if result.get("annotated"):
        lines += ["## Annotated preview frame", f"`{result['annotated']}`", ""]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path
