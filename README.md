# GroceryWatch

End-to-end **market-audit computer vision** for retail shelf images and video: detect facings → identify Olympic vs competitor vs unknown (SKU when confident) → inventory signals (counts, shelf-share, stock-outs, placement) → annotated media + JSON/markdown reports via a FastAPI UI.

Built for the Olympic Industries PLC AI/ML technical assessment (educational / non-commercial use of brand imagery).

---

## Demo walkthrough

**[▶ Watch `demo.mp4`](./demo.mp4)** — live app walkthrough (image + video audit, metrics, annotated output, report).

> **Recording note:** Captured with Xbox Game Bar. The Game Bar overlay can clip window edges/borders/styles, and its capture UI does not show the browser download wizard even when **Download annotated video** works in the real app. The demo itself is solid for the end-to-end flow.

---

## Why this system

Olympic needs shelf audits that answer: *what is on the shelf, whose brands dominate, what is missing, and can a non-ML operator run it?*

GroceryWatch ships as a **reproducible stack**:

| Layer | What we deliver |
|---|---|
| **Weights & config** | Public Hugging Face artifacts (detector + CLIP + gallery index + thresholds) |
| **Training evidence** | `training_scripts/` — investigation notebooks (`i1`–`i3`) that drove decisions + production `train.ipynb` |
| **Runtime** | FastAPI UI/API, SQLite audit history, Docker, CI/CD |
| **How to evaluate** | Prefer **real-world shelves** (incl. `data/shelves/filled_eval/`) — not a missing bulk paste dataset |

Synthetic paste-ups were used **during training/eval on Kaggle** to close the pack-face → shelf-crop domain gap and to generate the demo shelf clip. Proof lives in the **notebook code** and in **`artifacts/samples/demo_shelf.mp4`** after weight download — we intentionally **do not** ship paste images or an empty `data/synthetic/` placeholder. Assessors should stress-test with **real shelves** (and their own store photos).

**Production weights:** https://huggingface.co/sakibalfahim/grocerywatch-artifacts

| Artifact | Role |
|---|---|
| `detector/best.pt` | YOLOv8l single-class shelf-product detector (`imgsz=800`) |
| `clip/openclip_vitl14_ft.pt` | Fine-tuned OpenCLIP ViT-L-14 backbone |
| `clip/gallery_emb.npy` + `gallery_meta.csv` | Multi-prototype gallery index |
| `clip/match_thresholds.json` | Locked match thresholds + gate metrics |
| `config/locked_stack.json` | Locked train/infer recipe |
| `samples/` | Summary JSON, annotated examples, `demo_shelf.mp4` |

---

## Architecture

```text
shelf image | video frames | batch ZIP
  → YOLOv8l product boxes (imgsz 800)
  → crop → OpenCLIP ViT-L-14 (fine-tuned)
       member-max · hierarchical side→brand→SKU · square-pad · flat rescue
  → olympic | competitor | unknown (+ sku / size / type when matched)
  → counts, shelf-share %, OOS (count + shelf-gap), row placement
  → annotated image/video + markdown/JSON + SQLite history
```

Brand identity comes from Stage-2 pack-face matching — not a separate logo detector.

---

## Held metrics (production)

### Stage-1 detection (official dense-shelf **val** split, 584 images)

| Metric | Value |
|---|---|
| **mAP50** | **0.915** |
| **mAP50-95** | **0.582** |
| Precision / Recall (val summary) | ~0.92 / ~0.88 |
| Recipe | YOLOv8l · `imgsz=800` · batch 4 · AMP · **density-stratified 50%** train (~4092) · full val · 50 epochs · `device=0` · `workers=0` |

### Stage-2 identification (after OpenCLIP fine-tune + gate)

From the production gate (`gate_ok True`, `e0_prefer True`):

| Split | SKU | Side | Lookalike → Olympic | Notes |
|---|---:|---:|---:|---|
| Gallery holdout | **0.7907** | **0.9767** | **0** | FT checkpoint gate |
| E0 paste crops | **0.8276** | **0.9310** | **0** (`la_oly=0`, `la=6` lookalike crops present) | Domain-gap crops |

After threshold harden (shipped `match_thresholds.json`: `t_best=0.18`, `t_margin=0.01`):

| Check | Result |
|---|---|
| Holdout SKU / side | ~0.767 / ~0.953 |
| Full-paste known SKU / side | ~0.802 / ~0.872 (`la_oly=0`) |
| Mean unknown % on full paste | **~1.12%** |
| Hard-neg Energy → Olympic false | **0** |
| Stock-out eval (5 images) | all flagged OOS |

### Runtime (Tesla T4 reference)

- ~**1.2 s / image** end-to-end
- Video: stride-sampled frames, ~**1.4 s / frame**

CPU works; expect slower inference.

---

## How we chose the training recipe

Investigation notebooks live under `training_scripts/investigations/`. Production train is `training_scripts/train.ipynb`. Numbers below are from those notebook outputs.

### Detector selection (short probes → long train)

**i1** used **random-stem** train subsets (seeded fraction of image stems). **i2** rebuilt subsets with **density stratification** (quartile bins on boxes/image) and also probed YOLO11.

#### i1 — random-stem probes (2-epoch selection)

| Run | Model | imgsz | Train % | mAP50 | mAP50-95 |
|---|---|---:|---:|---:|---:|
| s1_m_640_t25 | v8m | 640 | 25 | 0.832 | 0.486 |
| s1_l_640_t25 | v8l | 640 | 25 | 0.838 | 0.501 |
| s1_x_640_t25 | v8x | 640 | 25 | 0.817 | 0.482 |
| s2_l_800_t25 | v8l | 800 | 25 | 0.855 | 0.513 |
| s2_m_800_t25 | v8m | 800 | 25 | 0.841 | 0.500 |
| **s3_l_800_t50** | **v8l** | **800** | **50** | **0.87653** | **0.53654** |
| s4_l_800_t100 | v8l | 800 | 100 | 0.723 | 0.400 |

**i1 lock:** YOLOv8l @ 800 @ 50% (random-stem).

#### i2 — density-stratified probes (excerpt of leaderboard)

| Run | Model | imgsz | Train % | Subset | mAP50 | mAP50-95 |
|---|---|---:|---:|---|---:|---:|
| **s3_v8x_800_s50** | **v8x** | **800** | **50** | density_strat | **0.87651** | **0.53489** |
| s2_v8x_800_s25 | v8x | 800 | 25 | density_strat | 0.861 | 0.520 |
| s3_v11x_800_s50 | v11x | 800 | 50 | density_strat | 0.863 | 0.517 |
| s2_v8m_800_s25 | v8m | 800 | 25 | density_strat | 0.842 | 0.504 |
| s2_v8l_800_s25 | v8l | 800 | 25 | density_strat | 0.839 | 0.504 |

### Decision (what went into `train.ipynb`)

| Criterion | Evidence | Choice |
|---|---|---|
| **Model size** | i2’s best **v8x** mAP50 (**0.87651**) ≈ i1’s best **v8l** (**0.87653**) | Keep **YOLOv8l** (same accuracy, lower VRAM / higher batch) |
| **Subset policy** | Density-strat keeps shelf-density quartiles balanced; random-stem does not | Use **density-stratified 50%** (~4092 images) |
| **imgsz** | 800 beat 640 across probes | **800** |
| **Family** | YOLO11 did not beat YOLOv8 at equal budget | Stay on **YOLOv8** |
| **100% train short probe** | Collapsed on 1-epoch probe | Do **not** force full train for selection; long train uses locked 50% |

```text
                    random-stem 50%     density-strat 50%
YOLOv8l @800   →    mAP50 0.87653   →   (adopted subset policy from i2)
YOLOv8x @800   →         —          →   mAP50 0.87651  (no meaningful gain)
```

**Production long train** (`train.ipynb`): YOLOv8l + density-strat 50% + imgsz 800 + batch 4 + AMP + `workers=0` → **mAP50 0.915 / mAP50-95 0.582**.

### Stage-2 path (CLIP)

1. Frozen OpenCLIP ViT-L-14 — holdout OK-ish, **E0 SKU weak** (~0.55) → gate soft-fail on domain gap.
2. Fine-tune last visual blocks + CE on gallery-train + E0 crops → **GATE** metrics above.
3. Harden thresholds on paste crops while keeping **lookalike → Olympic = 0**.

---

## Constraints (everything that shaped the stack)

| Constraint | Impact |
|---|---|
| **$0 budget** | Kaggle free GPU + public HF hosting; no paid cloud train |
| **Kaggle session wall** | ~12h hard stop; treat ~10h as safe; checkpoint/`save_period`; resume from `last.pt` |
| **Kaggle `/kaggle/working` ~20 GiB** | Artifacts trimmed; mid-session download of weights before risky cells |
| **GPU: T4 x2 available, we use one** | `CUDA_VISIBLE_DEVICES=0` / `device=0` only — dual-GPU sharing was not worth the risk |
| **VRAM / OOM** | Batch probe per (model, imgsz); OOM fallback batch 2; long train locked batch **4** for v8l@800 |
| **`workers` vs speed** | `workers=2/4` would feed the GPU faster and cut wall time. We trained with **`workers=0`** because dataloader workers raised **OOM / instability fear** on the same T4 during long runs. Inference defaults to `YOLO_WORKERS=2` locally where memory headroom allows |
| **No test-set fitting** | Dense-shelf **test** never used for training or selection reporting |
| **Brand / lookalike risk** | Hard-negative Energy shelf must not flip to Olympic |
| **Stock-out eval purity** | `stockout_eval` images are **never** paste canvases |
| **Internet on Kaggle** | Required only for first weight pulls (YOLO/OpenCLIP) |
| **Local machine = CPU** | App must run without NVIDIA; CUDA when present |
| **Assessment ship surface** | No internal handoff/plans; no paste dump / no empty `data/synthetic/`; weights via HF |

---

## Synthetic paste-ups (what we did — and what we ship)

**Did (on Kaggle, in notebooks):**

- **E0 mini-paste** — small set of empty-shelf canvases + pack faces → domain-gap crops for ID gates (`training_scripts/investigations/*`, `train.ipynb`).
- **Full paste** — 20 empty canvases → paste shelves + GT crops for threshold harden + demo video synthesis (`full_paste_images 20`, `gt_crops 203` in production pipeline cell).
- **Demo shelf MP4** — synthesized from paste/filled frames → shipped under HF `samples/demo_shelf.mp4`.

**Do not ship:** a git dump of every paste JPG. Reviewers should run the app on **real shelves**:

- `data/shelves/filled_eval/olympic_positive/`
- `data/shelves/filled_eval/mixed/`
- `data/shelves/filled_eval/competitor_only/`
- `data/shelves/filled_eval/hard_negative/`
- `data/shelves/stockout_eval/` (OOS behaviour)
- Plus **your own** store photos / video

That is the honest production test.

---

## Quick start

### Requirements

- Python **3.11+** (3.12 recommended)
- ~**3 GB** disk for weights
- GPU optional (`DEVICE=cuda` if NVIDIA + CUDA PyTorch)

### Setup

```bash
cd GroceryWatch
python -m venv .venv

# Windows PowerShell
.\.venv\Scripts\Activate.ps1

# Linux / macOS
# source .venv/bin/activate

pip install -r requirements.txt
copy .env.example .env   # Linux/macOS: cp .env.example .env
python scripts/download_artifacts.py
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Open **http://127.0.0.1:8000** · API docs **http://127.0.0.1:8000/docs**

Smoke inputs: `data/shelves/filled_eval/**` and `artifacts/samples/demo_shelf.mp4`.

### Docker

```bash
docker compose up --build
```

First start downloads HF weights into a volume. App: **http://127.0.0.1:8000**

Published images (after CD): `ghcr.io/<org>/<repo>:latest` (see **CI/CD** below).

---

## API

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Liveness + `artifacts_ready` |
| `POST` | `/api/audit/image` | Multipart image → audit JSON |
| `POST` | `/api/audit/video` | Multipart video → aggregated audit + annotated MP4 + frame scrubber assets |
| `POST` | `/api/audit/batch` | ZIP of images → per-image + aggregate |
| `GET` | `/api/audits` | Recent audits |
| `GET` | `/api/audits/{id}` | Full audit record |
| `GET` | `/audits/{id}` | HTML result page |

Upload UI posts to the same audit endpoints and redirects to `/audits/{id}`.

---

## Database

- Engine: **SQLite** at `APP_DATA_DIR/audits.db` (default `./app_data/audits.db`)
- Table `audits`: source metadata, detection count, Olympic/competitor/unknown %, OOS flag, latency, full `result_json`, annotated path, markdown report path
- Init on app lifespan (`app/db.py`)
- Fine for single-node demos; move to Postgres behind a queue for multi-worker production

---

## CI/CD (GitHub Actions)

| Workflow | Trigger | What it does |
|---|---|---|
| **`.github/workflows/ci.yml`** | PR + push to `main`/`master` | **Ruff** lint/format · **Pytest** on Python **3.11 + 3.12** (CPU torch) · **Docker build** (Buildx + GHA cache, no push) |
| **`.github/workflows/cd.yml`** | Push to `main`/`master`, tags `v*`, or manual | Re-runs lint+test gate · builds & **pushes** multi-tag image to **GHCR** · **attest-build-provenance** for supply-chain attestations |

Local parity:

```bash
pip install -r requirements-dev.txt
ruff check app scripts tests
ruff format --check app scripts tests
pytest -q
```

---

## Configuration

See `.env.example`:

| Variable | Meaning |
|---|---|
| `HF_REPO` | Hugging Face model repo for weights |
| `ARTIFACTS_DIR` / `OUTPUTS_DIR` / `APP_DATA_DIR` | Local paths |
| `DATABASE_URL` | SQLite URL |
| `DEVICE` | `cuda` or `cpu` |
| `YOLO_IMGSZ` / `YOLO_CONF` / `YOLO_IOU` | Detector infer knobs |
| `YOLO_WORKERS` | Ultralytics dataloader workers at **infer** (prefer `2+`; train used `0` under OOM fear) |

---

## Repository layout

```text
GroceryWatch/
  demo.mp4                 # App walkthrough (see top)
  app/                     # FastAPI + Jinja UI + SQLite + pipeline
  scripts/
    download_artifacts.py  # Pull HF weights into ./artifacts
  training_scripts/
    train.ipynb            # Production Kaggle train/eval pipeline
    investigations/        # i1–i3 decision notebooks (metrics inside)
  data/
    gallery/               # Pack-face references for ID
    shelves/filled_eval/   # Real shelves for testing
    shelves/stockout_eval/ # OOS checks (never used as paste canvases)
    shelves/empty/         # Canvases used on Kaggle for paste (not a paste dump)
  artifacts/               # Downloaded weights (gitignored)
  outputs/                 # Runtime uploads/annotations (gitignored)
  tests/                   # Pytest + ship-surface guards
  .github/workflows/       # CI + CD
  Dockerfile
  docker-compose.yml
  requirements.txt
  requirements-dev.txt
  README.md
```

---

## Deployment notes

- Stateless API workers + shared object store for outputs; SQLite → Postgres when scaling out
- GPU workers for detect/identify; queue video/batch jobs
- No auth in this assessment build — do **not** expose publicly without an auth layer
- Validate upload types/sizes; keep secrets out of git (`.env` gitignored)
- Pin HF revision in production; refresh gallery embeddings when SKUs change

---

## Data & license

Curated Olympic / competitor pack shots and shelf photos under `data/` are for assessment / educational indexing and demos. Not affiliated with Olympic Industries PLC or competitor brands. Third-party brand imagery and external training corpora remain under their respective terms — do not redistribute commercially.

Code in this repository is provided for the technical assessment and further engineering.
