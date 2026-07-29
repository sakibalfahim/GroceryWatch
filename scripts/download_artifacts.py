"""Download production weights/config from Hugging Face."""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from huggingface_hub import snapshot_download

from app.config import ARTIFACTS_DIR, HF_REPO, ensure_dirs

REQUIRED = [
    "detector/best.pt",
    "clip/openclip_vitl14_ft.pt",
    "clip/gallery_emb.npy",
    "clip/gallery_meta.csv",
    "clip/match_thresholds.json",
]


def download_artifacts(repo_id: str | None = None, revision: str | None = None) -> Path:
    ensure_dirs()
    repo = repo_id or HF_REPO
    cache_dir = ARTIFACTS_DIR / ".hf_cache"
    local = snapshot_download(
        repo_id=repo,
        repo_type="model",
        local_dir=str(ARTIFACTS_DIR / "_snapshot"),
        cache_dir=str(cache_dir),
        revision=revision,
        allow_patterns=[
            "detector/*",
            "clip/*",
            "config/*",
            "samples/**",
            "README.md",
        ],
    )
    snap = Path(local)
    # Flatten into artifacts/{detector,clip,config,samples}
    for rel in REQUIRED:
        src = snap / rel
        if not src.exists():
            raise FileNotFoundError(f"Missing required artifact in HF repo: {rel}")
        dest = ARTIFACTS_DIR / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest)

    for extra in ("config/locked_stack.json", "config/prod_paths.json"):
        src = snap / extra
        if src.exists():
            dest = ARTIFACTS_DIR / extra
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dest)

    samples = snap / "samples"
    if samples.exists():
        dest_samples = ARTIFACTS_DIR / "samples"
        if dest_samples.exists():
            shutil.rmtree(dest_samples)
        shutil.copytree(samples, dest_samples)

    print(f"Artifacts ready under: {ARTIFACTS_DIR}")
    for rel in REQUIRED:
        p = ARTIFACTS_DIR / rel
        print(f"  OK {rel} ({p.stat().st_size / 1e6:.1f} MB)")
    return ARTIFACTS_DIR


def main() -> None:
    parser = argparse.ArgumentParser(description="Download GroceryWatch HF artifacts")
    parser.add_argument("--repo", default=None, help="HF model repo id")
    parser.add_argument("--revision", default=None, help="HF revision/branch/tag")
    args = parser.parse_args()
    download_artifacts(repo_id=args.repo, revision=args.revision)


if __name__ == "__main__":
    main()
