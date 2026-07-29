# GroceryWatch data

Educational / assessment use for an Olympic Industries market-audit computer vision task.

Brand images (Olympic and competitors) and shelf photos are sourced from public web pages / retailer CDNs.

Not affiliated with Olympic Industries PLC, PRAN, or other brands.

Not for commercial redistribution of third-party brand assets.

## Layout

- `gallery/olympic/<sku>/…` — Olympic pack faces
- `gallery/competitor/<brand>/<sku>/…` — competitor + lookalike hard negatives
- `shelves/empty/` — canvases used on Kaggle for paste generation (not a shipped paste corpus)
- `shelves/stockout_eval/` — OOS evaluation (never paste onto these)
- `shelves/filled_eval/` — **preferred real-world smoke tests** for the app
- `manifests/` — CSV indexes

Paste JPGs lived only on Kaggle working storage — **not** in this repo.

**How to test the app:** use `filled_eval/`, `stockout_eval/`, and your own store photos/video. See root `README.md` for the paste-up justification and HF `samples/demo_shelf.mp4`.

Production model weights are **not** stored here — download via `scripts/download_artifacts.py`.
