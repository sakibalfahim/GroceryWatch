# GroceryWatch data

Educational and non-commercial assessment use for an Olympic Industries market-audit computer vision task.

Brand images (Olympic and competitors) and shelf photos were **hand-collected** from public web pages / retailer CDNs (hundreds of URLs screened — see root README **[Dataset craftsmanship](https://github.com/sakibalfahim/GroceryWatch#dataset-craftsmanship)**).

I am ***NOT*** affiliated with Olympic Industries PLC, PRAN, or other brands.

Not for commercial redistribution of third-party brand assets.

## Layout

- `gallery/olympic/<sku>/…` — Olympic pack faces
- `gallery/competitor/<brand>/<sku>/…` — competitor + lookalike hard negatives
- `shelves/empty/` — canvases used on Kaggle for paste generation (not a shipped paste corpus)
- `shelves/stockout_eval/` — OOS evaluation (never paste onto these)
- `shelves/filled_eval/` — **preferred real-world smoke tests** for the app
- `manifests/` — CSV indexes synced from disk

Paste JPGs lived only on Kaggle working storage — **not** in this repo.

**How to test the app:** use `filled_eval/`, `stockout_eval/`, and your own real-world-store photos/videos, if any.

**Weights** live on Hugging Face — `python scripts/download_artifacts.py` ([see root README](https://github.com/sakibalfahim/GroceryWatch#production-weights--artifacts)).
