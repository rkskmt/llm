# Data files, run artifacts and frozen cells

Course-specific additions:

- **Committed data**: `data/chimei.csv` (municipality-name readings) and `data/neko.txt` (cleaned 吾輩は猫である) are the two course corpora. `data/followers.csv` (how many accounts have each follower count, aggregated from SNAP's Higgs Twitter follow graph) feeds the power-law figure in `scaling-appendix.qmd`. Regeneration scripts are in `tools/`; do not edit the CSVs by hand.
- Heavier artifacts (training logs, checkpoints, generated samples) used by decks are committed under `data/runs/` as small CSV/TXT — decks load them in hidden cells and show the real training code in `code-fold` blocks (mnist-project pattern).
- Frozen cells (rendering never trains or samples), seeds, and the limit on displayed figures: [tools/README.md](../tools/README.md)
