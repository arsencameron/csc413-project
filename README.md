# csc413-project

Predicting mid-price movements from limit order book data: DeepLOB (CNN + LSTM) versus the same CNN with a Transformer encoder, on FI-2010.

## Setup

Python 3.10 to 3.12. On an Intel Mac use 3.12 or lower, since PyTorch has no newer Intel macOS builds.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Colab, skip the venv and run `pip install -r requirements.txt` only if an import fails.

## Layout

```
lob/        code: data loading, models, training, metrics
data/       FI-2010 files (not in git, download separately)
results/    one row per finished run, plus figures
```

## Data

Download the FI-2010 `NoAuction` files and put them in `data/`. They are not committed.

## Conventions

Decide these once and record them here before training anything.

- Label definition: TBD (dataset labels, or recomputed)
- Normalization: TBD (z-score or decimal precision)
- Context lengths `T` to sweep: TBD (default 100)
- Horizons `k`: 10, 20, 30, 50, 100
- Split: days 1-7 train/validation (80/20), days 8-10 test. Never tune on test.
- Primary metric: macro-F1

Both sequence models train through the same script with the same settings. Only the sequence component differs.
