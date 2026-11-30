# csc413-project

Predicting mid-price movements from limit order book data: DeepLOB (CNN + LSTM) versus the same CNN with a Transformer encoder, on FI-2010.

## Setup

Python 3.10 to 3.12. On an Intel Mac use 3.12 or lower, since PyTorch has no newer Intel macOS builds.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Layout

```
data/fi2010.npz          the cleaned dataset
data/fi2010_raw.zip      the original FI-2010 files, only needed to rerun the notebook
notebooks/explore.ipynb  how the dataset was built and why
lob/data.py              make_loaders(T, k)
lob/models.py            the models
lob/train.py             training loop, metrics, results log
```

## Data

```python
from lob.data import make_loaders
train, val, test = make_loaders(T=100, k=10)   # batches of x (batch, T, 40) and y (batch,)
```

- Labels: the ones supplied with FI-2010, as 0 = down, 1 = stationary, 2 = up.
- Horizons `k`: 10, 20, 30, 50, 100.
- Split: by time inside each stock. First 80% of days 1-7 is train, last 20% is validation, days 8-10 are test. Never tune on test.
- Normalization: each stock is z-scored with statistics from its own training rows.
- Windows never cross a stock, a test day or a split.

## Training

Run from the repository root:

```bash
python -m lob.train --model linear --T 100 --k 10 --epochs 5
python -m lob.train --model deeplob --T 100 --k 10 --epochs 40 --batch-size 64 --lr 1e-3 --seed 42 --device cuda
```

Each run keeps the epoch with the best validation macro-F1, scores it once on test, saves the weights under `checkpoints/`, and appends one line to `results/runs.jsonl`. Use `--device cuda` on Colab. See `python -m lob.train --help` for all options.

To add a model, define it in `lob/models.py` and add it to `MODELS`. It takes `(batch, T, 40)` and returns `(batch, 3)` logits.
