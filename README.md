# csc413-project

Predicting mid-price movements from limit order book data: DeepLOB (CNN + LSTM) versus the same CNN with a Transformer encoder, on FI-2010.

## Setup

Run the commands below from the repository root (the directory containing `lob/`, `data/`, and `requirements.txt`).

Python 3.10 to 3.12. On an Intel Mac use 3.12 or lower, since PyTorch has no newer Intel macOS builds.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

If `.venv` already exists, just run `source .venv/bin/activate` in each new terminal before running the commands below.

On Colab, skip the venv and run `pip install -r requirements.txt` only if an import fails.

## Layout

```
lob/        code: data loading, models, training, metrics
data/       exported fi2010.npz; original text files are not committed
notebooks/  exploratory analysis and dataset export
checkpoints/ saved model weights and preprocessing metadata (generated, ignored by git)
results/    one row per finished run, plus figures
tests/      optional development checks; not used during normal training
```

`lob/` is the main implementation. `python -m lob.train` runs its training entry point:

| Module | Purpose |
|---|---|
| `lob/train.py` | Command-line entry point, training, validation, checkpoint selection, and test evaluation |
| `lob/data.py` | FI-2010 loading, per-stock normalization, and window construction |
| `lob/models.py` | Model definitions and model selection; currently the last-snapshot linear classifier |
| `lob/metrics.py` | Macro-F1, accuracy, per-class precision/recall, and confusion matrix |
| `lob/run_logging.py` | Appends one JSONL record per completed run |
| `lob/stub_data.py` | Reproducible synthetic data for checking the pipeline |

## Data

`data/fi2010.npz` is the export from `notebooks/explore.ipynb` and is included in the repository. It contains named columns for stock, day group, split, the 40 order-book features, and labels for all five horizons. The original `NoAuction_DecPre` text files are only needed to rerun the notebook's export.

The loader preserves the notebook's split assignments and stock IDs. It z-scores each feature separately per stock using only that stock's training snapshots, then applies those same statistics to validation and test. Constant training features use a scale of 1. Fitted means/scales and source metadata are saved in checkpoints and run results.

## Conventions

- Labels: supplied dataset labels, already remapped by the notebook to `0=down`, `1=stationary`, `2=up`. Targets use the last snapshot in each window.
- Normalization: decimal-precision inputs followed by per-stock, per-feature training-only z-score (`ddof=0`).
- Context lengths `T` to sweep: TBD (default 100)
- Horizons `k`: 10, 20, 30, 50, 100
- Split: the notebook's first 80% / last 20% of snapshots within each stock's days 1-7 series; days 8-10 are test. Never tune on test.
- Windows: stride 1, confined to contiguous stock/split/day-group segments; generated lazily rather than materialized.
- Primary metric: macro-F1

DeepLOB and CNN-Transformer are intended to train through this same script with the same settings once implemented.

The archive represents days 1-7 as a single `"1-7"` group, so windows can cross individual day boundaries inside that group. Test-day boundaries are available and respected. Supplied labels are preserved without purging future-label overlap at split boundaries. Stock IDs come from the notebook's manually specified cuts. These are limitations of this protocol, not guarantees of a strict whole-day or fully purged split.

## Training

Only the last-snapshot `linear` model is implemented so far. It accepts a window but uses only its last snapshot's 40 features.

### Train on FI-2010

Use the included dataset:

```bash
python -m lob.train \
  --source fi2010 \
  --data-path data/fi2010.npz \
  --model linear \
  --T 100 \
  --k 10 \
  --epochs 2 \
  --batch-size 256 \
  --device cpu
```

The loader prints the number of windows and the dataset limitations before training. With this archive and `T=100`, there are 203,307 training windows, 50,453 validation windows, and 138,102 test windows.

### Check the pipeline with synthetic data

This does not read FI-2010:

```bash
python -m lob.train \
  --source stub \
  --model linear \
  --T 100 \
  --k 10 \
  --epochs 2 \
  --device cpu
```

The stub generates 256 training, 96 validation, and 96 test examples with random features and shuffled, approximately balanced labels. `k` is validated but does not define a forecasting target for the stub. Synthetic scores only check the pipeline and are not forecasting results.

### Command-line options

| Option | Meaning | Default |
|---|---|---|
| `--source` | `fi2010` for real data or `stub` for synthetic data | Required |
| `--data-path` | Exported `.npz` file; used only for `fi2010` | `data/fi2010.npz` |
| `--model` | Model name; currently only `linear` | `linear` |
| `--T` | Number of snapshots per input window | `100` |
| `--k` | Label horizon: `10`, `20`, `30`, `50`, or `100` | `10` |
| `--epochs` | Complete passes through the training set | `5` |
| `--batch-size` | Maximum number of windows per batch | `64` |
| `--lr` | Adam learning rate | `0.001` |
| `--seed` | Random seed for initialization and sampling | `42` |
| `--device` | `cpu`, `cuda`, or `mps`; the selected device must be available | `cpu` |
| `--checkpoint-dir` | Parent directory for per-run checkpoints | `checkpoints` |
| `--results-file` | Append-only JSONL results file | `results/runs.jsonl` |

Use `--device cuda` on a CUDA-enabled Colab runtime. After opening the project directory in Colab, prefix the training command with `!python` instead of `python`; do not activate the local `.venv`. Use `--device mps` on a Mac with available PyTorch MPS support, or keep `cpu`.

Show all options with:

```bash
python -m lob.train --help
```

### What a run does

1. Loads the data and constructs batches of inputs `[B, T, 40]` and integer labels `[B]`.
2. Trains the selected model with Adam and cross-entropy on raw `[B, 3]` logits.
3. Evaluates the entire validation set after each epoch, without updating weights.
4. Saves a checkpoint whenever validation macro-F1 improves. Ties keep the earlier checkpoint.
5. Reloads the best checkpoint and evaluates the test set once.
6. Appends the completed run to the results file.

The best epoch need not be the last epoch, and lower training or validation loss does not override macro-F1 checkpoint selection. Test scores never select the checkpoint.

## Outputs

Each run prints epoch losses, validation macro-F1, the selected epoch, test macro-F1, and output paths.

- `checkpoints/<run_id>/best.pt`: model/optimizer states, selected epoch, configuration, validation metrics, and data metadata. For FI-2010, this includes each stock's training-fitted normalization statistics and the feature order.
- `results/runs.jsonl`: one JSON object per completed run, including its configuration, seed, split sizes, best epoch, validation/test metrics, checkpoint path, package versions, and Git metadata.

Metrics include macro-F1, accuracy, per-class precision/recall, and a confusion matrix. Per-class entries are ordered down, stationary, up; confusion-matrix rows are true classes and columns are predicted classes.

Each invocation starts a new training run; it does not resume an earlier checkpoint. Existing result rows are preserved. The results file is single-writer, so concurrent runs should use separate `--results-file` paths.

To inspect the latest completed run, execute this Python code in a notebook or Python session from the repository root:

```python
import json
from pathlib import Path

latest = json.loads(Path("results/runs.jsonl").read_text().splitlines()[-1])
print(json.dumps(latest, indent=2))
```

Colab runtime storage is temporary; download the checkpoint and results or save them to mounted Drive before the runtime ends.

## Tests

These are optional development checks. Normal training does not import or run the `tests/` folder.

```bash
python -m unittest discover -s tests -v
```
