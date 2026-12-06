# Predicting mid-price movements from limit order book data

CSC413 course project.

## Introduction

We build two deep learning models that read a window of limit order book snapshots and classify the next mid-price move as down, stationary or up.

- **DeepLOB** (Zhang, Zohren and Roberts, 2019): a convolutional and Inception front end followed by an LSTM. This is the published model we reproduce.
- **CNN + Transformer**: the same front end, with the LSTM replaced by a Transformer encoder.

The question is whether self-attention uses the window better than the LSTM, and whether that depends on the window length T. On FI-2010 the answer is no: the two models score the same, and a longer window helps neither much.

## Model

![Architecture of both models](results/figures/architecture.png)

Every convolution is followed by a LeakyReLU (slope 0.01) and batch normalization. Both models take a `(batch, T, 40)` window and return `(batch, 3)` logits; they differ only in what reads the sequence that the front end produces.

### Parameters

| Part | DeepLOB | CNN + Transformer | Where they come from |
|---|---|---|---|
| Convolution block 1 | 8,544 | 8,544 | one 1x2 and two 4x1 convolutions, 32 filters, plus batch norm |
| Convolution block 2 | 10,528 | 10,528 | the same, with 32 input channels |
| Convolution block 3 | 18,720 | 18,720 | one 1x10 and two 4x1 convolutions, 32 filters |
| Inception module | 39,872 | 39,872 | three branches of 64 filters |
| LSTM, 64 units | 66,048 | | 4 gates x (192 inputs + 64 hidden + 2 biases) x 64 |
| Projection 192 to 64 | | 12,352 | one linear layer |
| Position table | | 32,768 | a learned 64-vector for each of 512 positions |
| Transformer encoder | | 67,072 | 2 layers of 4-head attention and a 128-wide feed-forward layer |
| Linear classifier | 195 | 195 | 64 x 3 weights + 3 biases |
| **Total** | **143,907** | **190,051** | |

### Two test examples

DeepLOB at T=100, k=10, on two windows from the test set. The grey band is what happened after the window, which the model never sees.

![One correct and one wrong prediction](results/figures/examples.png)

- **Correct:** the price had been climbing back for 50 snapshots and stalled; the model predicts down, and the price falls.
- **Wrong:** the book did not move for 100 snapshots, so the model predicts stationary with full confidence, and the price then jumps. Nothing in the window announces the jump. This is the typical failure: at k=10 the models call about 37% of real moves stationary.

These are the most confident correct move and the most confident mistake, picked by `python -m lob.examples`.

## Data

### Source

FI-2010 (Ntakaris et al., 2018): limit order books of 5 stocks on Nasdaq Nordic over 10 trading days in June 2010, 394,337 snapshots, one per 10 order book events. We use the decimal-precision, no-auction files as distributed with the DeepLOB authors' code. The data is not stored in this repository; `python -m lob.build_data` downloads it.

### Summary statistics

Each snapshot has 149 values. We use the first 40 (10 price levels of ask price, ask volume, bid price, bid volume) and the 5 labels shipped with the dataset, one per horizon k in {10, 20, 30, 50, 100}.

| Split | Snapshots | Windows at T=100 |
|---|---|---|
| Train | 203,802 | 203,307 |
| Validation | 50,948 | 50,453 |
| Test | 139,587 | 138,102 |

Class balance, in percent of snapshots:

| k | Split | Down | Stationary | Up |
|---|---|---|---|---|
| 10 | Train | 19.4 | 61.2 | 19.4 |
| 10 | Validation | 21.0 | 57.9 | 21.1 |
| 10 | Test | 14.2 | 70.7 | 15.2 |
| 100 | Train | 39.7 | 19.8 | 40.5 |
| 100 | Validation | 41.1 | 17.9 | 41.0 |
| 100 | Test | 31.2 | 34.4 | 34.4 |

The test days are quieter than the training days: the stationary class is larger at every horizon. `notebooks/explore.ipynb` (also exported as `notebooks/explore.pdf`) shows how the files are laid out and how these numbers were obtained.

### Transformations

- The files hold 5 stocks back to back with no marker. We cut them at the 4 rows where the mid-price jumps between stocks.
- Labels are used as shipped and recoded to 0 = down, 1 = stationary, 2 = up.
- Each stock's 40 features are z-scored with the mean and standard deviation of that stock's own training rows.
- A training example is a window of T consecutive snapshots with the label of the last one. Windows never cross a stock, a test day or a split.
- No augmentation.

### Split

The split is by time inside each stock, because neighbouring snapshots are almost identical and a random split would leak. The first 80% of each stock's days 1 to 7 is train, the last 20% is validation, and days 8 to 10 are test. The test set is scored once per run, on the epoch chosen by validation.

## Training

### Training curve

DeepLOB and CNN + Transformer at T=100, k=10, learning rate 0.001.

![Training curves](results/figures/training_curves.png)

Both models overfit within a few epochs: validation loss bottoms out near epoch 10 and then rises while training loss keeps falling. Each run keeps the weights of the epoch with the best validation macro-F1 (the stars).

### Hyperparameter tuning

- Fixed for every run: Adam with default settings, batch size 64, 50 epochs, cross-entropy loss, seed 42. Batch size and optimizer follow the DeepLOB authors' code.
- Tuned: the learning rate, over {0.00003, 0.0001, 0.0003, 0.001}, for each model at T=100 and k=10, chosen by validation macro-F1. Both models chose 0.001, which is the highest value tried.
- Not tuned: the Transformer's size (2 layers, width 64, 4 heads, dropout 0.1), which was set to match the LSTM's parameter count.

| Learning rate | DeepLOB validation macro-F1 | CNN + Transformer validation macro-F1 |
|---|---|---|
| 0.00003 | 0.681 | 0.669 |
| 0.0001 | 0.693 | 0.694 |
| 0.0003 | 0.710 | 0.710 |
| 0.001 | 0.721 | 0.719 |

![Learning-rate sweep](results/figures/lr_sweep.png)

## Results

### Metric

The primary metric is macro-F1 on the test set: the F1 score of each class, averaged with equal weight. Accuracy is misleading here because of the class imbalance: always predicting stationary scores 70.8% accuracy at k=10 while being useless, and only 0.276 macro-F1.

### Quantitative results

Test macro-F1, with accuracy in brackets:

| k | T | DeepLOB | CNN + Transformer |
|---|---|---|---|
| 10 | 50 | 0.733 (83.8%) | 0.728 (83.2%) |
| 10 | 100 | 0.735 (83.9%) | 0.737 (84.0%) |
| 10 | 200 | 0.734 (83.8%) | 0.734 (83.8%) |
| 100 | 50 | 0.796 (79.7%) | 0.783 (78.3%) |
| 100 | 100 | 0.798 (79.9%) | 0.787 (78.9%) |
| 100 | 200 | 0.798 (79.9%) | 0.793 (79.5%) |

Baselines at T=100:

| k | Majority class | Linear on the last snapshot |
|---|---|---|
| 10 | 0.276 (70.8%) | 0.278 (70.8%) |
| 100 | 0.170 (34.2%) | 0.312 (38.4%) |

![Test macro-F1 against window length](results/figures/f1_vs_T.png)

The y-axes are zoomed to a range of 0.024, so small gaps look large.

- The two models are tied at k=10: the gap is at most 0.005 at every window length.
- DeepLOB is ahead by 0.005 to 0.013 at k=100.
- Window length barely matters for DeepLOB. The Transformer improves a little with longer windows at k=100 (0.783, 0.787, 0.793).
- All runs use one seed, so gaps of this size cannot be called real.

The full tables are in `results/figures/results.md`, and a 5-page summary is in `results/summary.pdf`.

### Qualitative results

![Test confusion matrices](results/figures/confusion.png)

At k=10 both models find 95% of the stationary windows but only 56 to 58% of the up and down moves; most of the missed moves are predicted stationary. At k=100 the three classes are recognized about equally well (71 to 85%). The two examples above show one case of each kind.

### Did the method perform reasonably?

Yes, for the task as posed.

- A linear classifier on the current snapshot does no better than always predicting the majority class (0.278 against 0.276 at k=10), so the signal is not in the latest book alone. Both deep models reach 0.73, so they extract real structure from the window.
- Our DeepLOB reproduces the published result. Zhang et al. report 84.47% accuracy and 83.40% weighted F1 at k=10 on the same training and test days; ours scores 83.94% and 82.99%, within half a point, despite a different normalization (per-stock z-score), a validation split carved from the training days, and model selection on macro-F1.
- The Transformer did not beat the LSTM. Our reading is that the convolutional front end does most of the work: after it, each time step already summarizes the recent book, and at these window lengths either sequence model can read that summary. The remaining errors are moves that the window does not announce, as in the wrong example above, which no sequence model can fix.

## Ethical considerations

- **Use that could cause harm.** A model like this is a component of automated trading. Deployed at scale, short-horizon predictors can amplify price moves and withdraw liquidity in stressed markets, and the profits go to those who can afford the infrastructure, at the expense of slower participants.
- **False confidence.** The wrong example above was predicted with probability 1.00. Anyone trading on these outputs would be exposed to exactly the sudden moves the model cannot see. The scores here also ignore transaction costs, so they say nothing about profitability.
- **Limits of the data.** FI-2010 covers 5 Finnish stocks over 10 days in 2010. Market structure has changed since, and nothing here shows the models transfer to other stocks, venues or years. The test days are already quieter than the training days, which shifts the class balance.
- **Limits of the model.** One seed, a learning rate chosen from four values, and labels used as shipped: we could not reproduce the labelling rule from the dataset paper, so we cannot state the exact threshold that defines "stationary".

## Reproducing

Python 3.10 to 3.12. On an Intel Mac use 3.12 or lower.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m lob.build_data
```

`lob.build_data` downloads the FI-2010 files (56 MB) and writes `data/fi2010.npz`. It takes a few minutes.

```bash
python -m lob.grid --models deeplob transformer --device cuda
python -m lob.majority --k 10
python -m lob.majority --k 100
python -m lob.train --model linear --T 100 --k 10 --epochs 5
python -m lob.train --model linear --T 100 --k 100 --epochs 5
python -m lob.report
python -m lob.examples
```

- `lob.grid` runs the learning-rate sweep and then every T and k at the chosen rate: 18 runs, about 3 hours on two H100-class GPUs with one model each.
- `lob.train` runs a single configuration; see `python -m lob.train --help`. Each run appends one line to `results/runs.jsonl`.
- `lob.report` rebuilds the tables and figures in `results/figures/` from `results/runs.jsonl`.
- `lob.examples` rebuilds the two test examples from the weights in `results/weights/`.

| File | Purpose |
|---|---|
| `lob/build_data.py` | download and pre-process the data |
| `lob/data.py` | `make_loaders(T, k)`: normalization, windows, loaders |
| `lob/models.py` | linear baseline, DeepLOB, CNN + Transformer |
| `lob/train.py` | training loop, metrics, results log |
| `lob/grid.py` | learning-rate sweep and the grid of runs |
| `lob/majority.py` | majority-class baseline |
| `lob/report.py` | tables and figures |
| `lob/examples.py` | the two test examples |
| `notebooks/explore.ipynb` | data exploration |

## Authors

- **Omar Khamis:** data exploration, dataset and loaders, CNN + Transformer model, experiment runs, analysis.
- **Arsen Cameron:** DeepLOB model, initial training runs.
- **Krit Kasikpan:** training infrastructure.
- **Nabeel Abu-Awad:** majority-class baseline.

The work split above is taken from the commit history; report writing is shared.
