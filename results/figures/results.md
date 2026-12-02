## Main results (test set, lr=0.001, seed 42, 50 epochs, best validation epoch)

| k | T | DeepLOB (CNN + LSTM) macro-F1 | DeepLOB (CNN + LSTM) accuracy | DeepLOB (CNN + LSTM) best epoch | CNN + Transformer macro-F1 | CNN + Transformer accuracy | CNN + Transformer best epoch |
|---|---|---|---|---|---|---|---|
| 10 | 50 | 0.733 | 0.838 | 14 | 0.728 | 0.832 | 14 |
| 10 | 100 | 0.735 | 0.839 | 10 | 0.737 | 0.840 | 9 |
| 10 | 200 | 0.734 | 0.838 | 10 | 0.734 | 0.838 | 15 |
| 100 | 50 | 0.796 | 0.797 | 6 | 0.783 | 0.783 | 2 |
| 100 | 100 | 0.798 | 0.799 | 5 | 0.787 | 0.789 | 5 |
| 100 | 200 | 0.798 | 0.799 | 3 | 0.793 | 0.795 | 4 |

## Baselines (test set, T=100)

| k | model | macro-F1 | accuracy |
|---|---|---|---|
| 10 | Majority class | 0.276 | 0.708 |
| 10 | Linear, last snapshot | 0.278 | 0.708 |
| 100 | Majority class | 0.170 | 0.342 |
| 100 | Linear, last snapshot | 0.312 | 0.384 |

## Learning-rate sweep (T=100, k=10)

| model | lr | val macro-F1 | test macro-F1 | best epoch |
|---|---|---|---|---|
| DeepLOB (CNN + LSTM) | 3e-05 | 0.681 | 0.671 | 29 |
| DeepLOB (CNN + LSTM) | 0.0001 | 0.693 | 0.704 | 12 |
| DeepLOB (CNN + LSTM) | 0.0003 | 0.710 | 0.726 | 10 |
| DeepLOB (CNN + LSTM) | 0.001 | 0.721 | 0.735 | 10 |
| CNN + Transformer | 3e-05 | 0.669 | 0.651 | 15 |
| CNN + Transformer | 0.0001 | 0.694 | 0.701 | 15 |
| CNN + Transformer | 0.0003 | 0.710 | 0.726 | 15 |
| CNN + Transformer | 0.001 | 0.719 | 0.737 | 9 |
