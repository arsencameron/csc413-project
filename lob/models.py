"""Models. Each takes a (batch, T, 40) window and returns (batch, 3) logits."""
from torch import nn


class LastSnapshotLinear(nn.Module):
    """Linear classifier on the most recent snapshot only."""

    def __init__(self):
        super().__init__()
        self.classifier = nn.Linear(40, 3)

    def forward(self, x):
        return self.classifier(x[:, -1, :])


MODELS = {"linear": LastSnapshotLinear}
