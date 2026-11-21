from torch import nn


class LastSnapshotLinear(nn.Module):
    def __init__(self):
        super().__init__()
        self.classifier = nn.Linear(40, 3)

    def forward(self, x):
        return self.classifier(x[:, -1, :])


def build_model(name):
    if name == "linear":
        return LastSnapshotLinear()
    raise ValueError(f"Unknown model {name!r}; available models: linear")
