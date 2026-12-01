"""Models. Each takes a (batch, T, 40) window and returns (batch, 3) logits."""
import torch
from torch import nn

MAX_T = 512  # longest window the position table supports


class LastSnapshotLinear(nn.Module):
    """Linear classifier on the most recent snapshot only."""

    def __init__(self):
        super().__init__()
        self.classifier = nn.Linear(40, 3)

    def forward(self, x):
        return self.classifier(x[:, -1, :])


class DeepLOBFrontEnd(nn.Module):
    """DeepLOB convolutional + Inception front end: (batch, T, 40) -> (batch, T, 192)."""

    def __init__(self, conv_channels=32, inception_channels=64):  # 32, 64 as in the DeepLOB authors' code
        super().__init__()
        self.out_channels = inception_channels * 3  # 3 inception branches (inp1, inp2, inp3), each outputting 64 channels (64 * 3 = 192)

        def conv_block(in_c, out_c, kernel, stride=(1, 1), padding=0):
            return nn.Sequential(
                nn.Conv2d(in_c, out_c, kernel_size=kernel, stride=stride, padding=padding),
                nn.LeakyReLU(negative_slope=0.01),  # keeps small 0.01 slope for negatives so gradients still flow
                nn.BatchNorm2d(out_c),  # recenters and scales each channel across the batch to mean ~0, sd ~1
            )

        # Block 1: pair (ask_price, ask_vol) and (bid_price, bid_vol) -> width 40 -> 20
        self.conv1 = nn.Sequential(
            conv_block(1, conv_channels, (1, 2), stride=(1, 2)),
            conv_block(conv_channels, conv_channels, (4, 1), padding="same"),
            conv_block(conv_channels, conv_channels, (4, 1), padding="same"),
        )
        # Block 2: combine ask and bid within each price level -> width 20 -> 10
        self.conv2 = nn.Sequential(
            conv_block(conv_channels, conv_channels, (1, 2), stride=(1, 2)),
            conv_block(conv_channels, conv_channels, (4, 1), padding="same"),
            conv_block(conv_channels, conv_channels, (4, 1), padding="same"),
        )
        # Block 3: combine all 10 price levels -> width 10 -> 1
        self.conv3 = nn.Sequential(
            conv_block(conv_channels, conv_channels, (1, 10)),
            conv_block(conv_channels, conv_channels, (4, 1), padding="same"),
            conv_block(conv_channels, conv_channels, (4, 1), padding="same"),
        )

        # learns 3-step windows
        self.inp1 = nn.Sequential(
            conv_block(conv_channels, inception_channels, (1, 1), padding="same"),
            conv_block(inception_channels, inception_channels, (3, 1), padding="same"),
        )
        # learns 5-step windows
        self.inp2 = nn.Sequential(
            conv_block(conv_channels, inception_channels, (1, 1), padding="same"),
            conv_block(inception_channels, inception_channels, (5, 1), padding="same"),
        )
        # grabs peak value over 3-step window and then the (1, 1) conv mixes channels at each timestamp
        self.inp3 = nn.Sequential(
            nn.MaxPool2d(kernel_size=(3, 1), stride=(1, 1), padding=(1, 0)),
            conv_block(conv_channels, inception_channels, (1, 1), padding="same"),
        )

    def forward(self, x):
        x = x.unsqueeze(1)          # (batch, 1, T, 40)
        x = self.conv1(x)           # (batch, 32, T, 20)
        x = self.conv2(x)           # (batch, 32, T, 10)
        x = self.conv3(x)           # (batch, 32, T, 1)
        x = torch.cat([self.inp1(x), self.inp2(x), self.inp3(x)], dim=1)  # (batch, 192, T, 1)
        return x.squeeze(-1).permute(0, 2, 1)  # (batch, T, 192) 192 signals for each timestamp


class DeepLOB(nn.Module):
    """DeepLOB baseline: shared CNN + Inception front end followed by an LSTM and linear head."""

    def __init__(self, hidden_size=64):
        super().__init__()
        self.frontend = DeepLOBFrontEnd()
        self.lstm = nn.LSTM(input_size=self.frontend.out_channels, hidden_size=hidden_size, batch_first=True)
        self.classifier = nn.Linear(hidden_size, 3)

    def forward(self, x):
        features = self.frontend(x)     # (batch, T, 192)
        out, _ = self.lstm(features)    # (batch, T, hidden_size)
        return self.classifier(out[:, -1, :])  # (batch, 3)


class DeepLOBTransformer(nn.Module):
    """Same CNN + Inception front end as DeepLOB, with a Transformer encoder in place of the LSTM."""

    def __init__(self, d_model=64, heads=4, layers=2, dropout=0.1):
        super().__init__()
        self.frontend = DeepLOBFrontEnd()
        self.project = nn.Linear(self.frontend.out_channels, d_model)
        self.position = nn.Parameter(torch.randn(MAX_T, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(d_model, heads, dim_feedforward=2 * d_model,
                                           dropout=dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, norm=nn.LayerNorm(d_model), enable_nested_tensor=False)
        self.classifier = nn.Linear(d_model, 3)

    def forward(self, x):
        h = self.project(self.frontend(x)) + self.position[-x.shape[1]:]  # (batch, T, d_model)
        return self.classifier(self.encoder(h)[:, -1])                    # read the last time step


MODELS = {"linear": LastSnapshotLinear, "deeplob": DeepLOB, "transformer": DeepLOBTransformer}
