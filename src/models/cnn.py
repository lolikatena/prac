import torch.nn as nn


class CNN(nn.Module):
    def __init__(self, conv_channels=(16, 32), fc_size=64, num_classes=10, dropout=0.2):
        super().__init__()
        layers = []
        in_ch = 1
        for out_ch in conv_channels:
            layers.extend([
                nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(),
                nn.MaxPool2d(2),
            ])
            in_ch = out_ch
        self.features = nn.Sequential(*layers)
        # After two 2x poolings: 28 -> 14 -> 7
        feat_size = conv_channels[-1] * 7 * 7
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(feat_size, fc_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fc_size, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


def create_cnn(config: dict) -> CNN:
    model_cfg = config["models"]["cnn"]
    return CNN(
        conv_channels=model_cfg["conv_channels"],
        fc_size=model_cfg["fc_size"],
        num_classes=config["data"]["num_classes"],
        dropout=model_cfg["dropout"],
    )
