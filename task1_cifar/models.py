"""Models for CIFAR-10 (Task 1).

Two families:
  * SimpleCNN  - a compact VGG-style net used as a transparent baseline.
  * ResNetCIFAR - a CIFAR-style ResNet (3x3 stem, no max-pool) that reaches
                  ~94-95% test accuracy. This is the "main" network.

Every model contains all the required components of the assignment:
  (a) Fully-Connected layer   -> final classifier `nn.Linear`
  (b) 2D convolutional layer   -> `nn.Conv2d`
  (c) 2D pooling layer         -> `nn.MaxPool2d` (SimpleCNN) / adaptive-avg-pool (ResNet)
  (d) Activation               -> configurable (ReLU / LeakyReLU / GELU)
Optional components used: Batch-Norm + Residual connections (ResNet) and Dropout (SimpleCNN).

The width / activation / normalization are all configurable so the same code
drives every ablation in Task 1.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def make_activation(name: str) -> nn.Module:
    name = name.lower()
    if name == "relu":
        return nn.ReLU(inplace=True)
    if name in ("leakyrelu", "leaky_relu", "lrelu"):
        return nn.LeakyReLU(0.1, inplace=True)
    if name == "gelu":
        return nn.GELU()
    if name in ("silu", "swish"):
        return nn.SiLU(inplace=True)
    raise ValueError(f"unknown activation: {name}")


def make_norm(name: str, num_features: int) -> nn.Module:
    name = (name or "batchnorm").lower()
    if name in ("batchnorm", "bn"):
        return nn.BatchNorm2d(num_features)
    if name in ("none", "identity", "no"):
        return nn.Identity()
    if name in ("groupnorm", "gn"):
        return nn.GroupNorm(min(32, num_features), num_features)
    raise ValueError(f"unknown norm: {name}")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# SimpleCNN baseline
# ---------------------------------------------------------------------------
class SimpleCNN(nn.Module):
    """Compact VGG-style network. Transparent baseline for ablations.

    Contains Conv2d, MaxPool2d, Linear (FC), activations, optional BN + Dropout.
    """

    def __init__(self, num_classes=10, width=64, activation="relu",
                 norm="batchnorm", dropout=0.5):
        super().__init__()
        w = width

        def block(cin, cout):
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1, bias=(norm == "none")),
                make_norm(norm, cout),
                make_activation(activation),
            )

        self.features = nn.Sequential(
            block(3, w), block(w, w), nn.MaxPool2d(2),          # 32 -> 16
            block(w, 2 * w), block(2 * w, 2 * w), nn.MaxPool2d(2),  # 16 -> 8
            block(2 * w, 4 * w), block(4 * w, 4 * w), nn.MaxPool2d(2),  # 8 -> 4
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(4 * w, 4 * w),
            make_activation(activation),
            nn.Dropout(dropout),
            nn.Linear(4 * w, num_classes),
        )
        self._init_weights()

    def forward(self, x, return_features=False):
        f = self.features(x)
        f = self.pool(f)
        feat = torch.flatten(f, 1)
        out = self.classifier(f)
        if return_features:
            return out, feat
        return out

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)


# ---------------------------------------------------------------------------
# CIFAR ResNet (main model)
# ---------------------------------------------------------------------------
class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1, activation="relu", norm="batchnorm"):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, 3, stride=stride, padding=1, bias=False)
        self.bn1 = make_norm(norm, planes)
        self.act1 = make_activation(activation)
        self.conv2 = nn.Conv2d(planes, planes, 3, stride=1, padding=1, bias=False)
        self.bn2 = make_norm(norm, planes)
        self.act2 = make_activation(activation)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes * self.expansion:
            # residual projection shortcut
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, planes * self.expansion, 1, stride=stride, bias=False),
                make_norm(norm, planes * self.expansion),
            )

    def forward(self, x):
        out = self.act1(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(x)   # residual connection
        return self.act2(out)


class ResNetCIFAR(nn.Module):
    """CIFAR-style ResNet. Default config == ResNet-18 for 32x32 inputs."""

    def __init__(self, num_classes=10, num_blocks=(2, 2, 2, 2), width=64,
                 activation="relu", norm="batchnorm"):
        super().__init__()
        self.in_planes = width
        self.activation = activation
        self.norm = norm

        self.conv1 = nn.Conv2d(3, width, 3, stride=1, padding=1, bias=False)
        self.bn1 = make_norm(norm, width)
        self.act1 = make_activation(activation)

        self.layer1 = self._make_layer(width, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(2 * width, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(4 * width, num_blocks[2], stride=2)
        self.layer4 = self._make_layer(8 * width, num_blocks[3], stride=2)

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(8 * width * BasicBlock.expansion, num_classes)
        self._init_weights()

    def _make_layer(self, planes, n_blocks, stride):
        strides = [stride] + [1] * (n_blocks - 1)
        layers = []
        for s in strides:
            layers.append(BasicBlock(self.in_planes, planes, s, self.activation, self.norm))
            self.in_planes = planes * BasicBlock.expansion
        return nn.Sequential(*layers)

    def forward(self, x, return_features=False):
        out = self.act1(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = self.pool(out)
        feat = torch.flatten(out, 1)
        logits = self.fc(feat)
        if return_features:
            return logits, feat
        return logits

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)


# ---------------------------------------------------------------------------
# factory
# ---------------------------------------------------------------------------
def build_model(name="resnet18", num_classes=10, width=64, activation="relu",
                norm="batchnorm", dropout=0.5):
    name = name.lower()
    if name == "simplecnn":
        return SimpleCNN(num_classes, width, activation, norm, dropout)
    if name in ("resnet18", "resnet"):
        return ResNetCIFAR(num_classes, (2, 2, 2, 2), width, activation, norm)
    if name == "resnet34":
        return ResNetCIFAR(num_classes, (3, 4, 6, 3), width, activation, norm)
    raise ValueError(f"unknown model: {name}")


if __name__ == "__main__":
    for n in ("simplecnn", "resnet18", "resnet34"):
        m = build_model(n)
        x = torch.randn(2, 3, 32, 32)
        y = m(x)
        print(f"{n:10s} params={count_parameters(m):,} out={tuple(y.shape)}")
