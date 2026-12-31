"""U-Net of Bonnafont et al. (EuCAP 2024) for the path loss over terrain."""
import torch
import torch.nn as nn
import torch.nn.functional as F

DILATION = (1, 12, 12, 24, 24)


def two_convolutions(inputs, outputs, kernel, dilation):
    layers = []
    for channels in (inputs, outputs):
        layers += [nn.Conv1d(channels, outputs, kernel, padding=dilation * (kernel // 2), dilation=dilation),
                   nn.BatchNorm1d(outputs), nn.ReLU()]
    return nn.Sequential(*layers)


class UNet(nn.Module):
    def __init__(self, inputs=4, width=34):
        super().__init__()
        c = [width * 2 ** i // 2 for i in range(5)]
        self.down = nn.ModuleList([two_convolutions(inputs if i == 0 else c[i - 1], c[i], 5, DILATION[i])
                                   for i in range(5)])
        self.up = nn.ModuleList([nn.ConvTranspose1d(c[i + 1], c[i], 2, stride=2) for i in range(4)])
        self.dec = nn.ModuleList([two_convolutions(2 * c[i], c[i], 3, 1) for i in range(4)])
        self.out = nn.Conv1d(c[0], 1, 1)

    def forward(self, x):
        h = x.permute(0, 2, 1)
        skip = []
        for i, block in enumerate(self.down):
            h = block(h if i == 0 else F.max_pool1d(h, 2))
            skip.append(h)
        for i in (3, 2, 1, 0):
            h = self.dec[i](torch.cat([skip[i], self.up[i](h)], 1))
        return self.out(h).permute(0, 2, 1)

    def count(self):
        return sum(p.numel() for p in self.parameters())
