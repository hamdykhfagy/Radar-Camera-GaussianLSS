import torch
import torch.nn as nn

class RadarEncoder(nn.Module):
    def __init__(self, inC=5, outC=128):
        super(RadarEncoder, self).__init__()
        mid_ch = 64
        self.net = nn.Sequential(
            nn.Conv2d(inC, mid_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_ch), nn.ReLU(inplace=True),
            nn.Conv2d(mid_ch, mid_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_ch), nn.ReLU(inplace=True),
            nn.Conv2d(mid_ch, outC, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(outC), nn.ReLU(inplace=True),
        )
    def forward(self, x):
        return self.net(x)

