from pathlib import Path
from typing import Optional, Union

import onnxruntime
import onnx
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Conv2d, ConvTranspose2d, MaxPool2d

class ASPP(nn.Module):
    def __init__(self, in_ch, out_ch, rates=[6, 12, 18]):
        super().__init__()
        self.branches = nn.ModuleList([
            nn.Conv2d(in_ch, out_ch, 1),
            *[nn.Conv2d(in_ch, out_ch, 3, padding=r, dilation=r) for r in rates],
            nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(in_ch, out_ch, 1))
        ])
        self.fuse = nn.Conv2d(out_ch * 5, out_ch, 1)
        self.bn = nn.BatchNorm2d(out_ch)

    def forward(self, x):
        h, w = x.shape[2:]
        outs = []
        for branch in self.branches:
            out = branch(x)
            # Upsample global pooling branch back to spatial dims
            if out.shape[2:] != (h, w):
                out = F.interpolate(out, size=(h, w), mode='bilinear', align_corners=False)
            outs.append(out)
        return F.relu(self.bn(self.fuse(torch.cat(outs, dim=1))))

class DownConv2d(nn.Module):
    """U-Net contractive block: two 3x3 convolutions with BN and ReLU.

    Pooling is handled externally to preserve skip connection resolution.

    Attributes:
        conv1: First 3x3 convolution
        conv2: Second 3x3 convolution
        bn1: Batch normalization after conv1
        bn2: Batch normalization after conv2
        dropout: Dropout layer
    """

    def __init__(self, in_channels: int, out_channels: int, dropout_prob: float = 0.0) -> None:
        super().__init__()
        self.conv1 = Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.dropout = nn.Dropout(p=dropout_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.dropout(x)
        return x


class BottleNeck(nn.Module):
    """U-Net bottleneck: two 3x3 convolutions with BN, ReLU, and dropout.

    Sits between the contractive and expansive paths at the lowest resolution.

    Attributes:
        conv1: First 3x3 convolution
        conv2: Second 3x3 convolution
        bn1: Batch normalization after conv1
        bn2: Batch normalization after conv2
        dropout: Dropout layer
    """

    def __init__(self, in_channels: int, out_channels: int, dropout_prob: float = 0.5) -> None:
        super().__init__()
        self.conv1 = Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.dropout = nn.Dropout(p=dropout_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.dropout(x)
        return x


class UpConv2d(nn.Module):
    """U-Net expansive block: 2x2 upconvolution, concat skip, two 3x3 convolutions.

    Attributes:
        upconv: Transposed convolution for upsampling
        conv1: First 3x3 convolution (in_channels due to skip concat)
        conv2: Second 3x3 convolution
        bn1: Batch normalization after conv1
        bn2: Batch normalization after conv2
        dropout: Dropout layer
    """

    def __init__(self, in_channels: int, out_channels: int, dropout_prob: float = 0.0) -> None:
        super().__init__()
        self.upconv = ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
        self.conv1 = Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.dropout = nn.Dropout(p=dropout_prob)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        # Upsample from previous layer
        x = self.upconv(x)

        # Crop to match skip connection spatial dims (handles odd-sized inputs)
        x = x[..., :skip.size(2), :skip.size(3)]

        # Concatenate with skip connection
        x = torch.cat((x, skip), dim=1)
        x = self.dropout(x)
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        return x


class UNet(nn.Module):
    """U-Net semantic segmentation architecture.

    Encoder uses external max pooling to keep skip connections at correct resolution.
    Decoder uses transposed convolutions for upsampling with skip concatenation.

    Args:
        in_channels: Number of input image channels (default: 3 for RGB)
        num_classes: Number of output segmentation classes
        num_filters: Base filter count, doubled at each encoder stage
    """

    def __init__(
        self,
        in_channels: Optional[int] = 3,
        num_classes: Optional[int] = 8,
        num_filters: Optional[int] = 64,
    ) -> None:
        super().__init__()
        nf = num_filters

        # Contractive path
        self.downconv1 = DownConv2d(in_channels, nf, dropout_prob=0.1)
        self.downconv2 = DownConv2d(nf, nf * 2, dropout_prob=0.15)
        self.downconv3 = DownConv2d(nf * 2, nf * 4, dropout_prob=0.2)
        self.downconv4 = DownConv2d(nf * 4, nf * 8, dropout_prob=0.25)

        self.maxpool = MaxPool2d(kernel_size=2, stride=2)

        # Bottleneck
        #self.bottleneck = BottleNeck(nf * 8, nf * 16, dropout_prob=0.5)
        self.bottleneck = ASPP(nf * 8, nf * 16)

        # Expansive path
        self.upconv1 = UpConv2d(nf * 16, nf * 8, dropout_prob=0.25)
        self.upconv2 = UpConv2d(nf * 8, nf * 4, dropout_prob=0.2)
        self.upconv3 = UpConv2d(nf * 4, nf * 2, dropout_prob=0.15)
        self.upconv4 = UpConv2d(nf * 2, nf, dropout_prob=0.0)

        # Output head
        self.out_conv = Conv2d(nf, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Contractive path (pooling external — skip connections stay full-res)
        c1 = self.downconv1(x)
        c2 = self.downconv2(self.maxpool(c1))
        c3 = self.downconv3(self.maxpool(c2))
        c4 = self.downconv4(self.maxpool(c3))

        # Bottleneck
        bn = self.bottleneck(self.maxpool(c4))

        # Expansive path with skip connections
        e1 = self.upconv1(bn, c4)
        e2 = self.upconv2(e1, c3)
        e3 = self.upconv3(e2, c2)
        e4 = self.upconv4(e3, c1)

        return self.out_conv(e4)
    
def load_model(
    path: Union[str, Path],
    num_classes: Optional[int] = None,
    num_filters: Optional[int] = None,
    in_channels: Optional[int] = None,
    device: Optional[str] = 'cuda:0'
) -> Union[UNet, None]:
    """Load model from checkpoint or state dict.

    Args:
        path: Path to .pth checkpoint file
        num_classes: Override number of classes (uses checkpoint config or default 8)
        num_filters: Override base filter count (uses checkpoint config or default 64)
        in_channels: Override input channels (uses checkpoint config or default 3)
    """
    if Path(path).suffix == '.onnx':
        return onnxruntime.InferenceSession(path, providers=["CPUExecutionProvider"])
    
    ckpt = torch.load(path, map_location=device, weights_only=True)

    if isinstance(ckpt, dict) and 'model_state_dict' in ckpt:
        # Full checkpoint — pull config, allow overrides
        config = ckpt.get('model_config', {})
        model = UNet(
            in_channels=in_channels or config.get('in_channels', 3),
            num_classes=num_classes or config.get('num_classes', 8),
            num_filters=num_filters or config.get('num_filters', 64),
        ).to(device)
        model.load_state_dict(ckpt['model_state_dict'])
    else:
        # Raw state dict — require explicit config or use defaults
        state_dict = ckpt if not isinstance(ckpt, dict) else ckpt
        model = UNet(
            in_channels=in_channels or 3,
            num_classes=num_classes or 8,
            num_filters=num_filters or 64,
        ).to(device)
        model.load_state_dict(state_dict)

    model.eval()
    return model