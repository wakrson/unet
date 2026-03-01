# UNET

Open-source U-Net implementation with CityScapes dataloader.

## Prerequisites

### CUDA Toolkit

Check [Toolkit / Driver Version Compatibility](https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/#id6)

Install from [NVIDIA CUDA Downloads](https://developer.nvidia.com/cuda-downloads)

## Installation

```bash
git clone https://github.com/wakrson/unet
cd unet
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

## Dataset

Download from the [CityScapes website](https://www.cityscapes-dataset.com/file-handling/?packageID=1) and extract to `datasets/cityscapes/`.

Expected directory structure:

```
datasets/cityscapes/
├── leftImg8bit/
│   ├── train/
│   ├── val/
│   └── test/
└── gtFine/
    ├── train/
    ├── val/
    └── test/
```

## Usage

### Training

```bash
python -m unet.train --data=datasets/cityscapes
```

### Testing

```bash
python -m unet.test --model=/path/to/model.onnx
```

### Export to ONNX

```bash
python -m unet.export --checkpoint=/path/to/checkpoint.pth --output=model.onnx
```

## Label Mapping

CityScapes provides 30 annotated classes. This implementation uses the standard 19-class evaluation subset. All other classes are mapped to ignore index 255 during training and evaluation.
