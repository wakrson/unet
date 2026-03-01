# UNET

Open-source U-Net implementation with CityScapes dataloader
## Prerequisites

CUDA Toolkit
```bash
# Check Toolkit / Toolkit Driver Version Compatibility
https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/#id6

# Install toolkit
https://developer.nvidia.com/cuda-downloads
```

Installation
```bash
python -m venv .venv
source venv/bin/activate
pip install -r requirements.txt
```

Setup UNET Conda Environment
```bash
git clone https://github.com/wakrson/unet
cd unet
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

Download CityScapes Dataset
```bash
# Download from CityScapes website
cd downloads
https://www.cityscapes-dataset.com/file-handling/?packageID=1
```

## Usage
Training (CityScapes)
```bash
python -m unet.test --model=/path/to/model.onnx
```
# unet
