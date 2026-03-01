"""Export UNet model checkpoint to ONNX format."""

import argparse
from pathlib import Path

import torch

from unet.model import UNet


def export(checkpoint_path: str, output_path: str = None, num_classes: int = 19) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = Path(checkpoint_path)

    model = UNet(in_channels=3, num_classes=num_classes)
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    model.to(device)
    model.eval()

    if output_path is None:
        output_path = ckpt_path.parent / "model.onnx"

    example_inputs = (torch.randn(1, 3, 256, 256, device=device),)
    onnx_program = torch.onnx.export(model, example_inputs, dynamo=True)
    onnx_program.save(str(output_path))

    print(f"Exported ONNX model to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export UNet checkpoint to ONNX")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to .pth checkpoint")
    parser.add_argument("--output", type=str, default=None, help="Output ONNX path (default: same dir as checkpoint)")
    parser.add_argument("--num-classes", type=int, default=19, help="Number of segmentation classes")
    args = parser.parse_args()

    export(args.checkpoint, args.output, args.num_classes)