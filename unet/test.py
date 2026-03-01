import sys
import argparse

import onnxruntime
import matplotlib.pyplot as plt
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader, random_split, Subset
from unet.dataloaders import CityScapes

from unet.model import load_model
from unet.utils import tensor_to_numpy

def main(args: argparse.Namespace) -> None:
    model = load_model(args.model)

    dataset = CityScapes(
        root=args.data,
        split=args.split,
        imgsz=args.imgsz,
    )
    dataloader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=1,
        pin_memory=True,
    )

    plt.ion()
    _, axes = plt.subplots(1, 3, figsize=(8, 4))

    try:
        for i, (img, gt) in enumerate(dataloader):
            mask = None
            if isinstance(model, onnxruntime.InferenceSession):
                mask = model.run(None, {'x': img.cpu().numpy()})[0][0]
                mask = mask.argmax(axis=0)

            img = tensor_to_numpy(img[0])
            gt_mask = gt[0].cpu().numpy()

            axes[0].imshow(img)
            axes[0].set_title(f"Image {i}")
            axes[0].axis('off')
            axes[1].imshow(dataloader.dataset.colorize(gt_mask), interpolation='nearest')
            axes[1].set_title(f"Ground Truth {i}")
            axes[1].axis('off')
            axes[2].imshow(dataloader.dataset.colorize(mask), interpolation='nearest')
            axes[2].set_title(f"Prediction {i}")
            axes[2].axis('off')

            plt.tight_layout()
            plt.pause(0.001)

    except KeyboardInterrupt:
        print("\nStopped by user.")

    finally:
            plt.ioff()
            plt.close('all')
            sys.exit()

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Dataset visualizer')
    parser.add_argument('--data', type=str, default='datasets/cityscapes', help='Root directory for CityScapes dataset')
    parser.add_argument('--model', type=str, default='checkpoints/model', help='Root directory for CityScapes dataset')
    parser.add_argument('--split', type=str, default='val', choices=['train', 'val'], help='CityScapes split')
    parser.add_argument('--imgsz', type=int, default=256, help='Input image size')

    args = parser.parse_args()
    main(args)