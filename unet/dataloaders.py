import os
import sys
import argparse
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
import numpy.typing as npt
from cv2_enumerate_cameras import enumerate_cameras
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt

import unet.transforms as segmentation_transforms
from unet.utils import encode_labels, tensor_to_numpy

class CityScapes(Dataset):
    """Cityscapes dataset loader"""
    def __init__(
        self,
        root: str,
        split: Optional[str] = 'train',
        imgsz: Optional[int] = 256
    ) -> None:
        self.split = split

        self.train_transforms = segmentation_transforms.Compose([
            segmentation_transforms.RandomHorizontalFlip(0.5),
            segmentation_transforms.RandomRotation(35),
            segmentation_transforms.RandomResizedCrop(size=imgsz, scale=(0.5, 2.0)),  # better scaling
            segmentation_transforms.GaussianBlur(kernel_size=(3, 3), sigma=(0.1, 2.0)),
            segmentation_transforms.RandomGaussianNoise(mean=0.0, std=0.02, p=0.5),
            segmentation_transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4),
            segmentation_transforms.RandomGrayscale(p=0.2),
            segmentation_transforms.ToTensor(),
            segmentation_transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

        self.validation_transforms = segmentation_transforms.Compose([
            segmentation_transforms.Resize(imgsz),  # keeps aspect ratio, shorter side = imgsz
            segmentation_transforms.CenterCrop(imgsz),  # makes it square
            segmentation_transforms.ToTensor(),
            segmentation_transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

        self.root = Path(root)
        self.img_paths = sorted(list(Path(os.path.join(root, 'leftImg8bit'), self.split).glob('**/*leftImg8bit.png')))
        self.mask_paths = sorted(list(Path(os.path.join(root, 'gtFine'), self.split).glob('**/*labelIds.png')))

        assert len(self.img_paths) == len(self.mask_paths), \
            f"Image/mask count mismatch: {len(self.img_paths)} images vs {len(self.mask_paths)} masks in split='{self.split}'"

    def __len__(self) -> int:
        return len(self.img_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img = Image.open(self.img_paths[idx]).convert('RGB')
        mask = Image.open(self.mask_paths[idx])
        mask = encode_labels(np.array(mask, dtype=np.uint8))
        mask = Image.fromarray(mask)
        if self.split == 'train':
            img, mask = self.train_transforms(img, mask)
        elif self.split == 'val':
            img, mask = self.validation_transforms(img, mask)
        return img, mask.long()

    @property
    def labels(self) -> List[str]:
        """Cityscapes labels"""
        return [
            'road', 'sidewalk', 'building', 'wall', 'fence', 
            'pole', 'traffic light', 'traffic sign', 'vegetation', 
            'terrain','sky','person','rider','car','truck','bus',
            'train', 'motorcycle', 'bicycle'
        ]

    @property
    def colors(self) -> npt.NDArray[np.float32]:
        """Cityscapes colors"""
        return np.array([
            [128,  64, 128],  # road
            [244,  35, 232],  # sidewalk
            [ 70,  70,  70],  # building
            [102, 102, 156],  # wall
            [190, 153, 153],  # fence
            [153, 153, 153],  # pole
            [250, 170,  30],  # traffic light
            [220, 220,   0],  # traffic sign
            [107, 142,  35],  # vegetation
            [152, 251, 152],  # terrain
            [ 70, 130, 180],  # sky
            [220,  20,  60],  # person
            [255,   0,   0],  # rider
            [  0,   0, 142],  # car
            [  0,   0,  70],  # truck
            [  0,  60, 100],  # bus
            [  0,  80, 100],  # train
            [  0,   0, 230],  # motorcycle
            [119,  11,  32],  # bicycle
        ], dtype=np.uint8)

    def __eq__(self, other) -> bool:
        return len(self) == len(other) and str(self.img_paths[0]) == str(other.img_paths[0])

    def colorize(self, mask: npt.NDArray[np.uint8]) -> npt.NDArray[np.float32]:
        """Apply colors to cityscapes mask"""
        h, w = mask.shape
        color_mask = np.zeros((h, w, 3), dtype=np.uint8)
        for class_id, color in enumerate(self.colors):
            color_mask[mask == class_id] = color
        return color_mask

class CameraStream(CityScapes):
    """Live camera data loader
    
    Attributes:
        cap: OpenCV video capture
        trainform: Pytorch transform composition
    """

    def __init__(self, device: str, imgsz: Optional[int] = 572) -> None:
        """Dataloader for camera

        Args:
            device (str): Video path
            imgsz (Optional[int]): Output image size
        """
        available = [cam.path for cam in enumerate_cameras()]
        if device not in available:
            raise ValueError(f"Camera '{device}' not found. Available devices: {available}")

        self.cap = cv2.VideoCapture(device, cv2.CAP_V4L2)

        self.transform = segmentation_transforms.Compose([
            segmentation_transforms.Resize(imgsz),
            segmentation_transforms.ToTensor(),
            segmentation_transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ])

    def __del__(self) -> None:
        if self.cap is not None and self.cap.isOpened():
            self.cap.release()

    def __len__(self) -> int:
        """Infinity leangth of dataset"""
        return int(1e9)

    def __getitem__(self, idx):
        ret, frame = self.cap.read()
        if not ret:
            raise IndexError("Frame index out of range or camera disconnected")

        mask = np.zeros(frame.shape[:2], dtype=np.uint8)
        frame = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        mask = Image.fromarray(mask)

        img, mask = self.transform(frame, mask)
        return img, mask.long()

def build_dataloader(args: argparse.Namespace) -> DataLoader:
    """Create dataloader"""
    if args.dataset == 'cityscapes':
        dataset = CityScapes(
            root=args.root,
            split=args.split,
            imgsz=args.imgsz,
        )
        return DataLoader(
            dataset,
            batch_size=1,
            shuffle=(args.split == 'train'),
            num_workers=1,
            pin_memory=True,
        )

    elif args.dataset == 'webcam':
        dataset = CameraStream(
            device=args.device,
            imgsz=args.imgsz,
        )
        return DataLoader(
            dataset,
            batch_size=1,
            shuffle=False,
            num_workers=1,
            pin_memory=False,
        )

    else:
        raise ValueError(f"Unknown dataset: '{args.dataset}'. Choose 'cityscapes' or 'webcam'.")

def main(args: argparse.Namespace) -> None:
    """Main code"""
    loader = build_dataloader(args)

    plt.ion()
    _, axes = plt.subplots(1, 2, figsize=(8, 4))
    try:
        for i, (img, mask) in enumerate(loader):
            img = tensor_to_numpy(img[0])
            mask = mask[0].numpy()

            axes[0].imshow(img)
            axes[0].set_title(f"Image {i}")
            axes[0].axis('off')

            axes[1].imshow(loader.dataset.colorize(mask), interpolation='nearest')
            axes[1].set_title(f"Mask {i}")
            axes[1].axis('off')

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
    parser.add_argument('--dataset', type=str, required=True, choices=['cityscapes', 'webcam'], help='Which dataset to iterate')
    parser.add_argument('--root', type=str, default='data/cityscapes', help='Root directory for CityScapes dataset')
    parser.add_argument('--split', type=str, default='train', choices=['train', 'val', 'test'], help='CityScapes split')
    parser.add_argument('--device', type=str, default='/dev/video0', help='Camera device path (webcam only)')
    parser.add_argument('--imgsz', type=int, default=256, help='Input image size')

    args = parser.parse_args()
    main(args)