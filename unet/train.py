import os
import time
import argparse
from datetime import datetime
from pathlib import Path
from typing import Optional, Union

import tqdm
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter
from torch.optim.lr_scheduler import ReduceLROnPlateau

from unet.loss import DiceCELoss
from unet.model import UNet
from unet.dataloaders import CityScapes

def _one_hot(x, n):
    return (x.view(-1, 1) == torch.arange(n, dtype=x.dtype, device=x.device)).int()

class ConfusionMatrix():
    def _make(self, preds, labels):
        preds_one_hot, labels_one_hot = _one_hot(preds, self.size), _one_hot(labels, self.size)
        return (labels_one_hot[:, :, None] * preds_one_hot[:, None, :]).sum(dim=0).detach()

    def __init__(self, size=0):
        self.matrix = torch.zeros(size, size)
        self.size = size

    def add(self, preds, labels):
        self.matrix = self.matrix.to(preds.device) ###### issue here...
        self.matrix += self._make(preds, labels).float()

    @property
    def class_iou(self):
        true_pos = self.matrix.diagonal()
        return true_pos / (self.matrix.sum(0) + self.matrix.sum(1) - true_pos + 1e-5)

    @property
    def iou(self):
        return self.class_iou.mean()

    @property
    def global_accuracy(self):
        true_pos = self.matrix.diagonal()
        return true_pos.sum() / (self.matrix.sum() + 1e-5)

    @property
    def class_accuracy(self):
        true_pos = self.matrix.diagonal()
        return true_pos / (self.matrix.sum(1) + 1e-5)

    @property
    def average_accuracy(self):
        return self.class_accuracy.mean()

    @property
    def per_class(self):
        return self.matrix / (self.matrix.sum(1, keepdims=True) + 1e-5)

class Trainer:
    def __init__(self) -> None:
        self.model = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.writer = SummaryWriter()

    def fit(
        self,
        train_loader: Union[Dataset, DataLoader],
        validation_loader: Union[Dataset, DataLoader],
        output_path: Union[str, Path],
        lr: Optional[float] = 0.01,
        epochs: Optional[int] = 100
    ) -> None:
        """Runs optimization"""
        # Split training and validation datasets
        self.model = UNet(num_classes=len(train_loader.dataset.labels)).to(self.device)
        # loss and optimizer
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr, weight_decay=1e-5)
        scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
        #criterion = nn.CrossEntropyLoss(ignore_index=255)
        criterion = DiceCELoss(ignore_index=255)

        # Training
        dataloader = {'train': train_loader, 'val': validation_loader}

        for epoch in range(epochs):
            for mode in ['train', 'val']:
                if mode == 'train':
                    self.model.train()
                else:
                    self.model.eval()

                conf = ConfusionMatrix(size=len(dataloader[mode].dataset.labels))
                running_loss = 0.0

                with tqdm.tqdm(
                    enumerate(dataloader[mode]),
                    total=len(dataloader[mode]),
                    desc=f"{mode} Epoch {epoch + 1}/{epochs}",
                ) as pbar:
                    for batch_idx, batch in pbar:
                        batch = [x.to(self.device) for x in batch]

                        with torch.set_grad_enabled(mode == 'train'):
                            logits = self.model(batch[0])
                            loss = criterion(logits, batch[1])

                            if mode == 'train':
                                optimizer.zero_grad()
                                loss.backward()
                                optimizer.step()

                        # Always update confusion matrix
                        conf.add(logits.argmax(1), batch[1])
                        running_loss += loss.item()

                        pbar.set_postfix(
                            loss=f"{loss.item():.4f}",
                            mIoU=f'{conf.iou:.4f}'
                        )

                epoch_loss = running_loss / len(dataloader[mode])
                self.writer.add_scalar(f'Loss/{mode}', epoch_loss, epoch)

                # Scheduler steps once per epoch on validation loss
                if mode == 'val':
                    scheduler.step(epoch_loss)
            
                    if (epoch + 1) % 10 == 0 or epoch == epochs - 1:
                        self.export(output_path, epoch)

    def export(self, path: Union[str, Path], epoch: Optional[int] = None) -> Path:
        """Save model checkpoint with config metadata for reproducible loading.

        Args:
            path: Directory to save checkpoint in
            epoch: Optional epoch number for the filename

        Returns:
            Path to the saved checkpoint file
        """
        if self.model is None:
            raise RuntimeError("No model to export. Call fit() or load() first.")

        ts = datetime.now().strftime("%Y_%m_%d_%H_%M_%S")
        filename = f"epoch_{epoch}_{ts}.pth" if epoch is not None else f"{ts}.pth"
        ckpt_path = Path(path) / filename
        ckpt_path.parent.mkdir(exist_ok=True, parents=True)

        torch.save(
            {
                'model_state_dict': self.model.state_dict(),
                'model_config': {
                    'in_channels': self.model.out_conv.in_channels,
                    'num_classes': self.model.out_conv.out_channels,
                    'num_filters': self.model.downconv1.conv1.out_channels,
                },
                'epoch': epoch,
                'timestamp': ts,
            },
            ckpt_path,
        )

        example_inputs = (torch.randn(1, 3, 256, 256, device=self.device),)
        onnx_program = torch.onnx.export(self.model, example_inputs, dynamo=True)
        onnx_program.save(ckpt_path.parent / "model.onnx")

        return ckpt_path

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--imgsz', type=int, default=256)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--data', type=str, default=os.path.join(Path(__file__).parent.parent, 'cityscapes'))
    parser.add_argument('--checkpoints', type=str, default=os.path.join(Path(__file__).parent.parent, 'checkpoints', f'{time.time_ns():09}'))
    args = parser.parse_args()

    train_loader = DataLoader(
        CityScapes(args.data, imgsz=args.imgsz, split='train'),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        drop_last=False
    )

    validation_loader = DataLoader(
        CityScapes(args.data, imgsz=args.imgsz, split='val'),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        drop_last=False
    )

    trainer = Trainer()
    trainer.fit(
        train_loader=train_loader,
        validation_loader=validation_loader,
        output_path=args.checkpoints,
        lr=args.lr,
        epochs=args.epochs,
    )

if __name__ == '__main__':
    main()