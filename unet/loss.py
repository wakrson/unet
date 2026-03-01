import torch
import torch.nn as nn
import torch.nn.functional as F

class DiceCELoss(nn.Module):
    def __init__(self, ignore_index=255, dice_weight=0.5):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(ignore_index=ignore_index)
        self.ignore_index = ignore_index
        self.dice_weight = dice_weight

    def forward(self, logits, targets):
        ce_loss = self.ce(logits, targets)

        # Dice loss per class
        mask = targets != self.ignore_index
        probs = torch.softmax(logits, dim=1)
        targets_oh = F.one_hot(
            targets.clamp(0, logits.shape[1] - 1), logits.shape[1]
        ).permute(0, 3, 1, 2).float()

        # Zero out ignored pixels
        mask = mask.unsqueeze(1).float()
        probs = probs * mask
        targets_oh = targets_oh * mask

        intersection = (probs * targets_oh).sum(dim=(0, 2, 3))
        union = probs.sum(dim=(0, 2, 3)) + targets_oh.sum(dim=(0, 2, 3))
        dice = (2.0 * intersection + 1e-6) / (union + 1e-6)
        dice_loss = 1.0 - dice.mean()

        return ce_loss + self.dice_weight * dice_loss