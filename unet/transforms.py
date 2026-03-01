# Source: https://github.com/pytorch/vision/blob/master/references/segmentation/transforms.py
import random

import numpy as np
import torch
from PIL import Image
from torchvision import transforms as T
from torchvision.transforms import functional as F

def pad_if_smaller(img, size, fill=0):
    min_size = min(img.size)
    if min_size < size:
        ow, oh = img.size
        padh = size - oh if oh < size else 0
        padw = size - ow if ow < size else 0
        img = F.pad(img, (0, 0, padw, padh), fill=fill)
    return img

class Compose(object):
    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, image, target):
        for t in self.transforms:
            image, target = t(image, target)
        return image, target

class Resize(T.Resize):
    def __call__(self, image, target):
        return F.resize(image, self.size, self.interpolation), F.resize(target, self.size, interpolation=Image.NEAREST)

class RandomHorizontalFlip(object):
    def __init__(self, flip_prob=0.8):
        self.flip_prob = flip_prob

    def __call__(self, image, target):
        if random.random() < self.flip_prob:
            image = F.hflip(image)
            target = F.hflip(target)
        return image, target

class RandomRotation(object):
    def __init__(self, degrees):
        """
        Args:
            degrees (int or tuple): maximum rotation angle.
                                   If int -> (-degrees, +degrees).
                                   If tuple -> (min, max).
        """
        if isinstance(degrees, (int, float)):
            self.degrees = (-degrees, degrees)
        else:
            self.degrees = degrees

    def __call__(self, image, target):
        angle = random.uniform(self.degrees[0], self.degrees[1])
        image = F.rotate(image, angle, interpolation=Image.BILINEAR, fill=0)
        target = F.rotate(target, angle, interpolation=Image.NEAREST, fill=255)
        return image, target

class RandomGrayscale(object):
    def __init__(self, p=0.1):
        self.p = p

    def __call__(self, image, target):
        if random.random() < self.p:
            image = F.rgb_to_grayscale(image, num_output_channels=3)
        return image, target

class RandomCrop(object):
    def __init__(self, size):
        self.size = size

    def __call__(self, image, target):
        image = pad_if_smaller(image, self.size)
        target = pad_if_smaller(target, self.size, fill=255)
        crop_params = T.RandomCrop.get_params(image, (self.size, self.size))
        image = F.crop(image, *crop_params)
        target = F.crop(target, *crop_params)
        return image, target

class CenterCrop(T.CenterCrop):
    def __call__(self, image, target):
        return super().__call__(image), super().__call__(target)

class Normalize(T.Normalize):
    def __call__(self, image, target):
        return super().__call__(image), target

class ColorJitter(T.ColorJitter):
    def __call__(self, image, target):
        return super().__call__(image), target

class GaussianBlur(T.GaussianBlur):
    def __call__(self, image, target):
        return super().__call__(image), target

class RandomGaussianNoise(object):
    def __init__(self, mean=0.0, std=0.01, p=0.5):
        """
        Args:
            mean (float): mean of Gaussian noise
            std (float): standard deviation of Gaussian noise
            p (float): probability of applying noise
        """
        self.mean = mean
        self.std = std
        self.p = p

    def __call__(self, image, target):
        if random.random() < self.p:
            # Convert PIL → tensor if needed
            img_tensor = F.to_tensor(image)
            noise = torch.randn_like(img_tensor) * self.std + self.mean
            img_tensor = torch.clamp(img_tensor + noise, 0.0, 1.0)
            image = F.to_pil_image(img_tensor)
        return image, target

class RandomResizedCrop(T.RandomResizedCrop):
    def __call__(self, image, target):
        i, j, h, w = self.get_params(image, self.scale, self.ratio)
        return F.resized_crop(image, i, j, h, w, self.size, self.interpolation),\
               F.resized_crop(target, i, j, h, w, self.size, Image.NEAREST)

def label_to_tensor(lbl):
    """
    Reads a PIL pallet Image img and convert the indices to a pytorch tensor
    """
    return torch.as_tensor(np.array(lbl, np.uint8, copy=True)) #### creates problems if copy=False, but does this cause memory issues???


def label_to_pil_image(lbl):
    """
    Creates a PIL pallet Image from a pytorch tensor of labels
    """
    if not(isinstance(lbl, torch.Tensor) or isinstance(lbl, np.ndarray)):
        raise TypeError('lbl should be Tensor or ndarray. Got {}.'.format(type(lbl)))
    elif isinstance(lbl, torch.Tensor):
        if lbl.ndimension() != 2:
            raise ValueError('lbl should be 2 dimensional. Got {} dimensions.'.format(lbl.ndimension()))
        lbl = lbl.numpy()
    elif isinstance(lbl, np.ndarray):
        if lbl.ndim != 2:
            raise ValueError('lbl should be 2 dimensional. Got {} dimensions.'.format(lbl.ndim))

    im = Image.fromarray(lbl.astype(np.uint8), mode='P')
    im.putpalette([0xee, 0xee, 0xec, 0xfc, 0xaf, 0x3e, 0x2e, 0x34, 0x36, 0x20, 0x4a, 0x87, 0xa4, 0x0, 0x0] + [0] * 753)
    return im


class ToTensor(object):
    def __call__(self, image, label):
        return F.to_tensor(image), label_to_tensor(label)