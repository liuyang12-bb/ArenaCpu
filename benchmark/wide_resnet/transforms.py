"""Pillow JPEG decode and fixed augmentation for NCHW float32 batches."""

from io import BytesIO

import numpy as np
from PIL import Image

CROP = 96
RESIZE_SHORT_EDGE = 112
MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)


def decode(jpeg):
    with Image.open(BytesIO(jpeg)) as image:
        if image.format != "JPEG":
            raise ValueError("Expected real JPEG input")
        return image.convert("RGB")  # Pillow forces decoding through convert()


def resize(image):
    width, height = image.size
    scale = RESIZE_SHORT_EDGE / min(width, height)
    return image.resize((round(width * scale), round(height * scale)), Image.Resampling.BILINEAR)


def crop(image, rng):
    x = rng.randrange(image.width - CROP + 1)
    y = rng.randrange(image.height - CROP + 1)
    return image.crop((x, y, x + CROP, y + CROP))


def flip(image, rng):
    return image.transpose(Image.Transpose.FLIP_LEFT_RIGHT) if rng.random() < 0.5 else image


def normalize(image):
    hwc = np.asarray(image, dtype=np.float32)
    hwc *= np.float32(1.0 / 255)
    hwc -= MEAN
    hwc /= STD
    return hwc


def to_tensor(hwc):
    return np.ascontiguousarray(hwc.transpose(2, 0, 1))
