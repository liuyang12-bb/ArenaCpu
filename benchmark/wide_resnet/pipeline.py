"""Timed file read, JPEG decode, augmentation and batch assembly."""

import random
import time

import numpy as np

from .dataset import JPEGDataset
from . import transforms as aug


class ImagePipeline:
    def __init__(self, config, data):
        self.seed = config["random_seed"]
        self.dataset = JPEGDataset(data, self.seed)
        self.batch_size = config["batch_size"]

    def batch(self, batch_index, output):
        clock = time.perf_counter_ns
        stages = {k: 0 for k in ("file_read", "jpeg_decode", "resize", "random_crop", "random_flip",
                                 "normalize", "to_tensor", "batch_assembly")}
        tensors = []
        for index in range(batch_index * self.batch_size, (batch_index + 1) * self.batch_size):
            rng = random.Random(self.seed + index * 1_000_003)
            t = clock()
            jpeg = self.dataset.read(index)
            stages["file_read"] += clock() - t
            t = clock()
            image = aug.decode(jpeg)
            stages["jpeg_decode"] += clock() - t
            t = clock()
            image = aug.resize(image)
            stages["resize"] += clock() - t
            t = clock()
            image = aug.crop(image, rng)
            stages["random_crop"] += clock() - t
            t = clock()
            image = aug.flip(image, rng)
            stages["random_flip"] += clock() - t
            t = clock()
            hwc = aug.normalize(image)
            stages["normalize"] += clock() - t
            t = clock()
            tensors.append(aug.to_tensor(hwc))
            stages["to_tensor"] += clock() - t
        t = clock()
        np.stack(tensors, axis=0, out=output)
        stages["batch_assembly"] += clock() - t
        return stages, 0

    def close(self):
        pass
