"""ImageNet-derived Imagenette train JPEGs read directly from local files."""

import json
import random


class JPEGDataset:
    def __init__(self, data, seed):
        self.root = data / "wide_resnet"
        manifest = json.loads((self.root / "manifest.json").read_text(encoding="utf-8"))
        self.paths = manifest["jpeg_files"]
        random.Random(seed).shuffle(self.paths)

    def read(self, index):
        return (self.root / self.paths[index % len(self.paths)]).read_bytes()
