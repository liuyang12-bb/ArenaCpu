"""Build the Wide-ResNet Cartesian scan and describe its output tensor."""

from itertools import product


def configurations(affinities):
    for (cores, kind), workers, batch in product(affinities, (0, 1, 2, 4, 8), (32, 64, 128)):
        for prefetch in (2, 4) if workers else (None,):
            yield {"workload": "wide_resnet", "scenario": "jpeg_augment", "cpu_cores": cores, "affinity_kind": kind,
                   "num_workers": workers, "batch_size": batch, "sequence_length": None, "prefetch_factor": prefetch}


def tensor_spec(config):
    from .transforms import CROP
    return (config["batch_size"], 3, CROP, CROP), "float32"
