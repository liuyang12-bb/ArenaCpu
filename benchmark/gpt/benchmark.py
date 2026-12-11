"""Build the GPT Cartesian scan and describe its output tensor."""

from itertools import product


def configurations(affinities):
    for (cores, kind), workers, length, scenario in product(
            affinities, (0, 1, 2, 4, 8), (512, 1024), ("gpt_online", "gpt_preprocessed")):
        yield {"workload": "gpt", "scenario": scenario, "cpu_cores": cores, "affinity_kind": kind,
               "num_workers": workers, "batch_size": 8, "sequence_length": length,
               "prefetch_factor": 2 if workers else None}


def tensor_spec(config):
    return (config["batch_size"], config["sequence_length"]), "int32"
