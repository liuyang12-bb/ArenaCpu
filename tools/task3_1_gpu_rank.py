"""Match Host-Rank's stopping rule with the GPU-only normalized scorer."""
import argparse
from pathlib import Path

from task2_8_prepare import ROOT, digest, read_json
import task3_1_policy as policy
import task3_1_rank as diagnostic
from task3_1_run import run


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--arena", type=Path, default=ROOT.parent / "hetero-arena/repos/arena")
    p.add_argument("--rounds", type=int, choices=(1440,), default=1440)
    p.add_argument("--cpu", type=int, choices=(3, 6), required=True)
    p.add_argument("--seed", type=int, default=2901)
    p.set_defaults(percent=50, supply=1.1, input_map="cards", overhead="arena", skip_rounds=0,
                   ram=62.5, max_drain_rounds=250000, fast_quiet=True, policy="gpu_rank",
                   diagnostic_sha256=digest(Path(diagnostic.__file__)), gpu_rank_sha256=digest(Path(__file__)))
    args = p.parse_args()
    standard = policy.install

    def install(engine, name, decisions):
        if name != "gpu_rank":
            raise ValueError(name)
        controller = standard(engine, "gpu_norm", decisions)
        diagnostic.allow_nonpositive(engine.scheduler)
        return controller

    policy.install = install
    try:
        run(args)
    finally:
        policy.install = standard
    stats = read_json(args.out / "policy.json")
    if stats["prediction_host_lookups"]:
        raise AssertionError("GPU control queried the host model")


if __name__ == "__main__":
    main()
