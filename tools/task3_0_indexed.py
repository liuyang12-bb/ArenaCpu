"""Run the observed experiment with the second set of indexed helpers."""
import argparse
from pathlib import Path

from task2_8_prepare import ROOT, digest, read_json, write_json
import task3_0_fast
import task3_0_fast_extra
from task3_0_observe import run


def execute(args):
    install = task3_0_fast.install

    def combined(sim):
        install(sim)
        task3_0_fast_extra.install(sim)

    task3_0_fast.install = combined
    try:
        run(args)
    finally:
        task3_0_fast.install = install
    path = args.out / "run.json"
    config = read_json(path)
    config.update(fast_extra_sha256=digest(Path(task3_0_fast_extra.__file__)),
                  launcher_sha256=digest(Path(__file__)))
    write_json(path, config)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arena", type=Path, default=ROOT.parent / "hetero-arena/repos/arena")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cpu", type=float, default=6)
    parser.add_argument("--ram", type=float, default=62.5)
    parser.add_argument("--seed", type=int, default=2902)
    parser.add_argument("--rounds", type=int, default=1440)
    parser.add_argument("--observe", action=argparse.BooleanOptionalAction, default=True)
    parser.set_defaults(policy="share", percent=50, supply=1.1, fast=True)
    execute(parser.parse_args())
