"""Post-hoc ablation: use the same HostAware ranking without its upgrade veto."""
import argparse
from pathlib import Path

from task2_8_prepare import ROOT, digest, read_json
import task3_1_policy as policy
from task3_1_run import run


def allow_nonpositive(scheduler):
    """Disable the threshold only during a synchronous upgrade pass, never for arrivals."""
    upgrade = scheduler._running_jobs_upgrade_trial

    def always_rank(*args, **kwargs):
        cutoff = policy.EPS
        try:
            policy.EPS = -float("inf")
            return upgrade(*args, **kwargs)
        finally:
            policy.EPS = cutoff

    scheduler._running_jobs_upgrade_trial = always_rank


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--arena", type=Path, default=ROOT.parent / "hetero-arena/repos/arena")
    p.add_argument("--rounds", type=int, choices=(240, 1440), required=True)
    p.add_argument("--cpu", type=int, choices=(3, 6), required=True)
    p.add_argument("--seed", type=int, default=2901)
    p.set_defaults(percent=50, supply=1.1, input_map="cards", overhead="arena", skip_rounds=0,
                   ram=62.5, max_drain_rounds=250000, fast_quiet=True, policy="host_rank",
                   diagnostic_sha256=digest(Path(__file__)))
    args = p.parse_args()
    standard = policy.install

    def install(engine, name, decisions):
        if name != "host_rank":
            raise ValueError(name)
        controller = standard(engine, "host_aware", decisions)
        allow_nonpositive(engine.scheduler)
        return controller

    # Each run owns an interpreter. The frozen main runner and scorer stay byte-identical.
    policy.install = install
    try:
        run(args)
    finally:
        policy.install = standard
    stats = read_json(args.out / "policy.json")
    if stats.get("upgrade_stopped", 0) and not stats.get("unrated_candidates", 0):
        raise AssertionError("A scored upgrade was incorrectly vetoed")


if __name__ == "__main__":
    main()
