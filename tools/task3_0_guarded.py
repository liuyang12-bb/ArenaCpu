"""Supplementary runs only. Keep committed placements if optional swap aborts."""
import argparse
from pathlib import Path
from hashlib import sha256
import json

from task2_8_prepare import ROOT, digest, read_json, write_json
from task3_0_indexed import execute
import task3_0_fast_extra

SWAP_ASSERT = "To-switch GPUs should be occupied by other jobs."


def guard(scheduler, events):
    f = scheduler._eliminate_unnecessary_suspend_resume
    get = scheduler.resource_interface.get_crs_table

    def keep_committed(prev_crs_table):
        before = get()
        try:
            return f(prev_crs_table)
        except AssertionError as exc:
            tb = exc.__traceback__
            while tb.tb_next:
                tb = tb.tb_next
            if (str(exc) != SWAP_ASSERT or tb.tb_frame.f_code is not f.__func__.__code__
                    or tb.tb_lineno != 835 or get() != before):
                raise
            fields = tb.tb_frame.f_locals
            n, g = fields["_node_id"], fields["_gpu_id"]
            state = fields["crs_table"].get(n)[g]
            from macro.macro_def import IDLE_STATUS
            if state["status"] != IDLE_STATUS:
                raise
            key = scheduler.resource_interface.node_pool[n].alias
            evidence = {scheduler.resource_interface.node_pool[k].alias:
                        [x["used_job_id"] for x in slots.values()] for k, slots in before.items()}
            events.append(dict(timer=scheduler.global_timer, job=fields["_job"].alias,
                               node=key, assertion=str(exc), line=tb.tb_lineno, unchanged=True,
                               committed_sha256=sha256(json.dumps(evidence).encode()).hexdigest()))
            print("Task 3.0 conditional swap skipped:", events[-1])
            return None
    scheduler._eliminate_unnecessary_suspend_resume = keep_committed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arena", type=Path, default=ROOT.parent / "hetero-arena/repos/arena")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cpu", type=float, required=True)
    parser.add_argument("--ram", type=float, default=62.5)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--observe", action=argparse.BooleanOptionalAction, default=True)
    parser.set_defaults(rounds=1440, policy="share", percent=50, supply=1.1, fast=True)
    args = parser.parse_args()
    args.out = args.out.resolve()
    events = []
    install = task3_0_fast_extra.install
    def wrapped(sim):
        install(sim)
        guard(sim.scheduler, events)

    task3_0_fast_extra.install = wrapped
    args.guard_sha256 = digest(Path(__file__))
    try:
        execute(args)
    finally:
        write_json(args.out / "swap_events.json", events)
    manifest = read_json(args.out / "run.json")
    manifest["swap_exceptions"] = len(events)
    write_json(args.out / "run.json", manifest)


if __name__ == "__main__":
    main()
