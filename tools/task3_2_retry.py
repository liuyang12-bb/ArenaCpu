"""One smaller initial-placement retry if Arena cannot fit a job, using Arena's own search."""
import argparse
from collections import Counter
import json
from pathlib import Path

from task2_8_prepare import digest
import task3_2_run as experiment


def install_retry(engine, controller, stream):
    s = engine.scheduler
    fit = s._fit_one_job
    stats = controller.stats
    counts = Counter()

    def attempt(crs_table, job, global_mgrt_num, local_mgrt_num):
        result = fit(crs_table, job, global_mgrt_num, local_mgrt_num)
        if result[0] or s.disable_scaling:
            return result
        prev = job.resource_quota
        original = engine.records[job.uuid]["requested_gpus"]
        reduced = prev.gpu_num // 2
        if not reduced or 4 * reduced < original:
            return result
        # The failed search did not consume migration budget. All tests use a trial
        # table. Retain the actual pending-queue identity for the restart path.
        counts["attempts"] += 1
        restart = job in s.pending_job_queue
        try:
            job.resource_quota = type(prev)(job.uuid, reduced, prev.gpu_type)
            ok, table, budget = fit(crs_table.fork(), job, global_mgrt_num, local_mgrt_num)
        finally:
            job.resource_quota = prev
        if not ok:
            counts["failed"] += 1
            return result
        gpu, cards, layout, nodes = s._get_job_rt_stat(job.uuid, table, overwrite_job=job)
        if (not nodes or cards > reduced or 4 * cards < original or
                not s._is_alloc_feasible(job, gpu, layout) or
                not 0 < engine.gpu_time(job.model_name, job.batch_size, gpu, tuple(layout)) < 1e9):
            counts["rejected"] += 1
            return result
        counts["accepted_restarts" if restart else "accepted_arrivals"] += 1
        print(json.dumps(dict(round=engine.round, job=job.alias, restart=restart, requested=original,
                              current=prev.gpu_num, tried=reduced, allocated=cards, gpu=gpu,
                              layout=layout, budget_in=global_mgrt_num, budget_out=budget)),
              file=stream, flush=True)
        return True, table, budget

    def metrics():
        return dict(stats(), retry=dict(counts))

    controller.stats = metrics
    s._fit_one_job = attempt


def main():
    # Reuse all control settings. This entry point only adds a failed-fit retry.
    common = experiment.arguments()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("variant", choices=("joint_retry", "retry_only"))
    p.add_argument("extra", nargs=argparse.REMAINDER)
    variant = p.parse_args()
    source = "joint_queue" if variant.variant == "joint_retry" else "queue_only"
    args = common.parse_args([source, *variant.extra])
    args.policy = variant.variant
    args.retry_sha256 = digest(Path(__file__))
    original = experiment.augment
    streams = []

    def augment(engine, controller, name):
        if name != variant.variant:
            raise ValueError(name)
        controller = original(engine, controller, source)
        stream = (args.out / "admissions.jsonl").open("x", encoding="utf-8")
        streams.append(stream)
        install_retry(engine, controller, stream)
        return controller

    experiment.augment = augment
    try:
        experiment.execute(args)
    finally:
        experiment.augment = original
        for stream in streams:
            stream.close()


if __name__ == "__main__":
    main()
