"""Post-hoc low-CPU test of a 16-card headroom on optional doubling only."""
from collections import Counter
from pathlib import Path

from task2_8_prepare import digest
from task3_2_retry import install_retry
import task3_2_run as experiment

SPARE = 16


def reserve_growth(controller):
    sched = controller.sched
    search = sched._job_upgrade_search
    stats = controller.stats
    counts = Counter()
    available = None

    def candidate(target_job, global_mgrt_num, local_mgrt_num):
        nonlocal available
        if controller.base is None:
            # The scorer starts a new step on its first candidate. Use the same
            # committed table, before any trial removes the target job.
            table = controller.ri.get_crs_table()
            table.refresh()
            available = sum(table.totals.values())
        previous = sched.disable_scaling
        extra = target_job.resource_quota.gpu_num
        try:
            if not previous and available - extra < SPARE:
                counts["protected_searches"] += 1
                sched.disable_scaling = True
            return search(target_job, global_mgrt_num, local_mgrt_num)
        finally:
            sched.disable_scaling = previous

    def metrics():
        return dict(stats(), reserve=dict(counts, cards=SPARE))

    sched._job_upgrade_search = candidate
    controller.stats = metrics


def main():
    p = experiment.arguments()
    # This driver supports only the low-budget diagnostic variant.
    p.set_defaults(reserve_sha256=digest(Path(__file__)),
                   retry_sha256=digest(Path(install_retry.__code__.co_filename)))
    args = p.parse_args()
    if args.policy != "joint_queue" or args.cpu != 3:
        p.error("This diagnostic needs joint_queue and --cpu 3")
    args.policy = "reserve_retry"
    original = experiment.augment
    streams = []

    def augment(engine, controller, name):
        controller = original(engine, controller, "joint_queue")
        stream = (args.out / "admissions.jsonl").open("x", encoding="utf-8")
        streams.append(stream)
        install_retry(engine, controller, stream)
        reserve_growth(controller)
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
