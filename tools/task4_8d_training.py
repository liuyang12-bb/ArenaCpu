"""Two real CPU/Gloo ranks, identical model and JPEG batches, different input policies."""
import argparse
import csv
from datetime import timedelta
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import platform
import random
import tempfile
import time

for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[var] = "1"

import psutil
from PIL import Image
import torch
from torch import distributed as dist, nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Dataset, DistributedSampler
from torchvision import transforms, __version__ as vision_version

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/cpu_benchmark/224x224/raw"
DEFAULT = ROOT / "results/task4_8d/training"
BATCH, STEPS, MICRO, SEED = 32, 2, 4, 481904
ROUTES = {
    "ddp_sampler": ("xy", "xy"),
    "pp_label_metadata": ("x", "y"),
    "pp_forward_label": ("xy", ""),
    "pp_two_loaders": ("xy", "xy"),
    "tp_leader": ("xy", ""),
    "tp_two_loaders": ("xy", "xy"),
}


def require(condition, explain):
    if not condition:
        raise ValueError(explain)


def digest(data):
    return sha256(data).hexdigest()


def tensor_hash(data):
    return digest(data.detach().contiguous().numpy().tobytes())


def samples():
    """Reuse part of 4.8C's warmup split, excluded from the new throughput trials."""
    inventory = RAW / "jpeg_inventory.csv"
    require(digest(inventory.read_bytes()) ==
            json.loads((RAW / "dataset.json").read_bytes())["inventory_sha256"], "inventory")
    with inventory.open(encoding="utf-8-sig") as handle:
        rows = {r["sha256"]: r["relative_path"] for r in csv.DictReader(handle) if r["split"] == "train"}
    folders = sorted({Path(f).parent.name for f in rows.values()})
    require(len(folders) == 10, "unexpected classes")
    ids = sorted(rows)
    random.Random(481903).shuffle(ids)
    split = json.loads((ROOT/"results/task4_8c/measure/plan.json").read_bytes())
    require(digest("".join(ids[:256]).encode()) == split["split_sha256"]["warm"], "warmup set")
    hashes = ids[:BATCH * STEPS]
    return [{"id": i, "filename": rows[h], "label": folders.index(Path(rows[h]).parent.name),
             "sha256": h} for i, h in enumerate(hashes)]


class Images(Dataset):
    def __init__(self, inputs, fields):
        self.inputs, self.fields = inputs, fields
        self.transform = transforms.Compose([
            transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
            transforms.Normalize((.485, .456, .406), (.229, .224, .225))])
        self.events = []

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, i):
        row = self.inputs[i]
        example = {"id": i}
        event = {"id": i}
        if "x" in self.fields:
            payload = (RAW / "source" / row["filename"]).read_bytes()
            require(digest(payload) == row["sha256"], "changed JPEG")
            with Image.open(BytesIO(payload)) as image:
                example["x"] = self.transform(image.convert("RGB"))
            event["jpeg_bytes"] = len(payload)
            event["image_sha256"] = tensor_hash(example["x"])
        if "y" in self.fields:
            event["label"] = example["y"] = row["label"]
        self.events.append(event)
        return example


def loader(inputs, fields, ddp=False):
    dataset = Images(inputs, fields)
    sampler = DistributedSampler(dataset, shuffle=False, drop_last=True) if ddp else None
    return dataset, iter(DataLoader(dataset, batch_size=BATCH//2 if ddp else BATCH,
                                   sampler=sampler, num_workers=0)) if fields else None


def model():
    torch.manual_seed(SEED)
    return nn.Sequential(nn.Sequential(nn.AvgPool2d(16), nn.Flatten(), nn.Linear(588, 64), nn.ReLU()),
                         nn.Linear(64, 10))


def raw_values(net, grads):
    result = {}
    for name, param in net.named_parameters():
        value = param.grad if grads else param
        require(value is not None, "missing gradient")
        value = value.detach()
        if hasattr(value, "full_tensor"):
            value = value.full_tensor()
        result[name] = value.contiguous().numpy().tobytes()
    return result


def reference(inputs):
    data, it = loader(inputs, "xy")
    net = model()
    opt = torch.optim.SGD(net.parameters(), lr=.01)
    ref = []
    for batch in it:
        opt.zero_grad(set_to_none=True)
        loss = nn.functional.cross_entropy(net(batch["x"]), batch["y"])
        loss.backward()
        grads = raw_values(net, True)
        opt.step()
        ref.append(dict(loss=loss.item(), gradients=grads, state=raw_values(net, False)))
    require(len(ref) == STEPS, "incomplete reference")
    return ref, data.events


def compare(trained, expected, prefix, grads):
    offsets = {}
    for key, data in raw_values(trained, grads).items():
        name = prefix + key
        a = torch.frombuffer(bytearray(data), dtype=torch.float32)
        b = torch.frombuffer(bytearray(expected[name]), dtype=torch.float32)
        torch.testing.assert_close(a, b, rtol=1e-5, atol=2e-6)
        offsets[name] = (a-b).abs().max().item()
    return offsets


def run(rank, test, inputs, ref, mesh):
    module = model()
    fields = ROUTES[test][rank]
    kind = test.split("_")[0]
    data, it = loader(inputs, fields, ddp=(kind == "ddp"))
    prefix = ""
    if kind == "ddp":
        net = DistributedDataParallel(module)
    elif kind == "pp":
        from torch.distributed.pipelining import PipelineStage, ScheduleGPipe
        module = module[rank]
        prefix = str(rank) + "."
        shapes_io = [(3, 224, 224), (64,), (10,)]
        stage = PipelineStage(module, rank, 2, torch.device("cpu"),
                              input_args=torch.empty(BATCH//MICRO, *shapes_io[rank]),
                              output_args=torch.empty(BATCH//MICRO, *shapes_io[rank+1]))
        net = ScheduleGPipe(stage, MICRO, loss_fn=nn.CrossEntropyLoss(), scale_grads=True)
    else:
        from torch.distributed.tensor.parallel import parallelize_module, ColwiseParallel, RowwiseParallel
        net = parallelize_module(module, mesh, {"0.2": ColwiseParallel(), "1": RowwiseParallel()})
    optimizer = torch.optim.SGD(module.parameters(), lr=.01, foreach=False)
    records = []
    shapes = {k: list((p.to_local() if hasattr(p, "to_local") else p).shape)
              for k,p in module.named_parameters()}
    if kind == "tp":
        require(shapes["0.2.weight"] == [32,588] and shapes["1.weight"] == [10,32],
                "TP weights not partitioned across ranks")
    forwarded = []
    module.register_forward_pre_hook(lambda net, args: forwarded.append(list(args[0].shape)))
    for step, target in enumerate(ref):
        optimizer.zero_grad(set_to_none=True)
        forwarded.clear()
        data.events.clear()
        start = time.perf_counter_ns()
        batch = next(it) if it is not None else {}
        load_ns = time.perf_counter_ns() - start
        transferred = []
        for key in {"pp_forward_label": "y", "tp_leader": "xy"}.get(test, ""):
            if rank:
                batch[key] = (torch.empty(BATCH, 3, 224, 224) if key == "x"
                              else torch.empty(BATCH, dtype=torch.long))
            dist.broadcast(batch[key], 0)
            transferred.append(dict(field=key, bytes=batch[key].nbytes, sha256=tensor_hash(batch[key])))
        consumed = ("x", "y")[rank] if kind == "pp" else "xy"
        if kind == "pp":
            losses = []
            if rank == 0:
                net.step(batch["x"])
                loss = torch.zeros(())
            else:
                net.step(target=batch["y"], losses=losses)
                require(len(losses) == MICRO, "losses per microbatch")
                loss = torch.stack(losses).detach().mean()
            dist.broadcast(loss, 1)
        else:
            loss = nn.functional.cross_entropy(net(batch["x"]), batch["y"])
            loss.backward()
            loss = loss.detach()
            if kind == "ddp":
                dist.all_reduce(loss)
                loss /= 2
        require(abs(loss.item()-target["loss"]) < 2e-6, "loss check")
        errors = compare(module, target["gradients"], prefix, True)
        optimizer.step()
        updated = compare(module, target["state"], prefix, False)
        expect = ([BATCH//MICRO, *shapes_io[rank]] if kind == "pp" else
                  [BATCH//2 if kind == "ddp" else BATCH, 3, 224, 224])
        require(forwarded == [expect]*(MICRO if kind == "pp" else 1), "unexpected forward inputs")
        records.append(dict(step=step, rank=rank, route=test, pid=os.getpid(),
                            cpus=psutil.Process().cpu_affinity(), read=list(data.events), load_ns=load_ns,
                            consumed=consumed, broadcast_from_rank0=transferred, loss=loss.item(),
                            local_parameters=shapes, forward_input_shapes=list(forwarded),
                            max_gradient_difference=errors, max_parameter_difference=updated))
    return records


def rank_main(rank, path, cpus, inputs, ref, plans):
    psutil.Process().cpu_affinity([cpus[rank]])
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    store = dist.FileStore(os.path.join(path, "store"), 2)
    dist.init_process_group("gloo", store=store, rank=rank, world_size=2, timeout=timedelta(seconds=45))
    try:
        reports = []
        mesh = None
        for name in plans:
            dist.barrier()
            if name.startswith("tp_") and mesh is None:
                mesh = dist.init_device_mesh("cpu", (2,))
            reports.extend(run(rank, name, inputs, ref, mesh))
            if rank == 0:
                print(name, "passed", flush=True)
        save(Path(path) / f"rank{rank}.json", reports)
    finally:
        dist.destroy_process_group()


def save(path, data):
    path.write_bytes((json.dumps(data, indent=2, allow_nan=False)+"\n").encode())


def verify(plans, reports, target, events):
    require(len(reports) == len(plans)*2*STEPS, "unexpected activity")
    by = {(x["route"], x["rank"], x["step"]): x for x in reports}
    require(len(by) == len(reports) and len({r["pid"] for r in reports}) == 2, "rank count")
    table = []
    for name in plans:
        counts = [0, 0]
        labels = [0, 0]
        max_grad = max_param = max_loss = 0.
        for step, goal in enumerate(target):
            seen_grad, seen_state = set(), set()
            batch = events[step*BATCH:(step+1)*BATCH]
            ranks = [by[name, rank, step] for rank in (0, 1)]
            require(ranks[0]["broadcast_from_rank0"] == ranks[1]["broadcast_from_rank0"],
                    "broadcast payload difference")
            fields_sent = {"pp_forward_label":"y", "tp_leader":"xy"}.get(name,"")
            require("".join(x["field"] for x in ranks[0]["broadcast_from_rank0"]) == fields_sent,
                    "broadcast field mismatch")
            for rank, row in enumerate(ranks):
                observed = row["read"]
                fields = ROUTES[name][rank]
                expected = batch[rank::2] if name == "ddp_sampler" else batch if fields else []
                require(len(expected) == len(observed), "bad reader count")
                for actual, original in zip(observed, expected, strict=True):
                    cols = {"id"} | ({"jpeg_bytes", "image_sha256"} if "x" in fields else set())
                    if "y" in fields:
                        cols.add("label")
                    require(actual == {k: original[k] for k in cols}, "ID/field/content mismatch")
                    counts[rank] += int("image_sha256" in actual)
                    labels[rank] += int("label" in actual)
                seen_grad.update(row["max_gradient_difference"])
                seen_state.update(row["max_parameter_difference"])
                max_grad = max(max_grad, *row["max_gradient_difference"].values())
                max_param = max(max_param, *row["max_parameter_difference"].values())
                max_loss = max(max_loss, abs(row["loss"] - goal["loss"]))
            require(seen_grad == set(goal["gradients"]) and seen_state == set(goal["state"]),
                    "parameter coverage")
        require(max_loss < 2e-6 and max_grad < 1e-5 and max_param < 1e-5, "absolute error")
        table.append(dict(route=name, images=counts, labels=labels, effective=BATCH*STEPS,
                          total_jpeg_decodes=sum(counts), max_gradient_abs=max_grad,
                          max_parameter_abs=max_param, max_loss_abs=max_loss))
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT)
    parser.add_argument("--cpus", type=int, nargs=2, default=(8, 10))
    parser.add_argument("--routes", nargs="+", choices=list(ROUTES), default=list(ROUTES))
    parser.add_argument("--check", action="store_true",
                        help="Recheck saved files, trace aggregates and single-process reference")
    ns = parser.parse_args()
    require(len(set(ns.cpus)) == 2 and len(set(ns.routes)) == len(ns.routes), "configuration")
    require(ns.check or not ns.out.exists() or not any(ns.out.iterdir()), "use a fresh output directory")
    psutil.Process().cpu_affinity(ns.cpus)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    require(dist.is_gloo_available(), "Gloo is required")
    inputs = samples()
    ref, events = reference(inputs)
    reference_doc = {"losses": [q["loss"] for q in ref], "events": events}
    if ns.check:
        proof = json.loads((ns.out/"summary.json").read_bytes())
        require(proof["verified"] and proof["source_sha256"] == digest(Path(__file__).read_bytes()),
                "changed measurement script")
        for path in ("inputs.json", "reference.json", "steps.jsonl"):
            require(digest((ns.out/path).read_bytes()) == proof["sha256"][path], path)
        require(json.loads((ns.out/"inputs.json").read_bytes()) == inputs and
                json.loads((ns.out/"reference.json").read_bytes()) == reference_doc,
                "source sample or reference result mismatch")
        reports = [json.loads(r) for r in (ns.out/"steps.jsonl").read_bytes().splitlines()]
        require(verify(ns.routes, reports, ref, events) == proof["results"], "summary")
        print("Verified", len(reports), "rank-step records and reference inputs/losses")
        return
    ns.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ns.out, prefix="run_") as path:
        torch.multiprocessing.spawn(rank_main, nprocs=2,
            args=(os.path.relpath(path), ns.cpus, inputs, ref, ns.routes))
        reports = [r for i in (0,1) for r in json.loads((Path(path) / f"rank{i}.json").read_bytes())]
    score = verify(ns.routes, reports, ref, events)
    for r in reports:
        require(r["cpus"] == [ns.cpus[r["rank"]]], "rank affinity")
    save(ns.out / "inputs.json", inputs)
    save(ns.out / "reference.json", reference_doc)
    (ns.out / "steps.jsonl").write_bytes(b"".join((json.dumps(x, separators=(",",":"),
                                    allow_nan=False)+"\n").encode() for x in reports))
    save(ns.out / "summary.json", dict(torch=torch.__version__, torchvision=vision_version,
         python=platform.python_version(), platform=platform.platform(), backend="gloo", device="cpu",
         cpus=ns.cpus, seed=SEED, batch=BATCH, steps=STEPS, pipeline_microbatches=MICRO,
         source_sha256=digest(Path(__file__).read_bytes()),
         sha256={k:digest((ns.out/k).read_bytes()) for k in ("inputs.json","reference.json","steps.jsonl")},
         verified=True, results=score))
    print(json.dumps(score))


if __name__ == "__main__":
    main()
