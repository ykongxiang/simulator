"""Standalone model export and batched CONTROL/TF knockout simulation."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from .etl import ETL, load_model, step_counts


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    pending = path.with_suffix(".json.partial")
    pending.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


def clock(value, tau):
    times = np.asarray(value, dtype=np.float64)
    if (times.ndim != 1 or len(times) < 2 or not np.isfinite(times).all()
            or times[0] != 0 or np.any(np.diff(times) <= 0)
            or not np.isfinite(tau) or tau <= 0):
        raise ValueError("Times must start at zero and increase; tau must be positive")
    steps = np.diff(times) / tau
    if not np.allclose(steps, np.rint(steps), rtol=0, atol=1e-6):
        raise ValueError("Every time interval must be an integer multiple of tau")
    return times


def prepare(args):
    script = Path(__file__).with_name("export_model.R")
    subprocess.run([args.rscript, str(script), str(args.config.resolve()),
                    str(args.output.resolve())], check=True)


def selected_conditions(folder, requested):
    with (folder / "metadata/conditions.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if requested == "all":
        return rows
    names = requested.split(",")
    if len(names) != len(set(names)):
        raise ValueError("Conditions must be unique")
    by_name = {row["condition"]: row for row in rows}
    missing = set(names) - by_name.keys()
    if missing:
        raise ValueError("Unknown conditions: " + ", ".join(sorted(missing)))
    return [by_name[name] for name in names]


def simulate(args):
    if args.batch_conditions < 1 or not np.isfinite(args.wall_seconds) or args.wall_seconds <= 0:
        raise ValueError("Batch size and wall time must be positive")
    if not 0 <= args.seed < 2**64:
        raise ValueError("Seed must fit an unsigned 64-bit integer")
    meta, data = load_model(args.model)
    times = clock(meta["times"] if args.times is None else args.times, float(meta["tau"]))
    burn_time = float(meta["burn_time"])
    clock([0, burn_time], float(meta["tau"]))
    conditions = selected_conditions(args.model, args.conditions)
    # Use the original condition index, so batch size and subset order do not
    # change a condition's Philox subsequences. Burn has a separate namespace.
    ids_by_condition = {row["condition"]: int(row["gene_index"]) for row in conditions}
    args.output.mkdir(parents=True, exist_ok=False)
    record = dict(status="running", seed=args.seed, times=times.tolist(), tau=meta["tau"],
                  burn_time=burn_time, conditions=[r["condition"] for r in conditions],
                  model_sha256={str(p.relative_to(args.model)): digest(p)
                                for p in [args.model / "model.json",
                                    args.model / "metadata/conditions.csv",
                                    *[args.model / item["file"] for item in meta["arrays"].values()]]},
                  implementation_sha256={n: digest(Path(__file__).with_name(n))
                                         for n in ("etl.py", "etl.cu", "cli.py")},
                  precision="float64", rng="cuRAND Philox", files={})
    receipt = args.output / "manifest.json"
    write_json(receipt, record)
    started = time.monotonic()
    deadline = started + args.wall_seconds
    try:
        engine = ETL(meta, data, args.cuda_include)
        cp = engine.cp
        record["environment"] = dict(python=sys.version, numpy=np.__version__, cupy=cp.__version__,
            cuda_runtime=cp.cuda.runtime.runtimeGetVersion(),
            cuda_driver=cp.cuda.runtime.driverGetVersion(),
            device=str(cp.cuda.runtime.getDeviceProperties(0)["name"]))
        rates = engine.rates(data["probe_states"], data["probe_targets"])
        np.testing.assert_allclose(rates, data["native_rates"].reshape(rates.shape),
                                   rtol=1e-11, atol=1e-10)
        for mask, name in ((None, "step_native"), (data["burn_mask"], "step_native_burn")):
            counts = data["step_counts"].reshape(2, len(meta["genes"]), 6)
            np.testing.assert_array_equal(step_counts(data["step_states"], counts,
                                          data["molecules"], mask), data[name])
        record["native_rate_max_abs_error"] = float(np.max(np.abs(
            rates - data["native_rates"].reshape(rates.shape))))
        burn, burn_flags = engine.simulate(data["initial"], np.full(64, -1), [0, burn_time],
            seed=args.seed, ids=np.arange(64, dtype=np.uint64) + 100_000_000,
            update_mask=data["burn_mask"], deadline=deadline)
        initial = burn[-1]
        np.savez_compressed(args.output / "initial.npz", states=initial, flags=burn_flags,
                            molecule_ids=np.asarray(meta["molecule_ids"]))
        record["files"]["initial.npz"] = digest(args.output / "initial.npz")
        for offset in range(0, len(conditions), args.batch_conditions):
            batch = conditions[offset:offset + args.batch_conditions]
            targets = [(-1 if r["condition"] == "CONTROL" else int(r["gene_index"]) - 1)
                       for r in batch]
            ids = np.concatenate([(ids_by_condition[r["condition"]] + 1) * 64
                                   + np.arange(64, dtype=np.uint64) for r in batch])
            states, flags = engine.simulate(np.tile(initial, (len(batch), 1)),
                np.repeat(targets, 64), times, seed=args.seed, ids=ids, deadline=deadline)
            for index, row in enumerate(batch):
                name = row["condition"] + ".npz"
                path = args.output / name
                with path.with_suffix(".npz.partial").open("xb") as stream:
                    np.savez_compressed(stream, states=states[:, index*64:(index+1)*64],
                        flags=flags[:, index*64:(index+1)*64], times=times,
                        genes=np.asarray(meta["genes"]), molecules=data["molecules"],
                        trajectory_ids=ids[index*64:(index+1)*64], target_index=targets[index])
                path.with_suffix(".npz.partial").replace(path)
                record["files"][name] = digest(path)
            record["completed_conditions"] = offset + len(batch)
            write_json(receipt, record)
            print(f"Completed {offset + len(batch)}/{len(conditions)} conditions", flush=True)
        record["status"] = "completed"
    except BaseException as exc:
        record.update(status="failed", error=repr(exc))
        raise
    finally:
        record["elapsed_seconds"] = time.monotonic() - started
        write_json(receipt, record)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("prepare", help="Export a native dyngen model using R")
    export.add_argument("--config", type=Path, required=True)
    export.add_argument("--output", type=Path, required=True)
    export.add_argument("--rscript", default="Rscript")
    export.set_defaults(func=prepare)
    run = commands.add_parser("simulate", help="Burn and simulate CONTROL/TF knockouts on CUDA")
    run.add_argument("--model", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--conditions", default="all", help="all or comma-separated condition names")
    run.add_argument("--times", type=float, nargs="+", help="Override physical census times")
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--batch-conditions", type=int, default=4)
    run.add_argument("--wall-seconds", type=float, default=14400)
    run.add_argument("--cuda-include", type=Path, action="append", default=[],
                     help="Additional CUDA include directory; repeat for runtime and cuRAND")
    run.set_defaults(func=simulate)
    args = parser.parse_args()
    args.func(args)
