"""Time local prediction, including preprocessing and postprocessing."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from PIL import Image, ImageOps

from net import db, mcu
from net.catalog import require_model
from net.device import RuntimePlan, _cpu_plan, configure
from net.inference import model_precision
from net.paths import data_dir
from net.runners import InferOptions, predict
from net.util import NotFound, NotInstalled


def _sync(plan: RuntimePlan) -> None:
    if plan.device == "cuda":
        torch.cuda.synchronize(plan.gpu_index)
    elif plan.device == "mps":
        torch.mps.synchronize()


def _measure(row: dict, image: Image.Image, plan: RuntimePlan, runs: int) -> dict:
    options = InferOptions()
    samples = []
    _sync(plan)
    for _ in range(runs + 1):
        start = time.perf_counter_ns()
        predict(row, image, plan.device, options)
        _sync(plan)
        samples.append((time.perf_counter_ns() - start) / 1e6)

    warm = sorted(samples[1:])
    return {
        "model_id": row["id"],
        "task": row["task"],
        "device": plan.torch_device,
        "device_name": plan.name,
        "precision": model_precision(row, plan),
        "image_size": list(image.size),
        "cold_ms": round(samples[0], 3),
        "warm_runs": runs,
        "warm_median_ms": round(statistics.median(warm), 3),
        "warm_p95_ms": round(warm[math.ceil(0.95 * runs) - 1], 3),
        "warm_mean_ms": round(statistics.mean(warm), 3),
    }


def _run(args: argparse.Namespace) -> list[dict]:
    if args.image:
        with Image.open(args.image) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
    else:
        image = Image.new("RGB", (640, 480), (200, 80, 10))
    plan = configure(_cpu_plan() if args.device == "cpu" else None)
    if args.model:
        db.init_db()
        return [_measure(require_model(args.model), image, plan, args.runs)]

    # Use the actual checkpoint loader, without installing or replacing any model.
    root = data_dir().resolve()
    root.mkdir(exist_ok=True, parents=True)
    reports = []
    with TemporaryDirectory(dir=root) as tmp:
        torch.manual_seed(0)
        for arch in ("mcu-cls-pico", "mcu-det-pico"):
            path, _ = mcu.write_initial(Path(tmp) / f"{arch}.pt", arch)
            row = {"id": arch, "arch": arch, "path": str(path), "task": mcu.architectures()[arch]["task"]}
            reports.append(_measure(row, image, plan, args.runs))
    return reports


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--model", help="Installed model ID")
    target.add_argument("--tiny", action="store_true", help="Use temporary MCU Pico checkpoints")
    parser.add_argument("--device", choices=("cpu", "auto"), default="auto")
    parser.add_argument("--image", type=Path, help="Local image (default: synthetic RGB)")
    parser.add_argument("--runs", type=int, default=30, help="Warm samples per model")
    args = parser.parse_args(argv)
    if args.runs < 1:
        parser.error("--runs must be positive")
    try:
        with redirect_stdout(sys.stderr):
            results = _run(args)
    except (OSError, NotFound, NotInstalled, RuntimeError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
