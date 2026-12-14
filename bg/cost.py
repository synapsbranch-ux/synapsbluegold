"""Arithmetic for measured invoices or explicitly hypothetical scenarios, in USD."""

import argparse
import json
import math
import statistics


def inference(gpu_seconds, accepted, rate=1.09, extra=0):
    if any(not math.isfinite(x) or x < 0 for x in [rate, accepted, gpu_seconds, extra]):
        raise ValueError("Expected finite nonnegative totals")
    total = gpu_seconds * rate / 3600 + extra
    return dict(
        total=total,
        per_keep=total / accepted if accepted else None,
        per_thousand=1000 * total / accepted if accepted else None,
    )


def training(examples, tokens, epochs, aggregate_tps, devices, rate):
    if any(
        not math.isfinite(x) or x <= 0
        for x in [examples, tokens, epochs, aggregate_tps, devices, rate]
    ):
        raise ValueError("Expected positive inputs")
    hours = examples * tokens * epochs / aggregate_tps / 3600
    return dict(wall_hours=hours, gpu_hours=hours * devices, cost=hours * devices * rate)


def summary(runs):
    times = sorted(r["wall_s"] for r in runs)
    return dict(
        n=len(times),
        median_s=statistics.median(times),
        p95_s=times[math.ceil(0.95 * len(times)) - 1],
        sampled=sum(r["sampled"] for r in runs),
        returned=sum(r["returned"] for r in runs),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--gpu-seconds", type=float, required=True, help="Total billed across devices and retries"
    )
    parser.add_argument("--accepted", type=int, required=True)
    parser.add_argument("--hourly", type=float, default=1.09)
    parser.add_argument("--extra", type=float, default=0)
    args = parser.parse_args()
    print(json.dumps(inference(args.gpu_seconds, args.accepted, args.hourly, args.extra), indent=2))
