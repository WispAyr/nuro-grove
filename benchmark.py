#!/usr/bin/env python3
"""
Benchmark: single-device vs distributed training speed for nCPU ALU ops.

Measures wall-clock time, throughput (samples/sec), and convergence speed
for a subset of ALU operations.

Usage:
    # Single device benchmark:
    python benchmark.py

    # Distributed benchmark (run after single for comparison):
    grove run --cluster ncpu --np 2 benchmark.py --distributed

    # Quick (fewer epochs):
    python benchmark.py --quick
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict

import numpy as np

try:
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    HAS_MLX = True
except ImportError:
    HAS_MLX = False
    print("ERROR: mlx not installed")
    sys.exit(1)

try:
    import grove
    HAS_GROVE = True
except ImportError:
    HAS_GROVE = False

from train_alu import (
    create_model, generate_data,
    BIT_OPS, LOGICAL_OPS, COMPARE_OPS, SHIFT_OPS, MUL_OPS, MATH_OPS,
)

BENCHMARK_OPS = ["ADD", "AND", "CMP", "MUL", "SIN"]  # representative subset
OUTPUT_DIR = Path(__file__).parent / "benchmark_results"


def benchmark_op(op: str, epochs: int = 50, batch_size: int = 512, lr: float = 1e-3) -> Dict:
    """Benchmark training a single op. Returns timing/throughput metrics."""
    is_distributed = HAS_GROVE and grove.world_size > 1
    rank = grove.rank if HAS_GROVE else 0
    world_size = grove.world_size if HAS_GROVE else 1

    model = create_model(op)
    inputs, targets = generate_data(op)
    n_samples = inputs.shape[0]

    is_binary = op in (BIT_OPS | LOGICAL_OPS | SHIFT_OPS | MUL_OPS)

    def loss_fn(model, x, y):
        pred = model(x)
        if is_binary:
            return mx.mean(nn.losses.binary_cross_entropy(pred, y, reduction="none"))
        else:
            return mx.mean((pred - y) ** 2)

    loss_and_grad_fn = nn.value_and_grad(model, loss_fn)
    optimizer = optim.Adam(learning_rate=lr)

    # Warmup (1 batch to compile)
    warmup_idx = mx.arange(min(batch_size, n_samples))
    loss_and_grad_fn(model, inputs[warmup_idx], targets[warmup_idx])
    mx.eval(model.parameters())

    # Timed run
    t_start = time.time()
    total_samples = 0
    epoch_times = []
    losses = []

    for epoch in range(epochs):
        ep_start = time.time()
        perm = mx.array(np.random.permutation(n_samples))
        epoch_loss = 0.0
        n_batches = 0

        for start in range(0, n_samples, batch_size):
            end = min(start + batch_size, n_samples)
            idx = perm[start:end]

            loss, grads = loss_and_grad_fn(model, inputs[idx], targets[idx])

            if is_distributed:
                grads = grove.average_gradients(grads)

            optimizer.update(model, grads)
            mx.eval(model.parameters(), optimizer.state)

            epoch_loss += loss.item()
            n_batches += 1
            total_samples += end - start

        avg_loss = epoch_loss / max(1, n_batches)
        losses.append(avg_loss)
        epoch_times.append(time.time() - ep_start)

    t_total = time.time() - t_start

    # Final accuracy
    pred = model(inputs)
    if is_binary:
        pred_bits = (pred > 0.5).astype(mx.float32)
        correct = mx.all(pred_bits == targets, axis=-1)
        accuracy = mx.mean(correct.astype(mx.float32)).item()
    else:
        tolerance = 0.01
        close = mx.abs(pred - targets) < tolerance
        accuracy = mx.mean(close.astype(mx.float32)).item()

    avg_epoch = sum(epoch_times) / len(epoch_times)
    throughput = total_samples / t_total

    return {
        "op": op,
        "mode": "distributed" if is_distributed else "single",
        "world_size": world_size,
        "epochs": epochs,
        "total_time_s": round(t_total, 3),
        "avg_epoch_ms": round(avg_epoch * 1000, 1),
        "throughput_samples_per_sec": round(throughput, 0),
        "final_loss": round(losses[-1], 6),
        "final_accuracy": round(accuracy, 4),
        "total_samples_processed": total_samples,
        "convergence_epoch": _convergence_epoch(losses),
    }


def _convergence_epoch(losses, threshold=0.01) -> int:
    """Find epoch where loss first drops below threshold."""
    for i, loss in enumerate(losses):
        if loss < threshold:
            return i
    return len(losses)


def main():
    parser = argparse.ArgumentParser(description="Benchmark single vs distributed training")
    parser.add_argument("--ops", nargs="+", default=BENCHMARK_OPS, help="Ops to benchmark")
    parser.add_argument("--epochs", type=int, default=50, help="Epochs per op")
    parser.add_argument("--batch-size", type=int, default=512, help="Batch size")
    parser.add_argument("--quick", action="store_true", help="Quick run (10 epochs)")
    parser.add_argument("--cluster", type=str, default="ncpu-bench", help="Grove cluster name")
    parser.add_argument("--distributed", action="store_true", help="Run in distributed mode")
    args = parser.parse_args()

    if args.quick:
        args.epochs = 10

    if args.distributed and HAS_GROVE:
        try:
            grove.init(cluster=args.cluster, timeout=30.0)
        except Exception as e:
            print(f"Grove init failed: {e}")
            args.distributed = False

    rank = grove.rank if (HAS_GROVE and args.distributed) else 0
    world_size = grove.world_size if (HAS_GROVE and args.distributed) else 1

    mode = "distributed" if world_size > 1 else "single"

    if rank == 0:
        print(f"\n{'='*70}")
        print(f"  nCPU ALU Training Benchmark — {mode} mode")
        print(f"  Workers: {world_size} | Epochs: {args.epochs} | Ops: {', '.join(args.ops)}")
        print(f"{'='*70}")

    results = {}
    for op in args.ops:
        if rank == 0:
            print(f"\n  Benchmarking {op}...", flush=True)
        result = benchmark_op(op, epochs=args.epochs, batch_size=args.batch_size)
        results[op] = result

        if rank == 0:
            print(
                f"    {result['total_time_s']:.2f}s | "
                f"{result['throughput_samples_per_sec']:.0f} samp/s | "
                f"acc={result['final_accuracy']:.4f} | "
                f"converge@{result['convergence_epoch']}"
            )

    if rank == 0:
        print(f"\n{'='*70}")
        print(f"  BENCHMARK RESULTS ({mode})")
        print(f"{'='*70}")
        print(f"\n  {'OP':<8} {'TIME':>8} {'THROUGHPUT':>14} {'ACC':>8} {'CONVERGE':>10} {'EPOCH_MS':>10}")
        print(f"  {'─'*60}")
        for op, r in results.items():
            print(
                f"  {op:<8} {r['total_time_s']:>7.2f}s "
                f"{r['throughput_samples_per_sec']:>12,.0f}/s "
                f"{r['final_accuracy']:>8.4f} "
                f"{'@'+str(r['convergence_epoch']):>10} "
                f"{r['avg_epoch_ms']:>9.1f}ms"
            )

        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        out_file = OUTPUT_DIR / f"benchmark_{mode}_{world_size}w.json"
        with open(out_file, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\n  Saved: {out_file}")

        # If both single and distributed results exist, compare
        single_file = OUTPUT_DIR / "benchmark_single_1w.json"
        dist_files = list(OUTPUT_DIR.glob("benchmark_distributed_*.json"))
        if single_file.exists() and dist_files:
            latest_dist = max(dist_files, key=lambda p: p.stat().st_mtime)
            with open(single_file) as f:
                single_results = json.load(f)
            with open(latest_dist) as f:
                dist_results = json.load(f)

            print(f"\n  COMPARISON: single vs distributed")
            print(f"  {'OP':<8} {'SINGLE':>10} {'DIST':>10} {'SPEEDUP':>10}")
            print(f"  {'─'*40}")
            for op in args.ops:
                s = single_results.get(op, {})
                d = dist_results.get(op, {})
                if s and d:
                    s_time = s.get("total_time_s", 0)
                    d_time = d.get("total_time_s", 0)
                    speedup = s_time / max(d_time, 0.001)
                    print(f"  {op:<8} {s_time:>9.2f}s {d_time:>9.2f}s {speedup:>9.2f}x")


if __name__ == "__main__":
    main()
