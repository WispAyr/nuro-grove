#!/usr/bin/env python3
"""
Train ALL nCPU neural ALU operations distributed via Grove + MLX.

Coordinator mode: splits operations across workers, or trains sequentially
on a single device.

Usage:
    # Single device — all ops sequential:
    python train_all.py

    # Distributed — all ops:
    grove run --cluster ncpu --np 2 train_all.py

    # Only arithmetic + logical:
    python train_all.py --category arithmetic logical

    # Quick test:
    python train_all.py --quick
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

try:
    import mlx.core as mx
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

from train_alu import train_op, ALU_OPS, MODELS_DIR

# ── Operation Categories ──────────────────────────────────────

CATEGORIES = {
    "arithmetic": ["ADD", "SUB", "MUL", "DIV", "INC", "DEC"],
    "logical": ["AND", "OR", "XOR"],
    "shifts": ["SHL", "SHR"],
    "comparison": ["CMP"],
    "math": ["SIN", "COS", "SQRT", "EXP", "LOG", "ATAN2"],
}

# Ops sorted by training difficulty (easy first for confidence building)
TRAINING_ORDER = [
    # Trivial — perfect truth tables
    "AND", "OR", "XOR",
    # Simple bit ops
    "ADD", "SUB", "INC", "DEC",
    # Comparison
    "CMP",
    # Medium
    "SHL", "SHR",
    # Hard
    "MUL", "DIV",
    # Math approximations
    "SIN", "COS", "SQRT", "EXP", "LOG", "ATAN2",
]


def main():
    parser = argparse.ArgumentParser(description="Train all nCPU ALU ops")
    parser.add_argument("--category", nargs="+", choices=list(CATEGORIES.keys()) + ["all"],
                        default=["all"], help="Op categories to train")
    parser.add_argument("--epochs", type=int, default=200, help="Epochs per op")
    parser.add_argument("--batch-size", type=int, default=512, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--output", type=str, default=None, help="Output directory")
    parser.add_argument("--cluster", type=str, default="ncpu-alu", help="Grove cluster name")
    parser.add_argument("--quick", action="store_true", help="Quick test (20 epochs)")
    parser.add_argument("--parallel-ops", action="store_true",
                        help="Split ops across workers (else each op trained distributed)")
    args = parser.parse_args()

    if args.quick:
        args.epochs = 20

    # Initialize Grove
    rank = 0
    world_size = 1
    if HAS_GROVE:
        try:
            grove.init(cluster=args.cluster, timeout=30.0)
            rank = grove.rank
            world_size = grove.world_size
            if rank == 0:
                print(f"Grove: {world_size} workers in cluster '{args.cluster}'")
        except Exception as e:
            print(f"Grove init failed (single device): {e}")

    # Select ops
    if "all" in args.category:
        ops = [op for op in TRAINING_ORDER if op in ALU_OPS]
    else:
        ops = []
        for cat in args.category:
            ops.extend(CATEGORIES.get(cat, []))

    save_dir = Path(args.output) if args.output else MODELS_DIR

    if rank == 0:
        print(f"\n{'='*60}")
        print(f"  nCPU Distributed ALU Training — {len(ops)} operations")
        print(f"  Mode: {'parallel-ops' if args.parallel_ops else 'distributed-gradient'}")
        print(f"  Workers: {world_size}")
        print(f"  Epochs: {args.epochs}")
        print(f"  Output: {save_dir}")
        print(f"{'='*60}")

    results = {}
    t_start = time.time()

    if args.parallel_ops and world_size > 1:
        # Split operations across workers
        # Each worker trains a subset of ops (no gradient averaging)
        my_ops = [ops[i] for i in range(len(ops)) if i % world_size == rank]
        if rank == 0:
            print(f"\n  Worker assignments:")
            for w in range(world_size):
                w_ops = [ops[i] for i in range(len(ops)) if i % world_size == w]
                print(f"    Rank {w}: {', '.join(w_ops)}")

        for op in my_ops:
            result = train_op(
                op=op,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                save_dir=save_dir,
                verbose=(rank == 0),
            )
            results[op] = result

        # Gather results from all workers
        if HAS_GROVE:
            grove.barrier()
            all_results = grove.all_gather(
                mx.array([len(results)], dtype=mx.int32)
            )

    else:
        # Each op trained with distributed gradient averaging
        for i, op in enumerate(ops):
            if rank == 0:
                print(f"\n  [{i+1}/{len(ops)}] Training {op}...")

            result = train_op(
                op=op,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                save_dir=save_dir,
                verbose=(rank == 0),
            )
            results[op] = result

    elapsed = time.time() - t_start

    # Summary (rank 0 only)
    if rank == 0:
        print(f"\n{'='*60}")
        print(f"  TRAINING COMPLETE — {len(results)}/{len(ops)} operations")
        print(f"{'='*60}")
        print(f"\n  {'OP':<8} {'ACCURACY':>10} {'LOSS':>12} {'TIME':>8} {'STATUS':>10}")
        print(f"  {'─'*50}")

        total_pass = 0
        for op_name in ops:
            r = results.get(op_name)
            if r:
                acc = r["accuracy"]
                status = "✓ PASS" if acc >= 0.95 else "○ FAIR" if acc >= 0.80 else "✗ FAIL"
                if acc >= 0.95:
                    total_pass += 1
                print(f"  {op_name:<8} {acc:>10.4f} {r['loss']:>12.6f} {r['training_time_s']:>7.1f}s {status:>10}")
            else:
                print(f"  {op_name:<8} {'—':>10} {'—':>12} {'—':>8} {'SKIPPED':>10}")

        print(f"\n  Total time: {elapsed:.1f}s ({elapsed/60:.1f} min)")
        print(f"  Pass rate:  {total_pass}/{len(ops)} ({total_pass/max(1,len(ops))*100:.0f}%)")
        print(f"  Workers:    {world_size}")

        # Save combined results
        summary = {
            "total_time_s": elapsed,
            "world_size": world_size,
            "epochs": args.epochs,
            "ops_trained": len(results),
            "ops_passed": total_pass,
            "results": results,
        }
        summary_path = save_dir / "training_all_summary.json"
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2, default=str)
        print(f"\n  Summary: {summary_path}")


if __name__ == "__main__":
    main()
