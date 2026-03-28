#!/usr/bin/env python3
"""
Distributed nCPU ALU training using Grove + MLX.

Trains a single neural ALU operation (ADD, MUL, etc.) across multiple
Apple Silicon Macs using Grove's gradient averaging.

Architecture matches existing nCPU models:
  - NeuralFullAdder: bit-serial adder (3→2, hidden=128)
  - NeuralLogical: truth table lookup (per-bit)
  - NeuralCompare: flag refinement (3→3)
  - NeuralShift: shift/index/validity networks

But implemented in MLX for Apple Silicon native training, with
PyTorch export for nCPU runtime compatibility.

Usage:
    # Single device:
    python train_alu.py --op ADD

    # Distributed via Grove:
    grove run --cluster ncpu --np 2 train_alu.py --op MUL

    # All ops sequentially:
    python train_alu.py --op ALL
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    HAS_MLX = True
except ImportError:
    HAS_MLX = False
    print("ERROR: mlx not installed. Run: pip install mlx")
    sys.exit(1)

try:
    import grove
    HAS_GROVE = True
except ImportError:
    HAS_GROVE = False

# ── Constants ─────────────────────────────────────────────────

NCPU_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = NCPU_ROOT / "grove-training" / "models"
PYTORCH_MODELS_DIR = NCPU_ROOT / "models" / "alu"

# ALU operations we can train
ALU_OPS = [
    "ADD", "SUB", "MUL", "DIV",
    "AND", "OR", "XOR",
    "SHL", "SHR",
    "INC", "DEC",
    "CMP",
    "SIN", "COS", "SQRT", "EXP", "LOG", "ATAN2",
]

# Ops that work on bits (use NeuralFullAdder architecture)
BIT_OPS = {"ADD", "SUB", "INC", "DEC"}
# Ops that use truth tables
LOGICAL_OPS = {"AND", "OR", "XOR"}
# Comparison op
COMPARE_OPS = {"CMP"}
# Shift ops
SHIFT_OPS = {"SHL", "SHR"}
# Math ops (floating point approximation)
MATH_OPS = {"SIN", "COS", "SQRT", "EXP", "LOG", "ATAN2"}
# Multiplication (special LUT approach)
MUL_OPS = {"MUL", "DIV"}


# ── MLX Model Definitions ────────────────────────────────────

class MLXFullAdder(nn.Module):
    """Bit-level full adder in MLX. Matches NeuralFullAdder architecture.

    Input:  (bit_a, bit_b, carry_in) — 3 floats
    Output: (sum_bit, carry_out)     — 2 floats
    """

    def __init__(self, hidden_dim: int = 128):
        super().__init__()
        self.layers = [
            nn.Linear(3, hidden_dim),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Linear(hidden_dim // 2, 2),
        ]

    def __call__(self, x):
        x = nn.relu(self.layers[0](x))
        x = nn.relu(self.layers[1](x))
        x = mx.sigmoid(self.layers[2](x))
        return x


class MLXLogicalGate(nn.Module):
    """Neural truth table for a single logical op (AND/OR/XOR).

    Input:  (bit_a, bit_b) — 2 floats
    Output: (result_bit)   — 1 float
    """

    def __init__(self, hidden_dim: int = 32):
        super().__init__()
        self.layers = [
            nn.Linear(2, hidden_dim),
            nn.Linear(hidden_dim, 1),
        ]

    def __call__(self, x):
        x = nn.relu(self.layers[0](x))
        x = mx.sigmoid(self.layers[1](x))
        return x


class MLXCompare(nn.Module):
    """Comparison refinement: (sign, zero, raw_diff) → (N, Z, C) flags.

    Matches NeuralCompare architecture.
    """

    def __init__(self):
        super().__init__()
        self.refine = nn.Linear(3, 3)

    def __call__(self, x):
        return mx.sigmoid(self.refine(x))


class MLXShiftNet(nn.Module):
    """Neural shift network. Predicts output bits given input bits + shift amount.

    Input:  32 input bits + 5 shift amount bits = 37
    Output: 32 output bits
    """

    def __init__(self, hidden_dim: int = 128):
        super().__init__()
        self.layers = [
            nn.Linear(37, hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Linear(hidden_dim, 32),
        ]

    def __call__(self, x):
        x = nn.relu(self.layers[0](x))
        x = nn.relu(self.layers[1](x))
        x = mx.sigmoid(self.layers[2](x))
        return x


class MLXMultiplierNet(nn.Module):
    """Byte-pair multiplier. Input: 16 bits (8+8), Output: 16 product bits.

    For 32-bit multiplication, decompose into 4 byte-pair lookups.
    """

    def __init__(self, hidden_dim: int = 256):
        super().__init__()
        self.layers = [
            nn.Linear(16, hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Linear(hidden_dim, 16),
        ]

    def __call__(self, x):
        x = nn.relu(self.layers[0](x))
        x = nn.relu(self.layers[1](x))
        x = mx.sigmoid(self.layers[2](x))
        return x


class MLXMathNet(nn.Module):
    """Neural approximation of math functions (SIN, COS, SQRT, etc.).

    Input:  normalized float value(s)
    Output: function result
    """

    def __init__(self, input_dim: int = 1, hidden_dim: int = 128):
        super().__init__()
        self.layers = [
            nn.Linear(input_dim, hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Linear(hidden_dim // 2, 1),
        ]

    def __call__(self, x):
        x = nn.relu(self.layers[0](x))
        x = nn.relu(self.layers[1](x))
        x = nn.relu(self.layers[2](x))
        return self.layers[3](x)  # No activation — raw output


# ── Data Generation ───────────────────────────────────────────

def _int_to_bits(value: int, nbits: int = 32) -> list:
    """Convert integer to bit list (LSB first)."""
    bits = []
    for i in range(nbits):
        bits.append(float((value >> i) & 1))
    return bits


def _bits_to_int(bits: list, nbits: int = 32) -> int:
    """Convert bit list (LSB first) to integer."""
    result = 0
    for i in range(min(nbits, len(bits))):
        if bits[i] > 0.5:
            result |= (1 << i)
    if nbits == 32 and result >= 0x80000000:
        result -= 0x100000000
    return result


def generate_adder_data(n_samples: int = 50000) -> Tuple[mx.array, mx.array]:
    """Generate (bit_a, bit_b, carry_in) → (sum, carry_out) training data.

    Exhaustive for all 8 combinations of 1-bit inputs, then replicated
    with slight variations for gradient stability.
    """
    # All 8 possible 1-bit combinations
    truth = [
        # (a, b, cin) → (sum, cout)
        ([0, 0, 0], [0, 0]),
        ([0, 0, 1], [1, 0]),
        ([0, 1, 0], [1, 0]),
        ([0, 1, 1], [0, 1]),
        ([1, 0, 0], [1, 0]),
        ([1, 0, 1], [0, 1]),
        ([1, 1, 0], [0, 1]),
        ([1, 1, 1], [1, 1]),
    ]

    # Replicate to get enough samples for stable training
    reps = n_samples // 8
    inputs = []
    targets = []
    for _ in range(reps):
        for inp, tgt in truth:
            inputs.append(inp)
            targets.append(tgt)

    return mx.array(inputs, dtype=mx.float32), mx.array(targets, dtype=mx.float32)


def generate_logical_data(op: str, n_samples: int = 50000) -> Tuple[mx.array, mx.array]:
    """Generate bit-pair → result training data for AND/OR/XOR."""
    truth_tables = {
        "AND": {(0, 0): 0, (0, 1): 0, (1, 0): 0, (1, 1): 1},
        "OR":  {(0, 0): 0, (0, 1): 1, (1, 0): 1, (1, 1): 1},
        "XOR": {(0, 0): 0, (0, 1): 1, (1, 0): 1, (1, 1): 0},
    }
    table = truth_tables[op]
    reps = n_samples // 4
    inputs = []
    targets = []
    for _ in range(reps):
        for (a, b), result in table.items():
            inputs.append([float(a), float(b)])
            targets.append([float(result)])

    return mx.array(inputs, dtype=mx.float32), mx.array(targets, dtype=mx.float32)


def generate_compare_data(n_samples: int = 50000) -> Tuple[mx.array, mx.array]:
    """Generate comparison training data: (sign, zero, raw) → (N, Z, C) flags."""
    np.random.seed(42)
    inputs = []
    targets = []
    for _ in range(n_samples):
        a = np.random.randint(-1000, 1000)
        b = np.random.randint(-1000, 1000)
        diff = a - b

        sign = 1.0 if diff < 0 else 0.0
        zero = 1.0 if diff == 0 else 0.0
        raw = max(-1.0, min(1.0, diff / 1000.0))

        n_flag = 1.0 if diff < 0 else 0.0
        z_flag = 1.0 if diff == 0 else 0.0
        c_flag = 1.0 if a >= b else 0.0

        inputs.append([sign, zero, raw])
        targets.append([n_flag, z_flag, c_flag])

    return mx.array(inputs, dtype=mx.float32), mx.array(targets, dtype=mx.float32)


def generate_shift_data(op: str, n_samples: int = 50000) -> Tuple[mx.array, mx.array]:
    """Generate shift training data: (32 bits + 5 shift bits) → 32 result bits."""
    np.random.seed(42)
    inputs = []
    targets = []
    for _ in range(n_samples):
        value = np.random.randint(0, 2**32)
        amount = np.random.randint(0, 32)

        if op == "SHL":
            result = (value << amount) & 0xFFFFFFFF
        else:  # SHR
            result = value >> amount

        inp_bits = _int_to_bits(value, 32) + _int_to_bits(amount, 5)
        out_bits = _int_to_bits(result, 32)

        inputs.append(inp_bits)
        targets.append(out_bits)

    return mx.array(inputs, dtype=mx.float32), mx.array(targets, dtype=mx.float32)


def generate_multiplier_data(n_samples: int = 65536) -> Tuple[mx.array, mx.array]:
    """Generate byte-pair multiplication data: (8+8 bits) → 16 product bits."""
    inputs = []
    targets = []
    # Exhaustive: all 256x256 byte pairs
    for a in range(256):
        for b in range(256):
            product = a * b
            inp_bits = _int_to_bits(a, 8) + _int_to_bits(b, 8)
            out_bits = _int_to_bits(product, 16)
            inputs.append(inp_bits)
            targets.append(out_bits)

    return mx.array(inputs, dtype=mx.float32), mx.array(targets, dtype=mx.float32)


def generate_math_data(op: str, n_samples: int = 50000) -> Tuple[mx.array, mx.array]:
    """Generate math function training data."""
    np.random.seed(42)

    if op == "SIN":
        x = np.random.uniform(-np.pi, np.pi, n_samples)
        y = np.sin(x)
    elif op == "COS":
        x = np.random.uniform(-np.pi, np.pi, n_samples)
        y = np.cos(x)
    elif op == "SQRT":
        x = np.random.uniform(0, 100, n_samples)
        y = np.sqrt(x)
    elif op == "EXP":
        x = np.random.uniform(-5, 5, n_samples)
        y = np.exp(x)
    elif op == "LOG":
        x = np.random.uniform(0.01, 100, n_samples)
        y = np.log(x)
    elif op == "ATAN2":
        # Two inputs for atan2
        xy = np.random.uniform(-10, 10, (n_samples, 2))
        x = xy
        y = np.arctan2(xy[:, 0], xy[:, 1])
    else:
        raise ValueError(f"Unknown math op: {op}")

    if op == "ATAN2":
        inputs = mx.array(x, dtype=mx.float32)
    else:
        inputs = mx.array(x.reshape(-1, 1), dtype=mx.float32)
    targets = mx.array(y.reshape(-1, 1), dtype=mx.float32)

    return inputs, targets


# ── Training ──────────────────────────────────────────────────

def create_model(op: str):
    """Create the appropriate MLX model for an ALU operation."""
    if op in BIT_OPS:
        return MLXFullAdder(hidden_dim=128)
    elif op in LOGICAL_OPS:
        return MLXLogicalGate(hidden_dim=32)
    elif op in COMPARE_OPS:
        return MLXCompare()
    elif op in SHIFT_OPS:
        return MLXShiftNet(hidden_dim=128)
    elif op in MUL_OPS:
        return MLXMultiplierNet(hidden_dim=256)
    elif op in MATH_OPS:
        input_dim = 2 if op == "ATAN2" else 1
        return MLXMathNet(input_dim=input_dim, hidden_dim=128)
    else:
        raise ValueError(f"Unknown op: {op}")


def generate_data(op: str, n_samples: int = 50000) -> Tuple[mx.array, mx.array]:
    """Generate training data for an ALU operation."""
    if op in BIT_OPS:
        return generate_adder_data(n_samples)
    elif op in LOGICAL_OPS:
        return generate_logical_data(op, n_samples)
    elif op in COMPARE_OPS:
        return generate_compare_data(n_samples)
    elif op in SHIFT_OPS:
        return generate_shift_data(op, n_samples)
    elif op in MUL_OPS:
        return generate_multiplier_data()  # exhaustive
    elif op in MATH_OPS:
        return generate_math_data(op, n_samples)
    else:
        raise ValueError(f"Unknown op: {op}")


def train_op(
    op: str,
    epochs: int = 200,
    batch_size: int = 512,
    lr: float = 1e-3,
    save_dir: Optional[Path] = None,
    verbose: bool = True,
) -> Dict:
    """Train a single ALU operation.

    Returns dict with accuracy, loss, timing info.
    """
    if save_dir is None:
        save_dir = MODELS_DIR

    save_dir.mkdir(parents=True, exist_ok=True)

    is_distributed = HAS_GROVE and grove.world_size > 1
    rank = grove.rank if HAS_GROVE else 0
    world_size = grove.world_size if HAS_GROVE else 1

    if verbose and rank == 0:
        mode = f"distributed (rank {rank}/{world_size})" if is_distributed else "single device"
        print(f"\n{'='*60}")
        print(f"  Training: {op} — {mode}")
        print(f"{'='*60}")

    # Create model and data
    model = create_model(op)
    inputs, targets = generate_data(op)

    n_samples = inputs.shape[0]
    if verbose and rank == 0:
        print(f"  Samples: {n_samples:,}")
        print(f"  Epochs: {epochs}, Batch: {batch_size}, LR: {lr}")

    # Loss function depends on op type
    is_binary = op in (BIT_OPS | LOGICAL_OPS | SHIFT_OPS | MUL_OPS)

    def loss_fn(model, x, y):
        pred = model(x)
        if is_binary:
            return mx.mean(nn.losses.binary_cross_entropy(pred, y, reduction="none"))
        else:
            return mx.mean((pred - y) ** 2)  # MSE for continuous outputs

    loss_and_grad_fn = nn.value_and_grad(model, loss_fn)
    optimizer = optim.Adam(learning_rate=lr)

    # Training loop
    t_start = time.time()
    best_loss = float("inf")
    best_accuracy = 0.0
    history = []

    for epoch in range(epochs):
        # Shuffle
        perm = mx.array(np.random.permutation(n_samples))
        epoch_loss = 0.0
        n_batches = 0

        for start in range(0, n_samples, batch_size):
            end = min(start + batch_size, n_samples)
            idx = perm[start:end]
            batch_x = inputs[idx]
            batch_y = targets[idx]

            loss, grads = loss_and_grad_fn(model, batch_x, batch_y)

            # Distributed gradient averaging
            if is_distributed:
                grads = grove.average_gradients(grads)

            optimizer.update(model, grads)
            mx.eval(model.parameters(), optimizer.state)

            epoch_loss += loss.item()
            n_batches += 1

        avg_loss = epoch_loss / max(1, n_batches)

        # Evaluate accuracy every 10 epochs
        if epoch % 10 == 0 or epoch == epochs - 1:
            pred = model(inputs)

            if is_binary:
                pred_bits = (pred > 0.5).astype(mx.float32)
                correct = mx.all(pred_bits == targets, axis=-1)
                accuracy = mx.mean(correct.astype(mx.float32)).item()
            else:
                # For continuous: measure within tolerance
                tolerance = 0.01
                close = mx.abs(pred - targets) < tolerance
                accuracy = mx.mean(close.astype(mx.float32)).item()

            if avg_loss < best_loss:
                best_loss = avg_loss

            if accuracy > best_accuracy:
                best_accuracy = accuracy

            if verbose and rank == 0:
                elapsed = time.time() - t_start
                print(
                    f"  [{epoch:4d}/{epochs}] loss={avg_loss:.6f} "
                    f"acc={accuracy:.4f} best={best_accuracy:.4f} "
                    f"({elapsed:.1f}s)"
                )

            history.append({
                "epoch": epoch,
                "loss": avg_loss,
                "accuracy": accuracy,
            })

            # Early stopping at 100%
            if best_accuracy >= 0.9999:
                if verbose and rank == 0:
                    print(f"  ✓ Perfect accuracy at epoch {epoch}")
                break

    elapsed = time.time() - t_start

    # Save model (rank 0 only in distributed mode)
    if rank == 0:
        # Save MLX weights
        mlx_path = save_dir / f"{op.lower()}.safetensors"
        model.save_weights(str(mlx_path))

        # Export to PyTorch format
        pytorch_path = _export_to_pytorch(model, op, save_dir)

        if verbose:
            print(f"\n  RESULTS for {op}:")
            print(f"    Best accuracy:  {best_accuracy:.4f}")
            print(f"    Best loss:      {best_loss:.6f}")
            print(f"    Training time:  {elapsed:.1f}s")
            print(f"    MLX model:      {mlx_path}")
            if pytorch_path:
                print(f"    PyTorch model:  {pytorch_path}")

    # Sync all workers
    if is_distributed:
        grove.barrier()

    return {
        "op": op,
        "accuracy": best_accuracy,
        "loss": best_loss,
        "training_time_s": elapsed,
        "epochs_trained": epoch + 1,
        "distributed": is_distributed,
        "world_size": world_size,
        "history": history,
    }


# ── PyTorch Export ────────────────────────────────────────────

def _export_to_pytorch(model, op: str, save_dir: Path) -> Optional[Path]:
    """Export MLX model weights to PyTorch .pt format.

    Maps MLX layer weights to the matching PyTorch architecture.
    """
    try:
        import torch
        import torch.nn as torch_nn
    except ImportError:
        return None

    weights = dict(model.parameters())

    pytorch_path = save_dir / f"{op.lower()}_pytorch.pt"

    # Build corresponding PyTorch state dict
    state_dict = {}

    if op in BIT_OPS:
        # MLXFullAdder → NeuralFullAdder
        state_dict["full_adder.0.weight"] = _mx_to_torch(weights["layers"][0]["weight"])
        state_dict["full_adder.0.bias"] = _mx_to_torch(weights["layers"][0]["bias"])
        state_dict["full_adder.2.weight"] = _mx_to_torch(weights["layers"][1]["weight"])
        state_dict["full_adder.2.bias"] = _mx_to_torch(weights["layers"][1]["bias"])
        state_dict["full_adder.4.weight"] = _mx_to_torch(weights["layers"][2]["weight"])
        state_dict["full_adder.4.bias"] = _mx_to_torch(weights["layers"][2]["bias"])

    elif op in LOGICAL_OPS:
        state_dict["layers.0.weight"] = _mx_to_torch(weights["layers"][0]["weight"])
        state_dict["layers.0.bias"] = _mx_to_torch(weights["layers"][0]["bias"])
        state_dict["layers.1.weight"] = _mx_to_torch(weights["layers"][1]["weight"])
        state_dict["layers.1.bias"] = _mx_to_torch(weights["layers"][1]["bias"])

    elif op in COMPARE_OPS:
        state_dict["refine.weight"] = _mx_to_torch(weights["refine"]["weight"])
        state_dict["refine.bias"] = _mx_to_torch(weights["refine"]["bias"])

    elif op in SHIFT_OPS:
        for i in range(3):
            state_dict[f"layers.{i}.weight"] = _mx_to_torch(weights["layers"][i]["weight"])
            state_dict[f"layers.{i}.bias"] = _mx_to_torch(weights["layers"][i]["bias"])

    elif op in MUL_OPS:
        for i in range(3):
            state_dict[f"layers.{i}.weight"] = _mx_to_torch(weights["layers"][i]["weight"])
            state_dict[f"layers.{i}.bias"] = _mx_to_torch(weights["layers"][i]["bias"])

    elif op in MATH_OPS:
        for i in range(4):
            state_dict[f"layers.{i}.weight"] = _mx_to_torch(weights["layers"][i]["weight"])
            state_dict[f"layers.{i}.bias"] = _mx_to_torch(weights["layers"][i]["bias"])

    torch.save(state_dict, str(pytorch_path))
    return pytorch_path


def _mx_to_torch(mx_array):
    """Convert MLX array to PyTorch tensor."""
    import torch
    return torch.tensor(np.array(mx_array))


# ── Main ──────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Train nCPU ALU ops with Grove + MLX")
    parser.add_argument("--op", required=True, help=f"Operation to train: {', '.join(ALU_OPS)} or ALL")
    parser.add_argument("--epochs", type=int, default=200, help="Training epochs (default: 200)")
    parser.add_argument("--batch-size", type=int, default=512, help="Batch size (default: 512)")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate (default: 1e-3)")
    parser.add_argument("--output", type=str, default=None, help="Output directory")
    parser.add_argument("--cluster", type=str, default="ncpu-alu", help="Grove cluster name")
    parser.add_argument("--quiet", action="store_true", help="Minimal output")
    args = parser.parse_args()

    # Initialize Grove if available
    if HAS_GROVE:
        try:
            world = grove.init(cluster=args.cluster, timeout=30.0)
            print(f"Grove: rank {grove.rank}/{grove.world_size}")
        except Exception as e:
            print(f"Grove init failed (single device mode): {e}")

    save_dir = Path(args.output) if args.output else MODELS_DIR

    ops = ALU_OPS if args.op.upper() == "ALL" else [args.op.upper()]

    results = {}
    for op in ops:
        if op not in ALU_OPS:
            print(f"Unknown op: {op}, skipping")
            continue

        result = train_op(
            op=op,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            save_dir=save_dir,
            verbose=not args.quiet,
        )
        results[op] = result

    # Save summary
    rank = grove.rank if HAS_GROVE else 0
    if rank == 0:
        summary_path = save_dir / "training_summary.json"
        with open(summary_path, "w") as f:
            json.dump(results, f, indent=2, default=str)
        print(f"\nSummary saved to {summary_path}")


if __name__ == "__main__":
    main()
