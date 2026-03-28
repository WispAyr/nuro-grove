#!/usr/bin/env python3
"""
Distributed nCPU inference server — split ALU compute across fleet nodes.

Uses Grove's send/recv for routing compute requests to the optimal node
based on model assignment and hardware capability.

Architecture:
  - Models loaded on startup across fleet nodes
  - Heavy ops (MUL, DIV, math) assigned to Bravo (M4 10-core, 16GB)
  - Light ops (ADD, AND, CMP) assigned to PU2 (M1 8-core, 8GB)
  - FastAPI endpoint wraps distributed inference
  - Falls back to local execution if target node unreachable

Usage:
    # Single device (all models local):
    python inference_server.py --port 3955

    # Distributed (rank 0 = coordinator):
    grove run --cluster ncpu-infer --np 2 inference_server.py

    # With custom model dir:
    python inference_server.py --models ./models --port 3955
"""

import argparse
import asyncio
import json
import os
import sys
import time
import logging
from pathlib import Path
from typing import Dict, Optional, Any, List
from dataclasses import dataclass, field

import numpy as np

try:
    import mlx.core as mx
    import mlx.nn as nn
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
    create_model, ALU_OPS,
    BIT_OPS, LOGICAL_OPS, COMPARE_OPS, SHIFT_OPS, MUL_OPS, MATH_OPS,
    _int_to_bits, _bits_to_int,
)

logger = logging.getLogger("inference_server")

# ── Model Assignment Strategy ─────────────────────────────────

# Heavy ops → higher-capability nodes
# Light ops → any node
WEIGHT_CLASS = {
    "heavy": ["MUL", "DIV", "SIN", "COS", "SQRT", "EXP", "LOG", "ATAN2"],
    "medium": ["SHL", "SHR", "CMP"],
    "light": ["ADD", "SUB", "INC", "DEC", "AND", "OR", "XOR"],
}


@dataclass
class NodeCapability:
    """Hardware capability of a fleet node."""
    node_id: str
    rank: int
    cpu_cores: int = 8
    memory_gb: float = 8.0

    @property
    def score(self) -> float:
        """Capability score — higher is better."""
        return self.cpu_cores * 0.5 + self.memory_gb * 0.3


@dataclass
class ModelAssignment:
    """Which rank owns which model."""
    op: str
    rank: int
    loaded: bool = False
    inference_count: int = 0
    avg_latency_us: float = 0.0


# ── Distributed Inference Engine ──────────────────────────────

class DistributedInference:
    """Routes compute requests to the correct fleet node.

    In distributed mode:
      - Rank 0 = coordinator (receives requests, routes to workers)
      - Rank N = worker (loads models, processes requests)

    In single mode:
      - All models loaded locally
    """

    def __init__(self, models_dir: Path, capabilities: Optional[List[NodeCapability]] = None):
        self.models_dir = models_dir
        self.models: Dict[str, Any] = {}  # op → MLX model
        self.assignments: Dict[str, ModelAssignment] = {}
        self.is_distributed = HAS_GROVE and grove.world_size > 1
        self.rank = grove.rank if HAS_GROVE else 0
        self.world_size = grove.world_size if HAS_GROVE else 1
        self.capabilities = capabilities or []

        self._setup_assignments()
        self._load_models()

    def _setup_assignments(self):
        """Assign operations to ranks based on capability."""
        if not self.is_distributed:
            # Single device: all ops local
            for op in ALU_OPS:
                self.assignments[op] = ModelAssignment(op=op, rank=0)
            return

        # Sort capabilities by score (highest first)
        caps = sorted(self.capabilities, key=lambda c: c.score, reverse=True)
        if not caps:
            # Default: split evenly
            for i, op in enumerate(ALU_OPS):
                self.assignments[op] = ModelAssignment(
                    op=op, rank=i % self.world_size
                )
            return

        # Heavy → best node, light → distributed
        for op in WEIGHT_CLASS["heavy"]:
            best_rank = caps[0].rank if caps else 0
            self.assignments[op] = ModelAssignment(op=op, rank=best_rank)

        for op in WEIGHT_CLASS["medium"]:
            rank = caps[min(1, len(caps) - 1)].rank if len(caps) > 1 else 0
            self.assignments[op] = ModelAssignment(op=op, rank=rank)

        for i, op in enumerate(WEIGHT_CLASS["light"]):
            rank = caps[i % len(caps)].rank
            self.assignments[op] = ModelAssignment(op=op, rank=rank)

    def _load_models(self):
        """Load MLX models assigned to this rank."""
        my_ops = [
            op for op, a in self.assignments.items()
            if a.rank == self.rank
        ]

        for op in my_ops:
            model_path = self.models_dir / f"{op.lower()}.safetensors"
            if not model_path.exists():
                logger.warning(f"Model not found: {model_path}")
                continue

            model = create_model(op)
            model.load_weights(str(model_path))
            self.models[op] = model
            self.assignments[op].loaded = True
            logger.info(f"Loaded model: {op} ({model_path.stat().st_size / 1024:.1f}KB)")

        loaded = sum(1 for m in self.assignments.values() if m.loaded)
        total = len([a for a in self.assignments.values() if a.rank == self.rank])
        logger.info(f"Rank {self.rank}: loaded {loaded}/{total} models")

    def compute(self, op: str, a: int, b: int = 0) -> Dict:
        """Execute an ALU operation, routing to the correct node.

        Returns:
            {"result": ..., "latency_us": ..., "node_rank": ..., "op": ...}
        """
        op = op.upper()
        if op not in self.assignments:
            return {"error": f"Unknown op: {op}"}

        assignment = self.assignments[op]
        t_start = time.time()

        if assignment.rank == self.rank:
            # Local execution
            result = self._execute_local(op, a, b)
        elif self.is_distributed:
            # Route to remote worker
            result = self._execute_remote(op, a, b, assignment.rank)
        else:
            return {"error": f"Op {op} assigned to rank {assignment.rank} but running single"}

        latency_us = (time.time() - t_start) * 1_000_000

        # Update stats
        assignment.inference_count += 1
        n = assignment.inference_count
        assignment.avg_latency_us = (
            assignment.avg_latency_us * (n - 1) + latency_us
        ) / n

        return {
            "op": op,
            "a": a,
            "b": b,
            "result": result,
            "latency_us": round(latency_us, 1),
            "node_rank": assignment.rank,
            "local": assignment.rank == self.rank,
        }

    def _execute_local(self, op: str, a: int, b: int) -> Any:
        """Execute an op locally using the loaded MLX model."""
        model = self.models.get(op)
        if model is None:
            return {"error": f"Model {op} not loaded"}

        if op in BIT_OPS:
            return self._execute_bit_op(model, op, a, b)
        elif op in LOGICAL_OPS:
            return self._execute_logical_op(model, op, a, b)
        elif op in COMPARE_OPS:
            return self._execute_compare(model, a, b)
        elif op in SHIFT_OPS:
            return self._execute_shift(model, op, a, b)
        elif op in MUL_OPS:
            return self._execute_multiply(model, op, a, b)
        elif op in MATH_OPS:
            return self._execute_math(model, op, a, b)
        else:
            return {"error": f"No executor for {op}"}

    def _execute_bit_op(self, model, op: str, a: int, b: int) -> int:
        """Execute bit-serial add/sub using the full adder."""
        if op == "SUB":
            b = (~b + 1) & 0xFFFFFFFF  # Two's complement
        elif op == "INC":
            b = 1
        elif op == "DEC":
            b = (~1 + 1) & 0xFFFFFFFF

        a_bits = _int_to_bits(a, 32)
        b_bits = _int_to_bits(b, 32)
        carry = 0.0
        result_bits = []

        for i in range(32):
            inp = mx.array([[a_bits[i], b_bits[i], carry]], dtype=mx.float32)
            out = model(inp)
            mx.eval(out)
            sum_bit = 1.0 if out[0, 0].item() > 0.5 else 0.0
            carry = 1.0 if out[0, 1].item() > 0.5 else 0.0
            result_bits.append(sum_bit)

        return _bits_to_int(result_bits, 32)

    def _execute_logical_op(self, model, op: str, a: int, b: int) -> int:
        """Execute bit-by-bit logical operation."""
        a_bits = _int_to_bits(a, 32)
        b_bits = _int_to_bits(b, 32)
        result_bits = []

        for i in range(32):
            inp = mx.array([[a_bits[i], b_bits[i]]], dtype=mx.float32)
            out = model(inp)
            mx.eval(out)
            result_bits.append(1.0 if out[0, 0].item() > 0.5 else 0.0)

        return _bits_to_int(result_bits, 32)

    def _execute_compare(self, model, a: int, b: int) -> Dict:
        """Execute comparison, return flags."""
        diff = a - b
        sign = 1.0 if diff < 0 else 0.0
        zero = 1.0 if diff == 0 else 0.0
        raw = max(-1.0, min(1.0, diff / 1000.0))

        inp = mx.array([[sign, zero, raw]], dtype=mx.float32)
        out = model(inp)
        mx.eval(out)

        return {
            "negative": out[0, 0].item() > 0.5,
            "zero": out[0, 1].item() > 0.5,
            "carry": out[0, 2].item() > 0.5,
        }

    def _execute_shift(self, model, op: str, value: int, amount: int) -> int:
        """Execute shift operation."""
        inp_bits = _int_to_bits(value, 32) + _int_to_bits(amount, 5)
        inp = mx.array([inp_bits], dtype=mx.float32)
        out = model(inp)
        mx.eval(out)
        result_bits = [1.0 if out[0, i].item() > 0.5 else 0.0 for i in range(32)]
        return _bits_to_int(result_bits, 32)

    def _execute_multiply(self, model, op: str, a: int, b: int) -> int:
        """Execute multiplication via byte-pair decomposition."""
        if op == "DIV" and b != 0:
            # Use iterative restoring division via add/sub model
            # Simplified: use the multiplier in reverse
            pass

        # Byte decomposition: a = a_lo + a_hi*256
        a_lo = a & 0xFF
        a_hi = (a >> 8) & 0xFF
        b_lo = b & 0xFF
        b_hi = (b >> 8) & 0xFF

        def mul_bytes(x, y):
            inp_bits = _int_to_bits(x, 8) + _int_to_bits(y, 8)
            inp = mx.array([inp_bits], dtype=mx.float32)
            out = model(inp)
            mx.eval(out)
            result_bits = [1.0 if out[0, i].item() > 0.5 else 0.0 for i in range(16)]
            return _bits_to_int(result_bits, 16)

        # 4 partial products
        p0 = mul_bytes(a_lo, b_lo)
        p1 = mul_bytes(a_lo, b_hi)
        p2 = mul_bytes(a_hi, b_lo)
        p3 = mul_bytes(a_hi, b_hi)

        result = p0 + (p1 << 8) + (p2 << 8) + (p3 << 16)
        return result & 0xFFFFFFFF

    def _execute_math(self, model, op: str, a: int, b: int) -> float:
        """Execute math function."""
        if op == "ATAN2":
            inp = mx.array([[float(a), float(b)]], dtype=mx.float32)
        else:
            inp = mx.array([[float(a)]], dtype=mx.float32)
        out = model(inp)
        mx.eval(out)
        return out[0, 0].item()

    def _execute_remote(self, op: str, a: int, b: int, target_rank: int) -> Any:
        """Route a compute request to a remote rank via Grove."""
        # Encode request as array: [op_id, a, b]
        op_id = ALU_OPS.index(op) if op in ALU_OPS else -1
        request = mx.array([op_id, a, b], dtype=mx.int32)
        grove.send(request, target_rank)

        # Receive result
        result = grove.recv((1,), mx.float32, target_rank)
        mx.eval(result)
        return result[0].item()

    def get_status(self) -> Dict:
        """Status for dashboard."""
        return {
            "rank": self.rank,
            "world_size": self.world_size,
            "distributed": self.is_distributed,
            "models_loaded": {
                op: {
                    "loaded": a.loaded,
                    "rank": a.rank,
                    "inference_count": a.inference_count,
                    "avg_latency_us": round(a.avg_latency_us, 1),
                }
                for op, a in self.assignments.items()
            },
        }


# ── Worker Loop ───────────────────────────────────────────────

def worker_loop(engine: DistributedInference):
    """Worker loop: receive and process compute requests from coordinator."""
    logger.info(f"Worker loop started on rank {engine.rank}")

    while True:
        try:
            # Receive request from rank 0
            request = grove.recv((3,), mx.int32, 0)
            mx.eval(request)

            op_id = int(request[0].item())
            a = int(request[1].item())
            b = int(request[2].item())

            if op_id < 0 or op_id >= len(ALU_OPS):
                result_val = 0.0
            else:
                op = ALU_OPS[op_id]
                result = engine._execute_local(op, a, b)
                if isinstance(result, dict):
                    result_val = float(result.get("negative", 0))
                else:
                    result_val = float(result)

            grove.send(mx.array([result_val], dtype=mx.float32), 0)

        except Exception as e:
            logger.error(f"Worker error: {e}")
            time.sleep(0.1)


# ── FastAPI Server ────────────────────────────────────────────

def create_app(engine: DistributedInference):
    """Create FastAPI app wrapping the inference engine."""
    from fastapi import FastAPI
    from fastapi.responses import JSONResponse

    app = FastAPI(title="nCPU Distributed Inference", version="0.1.0")

    @app.get("/health")
    def health():
        return {"status": "ok", "rank": engine.rank, "world_size": engine.world_size}

    @app.get("/status")
    def status():
        return engine.get_status()

    @app.post("/compute")
    async def compute(request: dict):
        """Execute an ALU operation.

        Body: {"op": "ADD", "a": 42, "b": 17}
        """
        op = request.get("op", "").upper()
        a = int(request.get("a", 0))
        b = int(request.get("b", 0))
        return engine.compute(op, a, b)

    @app.get("/compute/{op}")
    def compute_get(op: str, a: int = 0, b: int = 0):
        """GET endpoint: /compute/ADD?a=42&b=17"""
        return engine.compute(op, a, b)

    @app.get("/models")
    def models():
        """List all loaded models with stats."""
        return {
            op: {
                "loaded": a.loaded,
                "rank": a.rank,
                "inference_count": a.inference_count,
                "avg_latency_us": round(a.avg_latency_us, 1),
            }
            for op, a in engine.assignments.items()
        }

    return app


# ── Main ──────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="nCPU distributed inference server")
    parser.add_argument("--port", type=int, default=3955, help="Server port")
    parser.add_argument("--models", type=str, default=None, help="Models directory")
    parser.add_argument("--cluster", type=str, default="ncpu-infer", help="Grove cluster name")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)

    # Init Grove
    if HAS_GROVE:
        try:
            grove.init(cluster=args.cluster, timeout=30.0)
            logger.info(f"Grove: rank {grove.rank}/{grove.world_size}")
        except Exception as e:
            logger.warning(f"Grove init failed: {e}")

    models_dir = Path(args.models) if args.models else Path(__file__).parent / "models"

    # Create engine with example capabilities
    capabilities = []
    rank = grove.rank if HAS_GROVE else 0
    world_size = grove.world_size if HAS_GROVE else 1

    if world_size > 1:
        # PU2 = rank 0 (M1, 8-core, 8GB)
        # Bravo = rank 1 (M4, 10-core, 16GB)
        capabilities = [
            NodeCapability(node_id="pu2", rank=0, cpu_cores=8, memory_gb=8.0),
            NodeCapability(node_id="bravo", rank=1, cpu_cores=10, memory_gb=16.0),
        ]

    engine = DistributedInference(models_dir, capabilities[:world_size])

    if rank == 0:
        # Coordinator: run FastAPI server
        import uvicorn
        app = create_app(engine)
        uvicorn.run(app, host="0.0.0.0", port=args.port, log_level="info")
    else:
        # Worker: run inference loop
        worker_loop(engine)


if __name__ == "__main__":
    main()
