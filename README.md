# nuro-grove

Distributed nCPU neural ALU training using [Grove](https://swarnimjain.com/grove) + [MLX](https://github.com/ml-explore/mlx).

Train all 18+ nCPU neural ALU operations across multiple Apple Silicon Macs with zero-config distributed gradient averaging.

## Quick Start

```bash
# Train a single op (single device):
python train_alu.py --op ADD

# Train all ops:
python train_all.py

# Distributed (2 Macs):
grove run --cluster ncpu --np 2 train_alu.py --op MUL

# Benchmark:
python benchmark.py
```

## Supported Operations

| Category | Operations |
|----------|-----------|
| Arithmetic | ADD, SUB, MUL, DIV, INC, DEC |
| Logical | AND, OR, XOR |
| Shifts | SHL, SHR |
| Comparison | CMP |
| Math | SIN, COS, SQRT, EXP, LOG, ATAN2 |

## Model Architecture

Each op maps to an MLX model matching the existing nCPU PyTorch architecture:

- **NeuralFullAdder** (ADD/SUB/INC/DEC): Bit-serial 3→2, hidden=128
- **NeuralLogical** (AND/OR/XOR): Bit-pair truth table, hidden=32
- **NeuralCompare** (CMP): Flag refinement 3→3
- **NeuralShiftNet** (SHL/SHR): 37→32 bits, hidden=128
- **NeuralMultiplierNet** (MUL/DIV): Byte-pair 16→16, hidden=256
- **NeuralMathNet** (SIN/COS/etc.): Continuous approximation, hidden=128

## Output

Models saved in both formats:
- `models/{op}.safetensors` — MLX native
- `models/{op}_pytorch.pt` — PyTorch compatible (for nCPU runtime)

## Requirements

```
mlx
numpy
grove-ml  # for distributed training
```
