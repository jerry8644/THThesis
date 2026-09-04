# 把 ZK-style GELU 包成 PyTorch nn.Module，用來替代模型中的 GELU 並觀察誤差。

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn


@dataclass(frozen=True)
class ZkGeluQuantParams:
    step_size: float = 0.25
    scale_value: int = 16384
    scale_slope: int = 16777216
    scale_step: int = 4096
    bias: int = 1048576


class ZkSimulatedGELU(nn.Module):
    """Simulate the repo's ZK-style GELU via LUT + integer Hermite interpolation.

    Core steps:
    - Quantize input: x_int = round(x * SCALE_VALUE)
    - Shift: x_shifted = x_int + BIAS
    - Decompose: index = x_shifted // SCALE_STEP, offset = x_shifted % SCALE_STEP
    - Lookup fixed-point endpoints/slopes from LUT
    - Integer Hermite interpolation with optional remainder truncation
    - De-quantize: y = y_int / SCALE_VALUE

    Notes:
    - Uses Python integers internally (via Python loops) to avoid int64 overflow.
    - Designed for analysis; it can be slow on large tensors.
    """

    def __init__(
        self,
        lut_path: str | Path,
        params: ZkGeluQuantParams = ZkGeluQuantParams(),
        remainder_bits: Optional[int] = 32,
        clamp_index: bool = True,
    ) -> None:
        super().__init__()
        self.params = params
        self.remainder_bits = remainder_bits
        self.clamp_index = clamp_index

        # Cache Hermite basis polynomials for all possible offsets.
        # This significantly speeds up per-element simulation.
        s = int(self.params.scale_step)
        s2 = s * s
        s3 = s2 * s
        self._basis_h00: List[int] = [0] * s
        self._basis_h01: List[int] = [0] * s
        self._basis_h10: List[int] = [0] * s
        self._basis_h11: List[int] = [0] * s
        for d in range(s):
            d2 = d * d
            d3 = d2 * d
            self._basis_h00[d] = 2 * d3 - 3 * d2 * s + s3
            self._basis_h01[d] = -2 * d3 + 3 * d2 * s
            self._basis_h10[d] = d3 - 2 * d2 * s + d * s2
            self._basis_h11[d] = d3 - d2 * s

        lut_path = Path(lut_path)
        lut_obj = json.loads(lut_path.read_text(encoding="utf-8-sig"))
        if not isinstance(lut_obj, list) or len(lut_obj) == 0:
            raise ValueError(f"Invalid LUT JSON: expected non-empty list, got {type(lut_obj).__name__}")

        def _col(name: str) -> List[int]:
            out: List[int] = []
            for row in lut_obj:
                if not isinstance(row, dict) or name not in row:
                    raise ValueError(f"Invalid LUT row: missing key {name}")
                out.append(int(row[name]))
            return out

        self._v_l = _col("fixed_val_l")
        self._m_l = _col("fixed_slope_l")
        self._v_r = _col("fixed_val_r")
        self._m_r = _col("fixed_slope_r")
        self._lut_len = len(self._v_l)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        device = x.device
        dtype = x.dtype

        x_cpu = x.detach().to("cpu")
        x_np = x_cpu.numpy()
        flat = x_np.reshape(-1)

        out = np.empty_like(flat, dtype=np.float32)

        p = self.params
        scale_value = int(p.scale_value)
        scale_step = int(p.scale_step)
        bias = int(p.bias)

        # Hermite constants
        s = int(scale_step)
        s2 = s * s
        s3 = s2 * s
        s4 = s2 * s2

        mask = None
        if self.remainder_bits is not None:
            if self.remainder_bits <= 0:
                raise ValueError("remainder_bits must be positive or None")
            mask = (1 << int(self.remainder_bits)) - 1

        for i, xv in enumerate(flat.tolist()):
            # 1) quantize + shift
            val_int = int(round(float(xv) * scale_value))
            val_shifted = val_int + bias

            # 2) decompose
            index = val_shifted // scale_step
            offset = val_shifted % scale_step

            if self.clamp_index:
                if index < 0:
                    index = 0
                elif index >= self._lut_len:
                    index = self._lut_len - 1

            # 3) lookup
            v_l = self._v_l[index]
            m_l = self._m_l[index]
            v_r = self._v_r[index]
            m_r = self._m_r[index]

            # 4) integer Hermite (scaled)
            d = int(offset)
            h00 = self._basis_h00[d]
            h01 = self._basis_h01[d]
            h10_poly = self._basis_h10[d]
            h11_poly = self._basis_h11[d]

            rhs = (v_l * s * h00) + (v_r * s * h01) + (m_l * h10_poly) + (m_r * h11_poly)

            if mask is None:
                output_int = rhs // s4
            else:
                remainder = rhs % s4
                remainder_trunc = remainder & mask
                output_int = (rhs - remainder_trunc) // s4

            out[i] = np.float32(output_int / scale_value)

        out_t = torch.from_numpy(out.reshape(x_np.shape))
        out_t = out_t.to(device=device)

        # match incoming dtype if possible
        if dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            out_t = out_t.to(dtype=dtype)
        return out_t


def compute_error_stats(a: torch.Tensor, b: torch.Tensor) -> Dict[str, float]:
    """Return simple error stats between tensors a and b (same shape)."""
    diff = (a - b).detach().flatten().to("cpu", dtype=torch.float64)
    abs_diff = diff.abs()

    max_abs = float(abs_diff.max().item()) if abs_diff.numel() else float("nan")
    mean_abs = float(abs_diff.mean().item()) if abs_diff.numel() else float("nan")
    rmse = float(torch.sqrt(torch.mean(diff * diff)).item()) if diff.numel() else float("nan")

    # Percentiles via torch.quantile
    qs = torch.tensor([0.5, 0.9, 0.95, 0.99, 0.999], dtype=torch.float64)
    qv = torch.quantile(abs_diff, qs).tolist() if abs_diff.numel() else [float("nan")] * 5

    return {
        "n": float(diff.numel()),
        "max_abs": max_abs,
        "mean_abs": mean_abs,
        "rmse": rmse,
        "p50": float(qv[0]),
        "p90": float(qv[1]),
        "p95": float(qv[2]),
        "p99": float(qv[3]),
        "p999": float(qv[4]),
    }
