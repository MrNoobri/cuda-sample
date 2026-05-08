from __future__ import annotations

import subprocess
from typing import Any

import torch


def gpu_health() -> dict[str, Any]:
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.used", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=False,
    )

    return {
        "cuda_available": torch.cuda.is_available(),
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "unavailable",
        "memory_allocated_gb": (
            round(torch.cuda.memory_allocated(0) / 1024**3, 3)
            if torch.cuda.is_available()
            else 0.0
        ),
        "nvidia_smi_exit_code": result.returncode,
        "nvidia_smi_output": result.stdout.strip(),
    }

