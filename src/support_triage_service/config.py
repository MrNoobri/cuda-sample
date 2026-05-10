from __future__ import annotations

import os
from dataclasses import dataclass


os.environ["CUDA_HOME"] = "/usr/local/cuda"
os.environ["CUDA_VISIBLE_DEVICES"] = os.environ.get("CUDA_VISIBLE_DEVICES", "0")


@dataclass(frozen=True)
class Settings:
    model_name: str = os.environ.get("MODEL_NAME", "Qwen/Qwen2.5-1.5B-Instruct")
    max_new_tokens: int = int(os.environ.get("MAX_NEW_TOKENS", "32"))
    batch_size: int = int(os.environ.get("BATCH_SIZE", "4"))
    cuda_device: int = int(os.environ.get("CUDA_DEVICE", "0"))
    service_name: str = "support-triage-cuda-service"


settings = Settings()

