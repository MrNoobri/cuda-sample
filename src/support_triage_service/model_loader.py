from __future__ import annotations

import logging

import bitsandbytes as bnb
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from support_triage_service.config import settings


logger = logging.getLogger(__name__)


class ModelBundle:
    def __init__(self) -> None:
        logger.info("Loading model %s on CUDA device %s", settings.model_name, settings.cuda_device)

        torch.cuda.set_device(settings.cuda_device)

        self.tokenizer = AutoTokenizer.from_pretrained(settings.model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(
            settings.model_name,
            load_in_8bit=True,
            device_map="cuda",
            torch_dtype=torch.float16,
        )
        self.model.cuda()
        self.model.eval()

    def warmup(self) -> None:
        encoded = self.tokenizer("health check", return_tensors="pt")
        encoded = {name: tensor.cuda(non_blocking=True) for name, tensor in encoded.items()}
        with torch.no_grad():
            self.model.generate(**encoded, max_new_tokens=2)
        torch.cuda.synchronize()

