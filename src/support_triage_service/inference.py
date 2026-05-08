from __future__ import annotations

import time
from typing import Literal

import torch
from pydantic import BaseModel, Field

from support_triage_service.config import settings
from support_triage_service.model_loader import ModelBundle


QueueName = Literal["billing", "account", "technical", "escalation"]


class SupportTicket(BaseModel):
    ticket_id: str
    customer_tier: str = Field(default="free")
    subject: str
    body: str


class TriagePrediction(BaseModel):
    ticket_id: str
    queue: QueueName
    raw_text: str
    latency_ms: float


class TicketTriageService:
    def __init__(self) -> None:
        self.bundle = ModelBundle()
        self.bundle.warmup()

    def classify_batch(self, tickets: list[SupportTicket]) -> list[TriagePrediction]:
        started = time.perf_counter()
        prompts = [self._format_prompt(ticket) for ticket in tickets]
        encoded = self.bundle.tokenizer(
            prompts,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )
        encoded = {name: tensor.cuda(non_blocking=True) for name, tensor in encoded.items()}

        with torch.no_grad():
            outputs = self.bundle.model.generate(
                **encoded,
                max_new_tokens=settings.max_new_tokens,
                do_sample=False,
            )

        predictions: list[TriagePrediction] = []
        for ticket, output in zip(tickets, outputs):
            text = self.bundle.tokenizer.decode(output, skip_special_tokens=True)
            predictions.append(
                TriagePrediction(
                    ticket_id=ticket.ticket_id,
                    queue=self._parse_queue(text),
                    raw_text=text,
                    latency_ms=round((time.perf_counter() - started) * 1000, 2),
                )
            )
        return predictions

    def _format_prompt(self, ticket: SupportTicket) -> str:
        return (
            "You are an internal support-routing classifier. "
            "Choose exactly one queue from billing, account, technical, escalation.\n\n"
            f"Customer tier: {ticket.customer_tier}\n"
            f"Subject: {ticket.subject}\n"
            f"Body: {ticket.body}\n"
            "Queue:"
        )

    def _parse_queue(self, text: str) -> QueueName:
        lowered = text.lower()
        for queue in ("billing", "account", "technical", "escalation"):
            if queue in lowered:
                return queue
        return "technical"

