from __future__ import annotations

from fastapi import FastAPI

from support_triage_service.gpu import gpu_health
from support_triage_service.inference import SupportTicket, TicketTriageService


app = FastAPI(title="Support Triage CUDA Service")
service: TicketTriageService | None = None


@app.on_event("startup")
def load_service() -> None:
    global service
    service = TicketTriageService()


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "gpu": gpu_health()}


@app.post("/classify")
def classify(tickets: list[SupportTicket]) -> dict:
    if service is None:
        return {"status": "error", "message": "service not loaded"}
    return {
        "status": "ok",
        "predictions": [item.model_dump() for item in service.classify_batch(tickets)],
    }

