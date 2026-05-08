import json
import logging

from support_triage_service.inference import SupportTicket, TicketTriageService
from support_triage_service.gpu import gpu_health


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("support-triage-app")


def main() -> None:
    service = TicketTriageService()
    tickets = [
        SupportTicket(
            ticket_id="ent-10422",
            customer_tier="enterprise",
            subject="Production API failures after renewal",
            body="Our production API began returning 503 errors right after our invoice renewal was processed.",
        ),
        SupportTicket(
            ticket_id="free-8841",
            customer_tier="free",
            subject="Cannot access dashboard",
            body="I reset my password but still cannot sign in to the dashboard.",
        ),
    ]

    logger.info("GPU health: %s", json.dumps(gpu_health()))
    predictions = service.classify_batch(tickets)
    for prediction in predictions:
        print(json.dumps(prediction.model_dump(), sort_keys=True))


if __name__ == "__main__":
    main()

