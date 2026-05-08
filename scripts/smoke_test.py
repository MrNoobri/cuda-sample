from support_triage_service.inference import SupportTicket, TicketTriageService


def main() -> None:
    service = TicketTriageService()
    predictions = service.classify_batch(
        [
            SupportTicket(
                ticket_id="smoke-1",
                customer_tier="enterprise",
                subject="Checkout API down",
                body="The checkout service is returning 500 errors for all users.",
            )
        ]
    )
    print(predictions[0].model_dump_json())


if __name__ == "__main__":
    main()

