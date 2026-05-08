from support_triage_service.inference import SupportTicket, TicketTriageService


def test_prompt_contains_ticket_context() -> None:
    service = object.__new__(TicketTriageService)
    ticket = SupportTicket(
        ticket_id="t-1",
        customer_tier="enterprise",
        subject="Invoice failed",
        body="Our invoice payment failed and the account is locked.",
    )

    prompt = service._format_prompt(ticket)

    assert "enterprise" in prompt
    assert "Invoice failed" in prompt
    assert "account is locked" in prompt

