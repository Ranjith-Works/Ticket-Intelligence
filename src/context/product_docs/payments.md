# Chunk: Payments & Billing (PayFlow)

## Features
- Subscription plans (Free, Pro, Enterprise) with monthly/annual billing.
- Invoices, receipts, proration on upgrade/downgrade, and tax handling.
- Payment methods: card and ACH; automatic retry on failed charges.

## FAQs
- **Q: I was charged twice.** Verify against the invoice history; a pending authorization can look like a second charge and drops off in 3–5 days. If a true duplicate, route to Billing (do not promise a refund — BR-01).
- **Q: My payment failed but money was deducted.** This is usually a temporary authorization hold, released in 3–5 business days.
- **Q: Why did my bill change after upgrading?** Upgrades are pro-rated for the remainder of the cycle.

## Known Issues
- KI-P1: Annual→monthly downgrade may show the old amount for one cycle; corrects automatically.
- KI-P2: Receipts occasionally not emailed; downloadable from Billing → Invoices.

## Error Codes
- **PAY-402**: Payment required / card declined. Ask customer to update the payment method.
- **PAY-409**: Duplicate charge attempt blocked.
- **PAY-422**: Invalid billing details.
- **PAY-500**: Payment gateway error; retry later, check status page.

## API
- `GET /v1/billing/invoices` -> list of invoices.
- `POST /v1/billing/payment-method` -> update card/ACH.
- `POST /v1/billing/refund` -> **internal/billing-team only**; agents must not call this directly.

## User Manual (excerpt)
To view or download an invoice: Billing → Invoices → select period → Download PDF.
Refunds are handled by the Billing team only; support routes the request (BR-01).
