# Chunk: Reports & Exports (InsightHub)

## Features
- Prebuilt and custom reports, scheduled email delivery, and export to CSV/PDF/XLSX.
- Date-range filters, saved views, and shareable report links.

## FAQs
- **Q: PDF export fails or freezes.** Large reports (>50k rows) can time out; narrow the date range or export CSV instead.
- **Q: Can I schedule reports?** Yes — Reports → Schedule → choose frequency and recipients.
- **Q: My saved filters disappeared.** See KI-R1 below.

## Known Issues
- KI-R1: Saved filters can reset after a hard refresh in older sessions; re-apply and re-save. Fix rolling out.
- KI-R2: XLSX export mis-formats timezone columns as UTC; note the offset.

## Error Codes
- **RPT-408**: Report generation timed out. Reduce range or export CSV.
- **RPT-413**: Export too large. Split into smaller ranges.
- **RPT-500**: Report service error; retry, then escalate if persistent.

## API
- `POST /v1/reports/{id}/export` -> {job_id}. Poll `GET /v1/reports/jobs/{job_id}`.
- `POST /v1/reports/schedule` -> {schedule_id}.

## User Manual (excerpt)
To export: open the report → Export → choose format. For very large exports use CSV and a
narrower date range to avoid RPT-408/RPT-413.
