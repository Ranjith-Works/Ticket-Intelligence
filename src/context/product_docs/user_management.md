# Chunk: User & Account Management (DataPipe / Workspace)

## Features
- Workspaces with members, roles (Owner, Admin, Member, Viewer), and invitations.
- Account settings: change email, transfer ownership, downgrade plan, delete account/data.
- Custom roles and permissions (Enterprise plan).

## FAQs
- **Q: How do I add a team member?** Workspace → Members → Invite → enter email → assign role.
- **Q: How do I change my account email?** Settings → Account → Email → verify via confirmation link (identity verification required — BR-06).
- **Q: How do I delete my account and data?** Settings → Account → Delete; data is purged within 30 days per policy.
- **Q: Can I merge duplicate accounts?** Yes, via support after identity verification.

## Known Issues
- KI-U1: Ownership transfer stalls if the new owner hasn't accepted the invite; resend the invite.
- KI-U2: Custom roles created on Free plan are hidden after downgrade; they restore on re-upgrade.

## Error Codes
- **USR-403**: Insufficient permissions for this action.
- **USR-404**: User/workspace not found.
- **USR-409**: Email already in use by another account.

## API
- `POST /v1/workspaces/{id}/members` -> invite member.
- `PATCH /v1/account/email` -> triggers verification.
- `DELETE /v1/account` -> schedules deletion (30-day purge).

## User Manual (excerpt)
To transfer ownership: Workspace → Members → new owner → "Make owner"; the new owner must
accept. Email changes and deletions require identity verification (BR-06).
