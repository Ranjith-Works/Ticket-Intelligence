# Chunk: Authentication (AuthGuard)

## Features
- Email/password login, Single Sign-On (SSO via SAML/OAuth), and Two-Factor Authentication (TOTP + backup codes).
- Session management with configurable idle timeout (default 30 min).
- Self-service password reset via emailed magic link (valid 15 min).

## FAQs
- **Q: I didn't get the password reset email.** Check spam, confirm the address on file, and note the link expires in 15 minutes. Resend from the login page.
- **Q: My 2FA code is rejected.** Ensure device clock is synced (TOTP is time-based). Use a backup code if needed.
- **Q: SSO redirects to an error page.** The identity provider config may be stale; the workspace admin must re-verify the SAML metadata.

## Known Issues
- KI-A1: On Safari, SSO can loop if third-party cookies are blocked. Workaround: allow cookies for the auth domain.
- KI-A2: Backup codes generated before 2025-06 may not display; regenerate them.

## Error Codes
- **AUTH-401**: Invalid credentials. Advise re-entry; after 5 failures the account locks for 15 min.
- **AUTH-403**: Account locked. Wait 15 min or verify identity to unlock.
- **AUTH-419**: Session expired. Re-authenticate.
- **AUTH-423**: 2FA required but not configured. Guide setup.

## API
- `POST /v1/auth/login` -> {token, expires_in}. 401 on bad credentials.
- `POST /v1/auth/reset` -> sends reset link. Always 202 (does not reveal if email exists).
- `POST /v1/auth/2fa/verify` -> {verified: bool}.

## User Manual (excerpt)
To reset a password: Login page → "Forgot password" → enter email → open link within 15 min →
set a new password (min 12 chars, 1 symbol). Identity verification is required before an agent
may unlock an account (policy BR-04/BR-06).
