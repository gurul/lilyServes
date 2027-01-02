# lilyServes: security and privacy

How webhooks, the dashboard and stored data are protected.

## Security & privacy posture

- Twilio webhooks are HMAC-validated (`X-Twilio-Signature`) whenever `TWILIO_AUTH_TOKEN` is set; unset is loudly logged as dev mode.
- Dashboard WS and REST require `CLIENT_TOKEN` (constant-time compare). REST takes it only in the `X-Lily-Token` header; `/ws/client` takes `?token=` because browsers cannot set WebSocket headers, and both uvicorn loggers mask it (uvicorn writes WebSocket handshakes to `uvicorn.error`, not to the access log). A server that other machines can reach (public URL, ngrok, or a non-loopback `HOST`) refuses to start without both secrets unless `ALLOW_INSECURE_DEV=true`.
- Media streams must present an HMAC-SHA256 over the CallSid, the caller number and the screened flag, keyed with `TWILIO_AUTH_TOKEN`, that only our TwiML issues, so a forged stream cannot open a session or strike a number, and a captured `sig` cannot be reused for another caller. A CallSid is accepted once: a replayed `start` is refused and the first call's record is kept. The `X-Twilio-Signature` on the WebSocket handshake is checked and logged but not enforced, because Twilio's docs do not pin the signed URL form.
- Minimal retention by default: no transcript persistence, summaries only, all stored text redacted (cards / SSNs / one-time codes). The same redaction runs on every transcript before it goes to the model provider.
- No phone numbers or secrets in source; everything comes from the environment.
