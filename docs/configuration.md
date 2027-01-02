# lilyServes: configuration

Every environment variable the server reads.

## Configuration

All configuration is environment variables (see `.env.example` for the full annotated list). Credentials belong in `.env`, which is gitignored — never commit keys.

| Variable | Required | Purpose |
|---|---:|---|
| `OPENAI_API_KEY` | Yes | Scam scoring, event extraction, summaries, memory embeddings |
| `OPENAI_BASE_URL` | No | Any OpenAI-compatible endpoint, e.g. `https://openrouter.ai/api/v1` with an OpenRouter key in `OPENAI_API_KEY`; OpenRouter accepts the default model names. Unset = OpenAI |
| `PROJECT_ID` | Yes | Google Cloud project for Speech-to-Text V2 |
| `FORWARD_TO` | Yes | Number calls are bridged to |
| `TWILIO_ACCOUNT_SID` / `TWILIO_AUTH_TOKEN` | Recommended | Webhook auto-config **and webhook signature validation** — without the token, webhooks are unauthenticated (dev only) |
| `CLIENT_TOKEN` | Recommended | Shared secret for the dashboard WS + REST; unset = open (dev only) |
| `ALLOW_INSECURE_DEV` | No | Default `false` — the server refuses to start on a public URL, an ngrok tunnel, or a non-loopback `HOST` while `CLIENT_TOKEN` or `TWILIO_AUTH_TOKEN` is unset; `true` overrides that for local testing |
| `SCREEN_UNKNOWN_CALLERS` | No | Default `true` — Lily answers unknown callers first |
| `TRUSTED_NUMBERS` | No | Comma-separated allowlist that always rings through |
| `HIVE_API_SECRET` | No | Deepfake detection; skipped if unset |
| `AUTO_INTERVENE` | No | Default `false` — hang up a call the LLM judges a scam. A regex-only High alerts the family and never ends a call |
| `RETAIN_TRANSCRIPTS` / `SHARE_TRANSCRIPTS` | No | Privacy controls (persist / stream transcript text) |
| `HOST` | No | Default `127.0.0.1`. Any other value (for example `0.0.0.0`) makes the server reachable from other machines, so the startup check then requires both secrets |
| `PUBLIC_URL`, `NGROK_ENABLED`, `PORT`, `DATA_DIR`, `LOG_LEVEL` | No | Deployment knobs |
| `SCAM_MODEL`, `SUMMARY_MODEL`, `EVENT_MODEL` | No | Model overrides. The defaults (`gpt-4o-mini`, `gpt-4o`) [shut down on 2027-01-14](https://developers.openai.com/api/docs/deprecations.md) at OpenAI |
