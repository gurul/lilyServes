# lilyServes: API

HTTP routes, WebSockets and the events a dashboard receives.

## Endpoints

| Route | Kind | Auth | Purpose |
|---|---|---|---|
| `POST /twiml` | HTTP | Twilio signature | Voice webhook: screening decision → bridge / screen / block |
| `POST /screen/result` | HTTP | Twilio signature | Screening answer assessment → bridge or decline |
| `GET /health` | HTTP | — | Liveness, active calls, connected clients, and the state of the LLM tier (`status` is `degraded` while its last call failed) |
| `/ws/twilio` | WebSocket | per-call `sig` | Twilio Media Streams ingress; `start` must carry the HMAC our TwiML issued for that CallSid, caller and screened flag, and a CallSid starts one stream only |
| `/ws/client` | WebSocket | `?token=` | Dashboard egress: snapshot on connect, then live events |
| `GET /api/activity` · `/api/events` · `/api/calls` | HTTP | `X-Lily-Token` | Activity feed, open reminders, call history |
| `GET /api/caller/{number}` | HTTP | `X-Lily-Token` | Caller context + instant memory profile card |
| `POST /api/events/{id}/complete` | HTTP | `X-Lily-Token` | Mark a reminder done (also retires its commitment memory) |
| `POST /api/contacts/trusted` | HTTP | `X-Lily-Token` | Add/remove a trusted contact (name + optional note become a `person` memory; re-trusting replaces the old fact) |
| `GET /api/memories` · `GET /api/memories/search?q=` | HTTP | `X-Lily-Token` | Browse / hybrid-search memories; `include_inactive=true` shows the superseded/expired audit trail |
| `POST /api/memories` | HTTP | `X-Lily-Token` | Family write path — add a preference or note directly |
| `DELETE /api/memories/{id}` | HTTP | `X-Lily-Token` | Forget a memory permanently |

Events pushed on `/ws/client` (all carry `importance` and `notify`):

| `event` | When |
|---|---|
| `snapshot` | On connect: active calls, recent activity, open events, memory panel |
| `call_started` | Stream starts — includes `caller_context` and the instant `memory_card` (facts, open commitments, safety record) |
| `caller_memories` | Moments later: hybrid-recalled long-term memories about this caller |
| `memory_added` | A family member added a memory via `POST /api/memories` |
| `transcript_interim` / `transcript_update` | As words are spoken / each final sentence (instant provisional risk) |
| `scam_update` | LLM-refined risk level |
| `deepfake_result` | Once, ~10 s in |
| `event_captured` | A commitment was extracted mid-call |
| `activity` | Feed items: *Stayed safe*, *Event captured*, screening, alerts |
| `call_summary` | On hangup: structured summary, indicators, recommended action; `retired_events` lists reminders closed because the call was High risk |
