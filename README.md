<p align="center">
  <a href="https://heylily.vercel.app"><img src="assets/heylily-hero.png" alt="heyLily, the quiet way to stay independent. A gentle phone companion for older adults and people living with memory loss, screening a restricted number with the option to let Lily answer first" width="100%"></a>
</p>

<h1 align="center">heyLily</h1>

<p align="center">
  <b>Live scam protection and call memory for older adults.</b><br>
  Lily answers unknown callers first and scores the call for scams sentence by sentence, while it is still happening.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python%203.10%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white" alt="FastAPI">
  <img src="https://img.shields.io/badge/SQLite-003B57?style=flat-square&logo=sqlite&logoColor=white" alt="SQLite">
  <img src="https://img.shields.io/badge/Google%20Speech--to--Text-4285F4?style=flat-square&logo=googlecloud&logoColor=white" alt="Google Speech-to-Text">
  <img src="https://img.shields.io/badge/OpenAI-412991?style=flat-square" alt="OpenAI">
  <img src="https://img.shields.io/badge/Twilio-F22F46?style=flat-square" alt="Twilio">
  <img src="https://img.shields.io/badge/Hive%20AI-222222?style=flat-square" alt="Hive AI">
  <br>
  <a href="https://github.com/gurul/lilyServes/actions/workflows/ci.yml"><img src="https://github.com/gurul/lilyServes/actions/workflows/ci.yml/badge.svg" alt="CI status"></a>
</p>

<p align="center">
  <a href="https://heylily.vercel.app"><b>▶ Try the demo</b></a> ·
  <a href="https://www.geekwire.com/2026/heres-the-pitch-uw-students-get-in-the-room-with-key-investors-to-share-their-ai-startup-ideas/">Covered by GeekWire</a> ·
  <a href="#getting-started">Getting started</a> ·
  <a href="docs/api.md">API</a>
</p>

## Overview

A scam call only works while it is happening. By the time a family member hears about the gift cards, the
money is gone. This repository is the real-time backend behind heyLily. It sits between the phone and the
outside world: it screens unknown callers before the phone rings, transcribes and scores each call as
people speak, and alerts the family during the conversation, not after it.

Demoed live at Pioneer Square Labs.

## Features

- **Call screening.** Trusted callers ring straight through. Lily asks unknown callers who they are, then
  connects them or politely declines.
- **Live scam detection.** Rules score each sentence in under a millisecond, and an LLM gives a second
  opinion in the background. A failed model call is never read as "safe".
- **Synthetic voice check** on the first ten seconds of audio. It can raise the risk and never lower it.
- **Call memory.** Commitments, people and preferences are remembered, corrected when they change, and
  recalled when that person calls again.
- **Family dashboard** over WebSocket. Only important events notify.
- **Private by default.** Transcripts are not kept. Card numbers, SSNs and one-time codes are removed
  before anything is stored or sent to a model.

Every rule and threshold is in [docs/features.md](docs/features.md).

## Tech stack

| Area | Built with |
|---|---|
| Server | Python, FastAPI, asyncio, WebSockets |
| Telephony | Twilio Voice and Media Streams |
| Speech to text | Google Cloud Speech-to-Text V2, streaming |
| Scam scoring, summaries, embeddings | OpenAI, or any OpenAI-compatible endpoint |
| Synthetic voice detection | Hive AI |
| Memory | SQLite with FTS5, plus an in-process vector index |
| Tests and CI | pytest, Ruff, GitHub Actions on Python 3.10, 3.12 and 3.13 |

## Architecture

```mermaid
flowchart LR
    A[Caller] --> B[Twilio Voice]
    B --> C[POST /twiml<br/>signature-validated]
    C -->|trusted / known| D[Bridge + fork audio]
    C -->|unknown / restricted| S[Lily screens:<br/>Gather speech]
    C -->|repeat scammer| X[Blocked]
    S -->|answer OK| D
    S -->|scam patterns / silence| X
    D --> F[WS /ws/twilio<br/>mulaw 8kHz]
    F --> G[Google STT V2 streaming]
    F --> H[First 10s] --> I[Hive AI deepfake]
    G -->|each sentence| J[Heuristics <1ms<br/>instant push]
    J -.->|background| K[LLM refine<br/>coalesced]
    G -->|commitment trigger| E[Event extraction]
    G -->|hangup| L[Structured summary]
    J & K & I & E & L --> M[ClientHub<br/>WS fan-out + importance]
    E & L --> N[(SQLite memory<br/>callers · calls · events · activity)]
    N -->|caller context| M
```

**Nothing on the live audio path waits for an AI provider.** Each sentence is scored by rules and pushed
at once. The model's answer arrives later and refines it, with one analysis in flight per call.

## Getting started

You need Python 3.10 or newer, a Twilio number, a Google Cloud project with Speech-to-Text enabled, an
OpenAI-compatible key and [ngrok](https://ngrok.com) for local development.

```bash
git clone https://github.com/gurul/lilyServes.git && cd lilyServes
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
gcloud auth application-default login
cp .env.example .env                     # fill in the values
python server.py
```

The server opens an ngrok tunnel and points your Twilio number at it. Connect a dashboard to
`wss://<public_url>/ws/client?token=<CLIENT_TOKEN>`, then call the number. Every setting is in
[docs/configuration.md](docs/configuration.md).

> [!NOTE]
> The default models, `gpt-4o-mini` and `gpt-4o`, [shut down at OpenAI on 2027-01-14](https://developers.openai.com/api/docs/deprecations.md).
> Set `SCAM_MODEL`, `SUMMARY_MODEL` and `EVENT_MODEL` to newer ones.

## Testing

```bash
pip install -r requirements-dev.txt
pytest          # 396 tests, no network needed
ruff check .
```

The safety rules, such as "a synthetic voice never lowers risk" and "a scam verdict always alerts", are
checked over 3,000 seeded random call histories. `python scripts/eval_llm_tier.py --runs 3` tests the LLM
against labelled scam and benign calls. It calls a paid API.

## Project structure

| Path | What it is |
|---|---|
| `lily/app.py` | Webhooks, WebSockets, REST and the live call path |
| `lily/screening.py`, `lily/callers.py` | Screening and caller ID rules |
| `lily/detection/` | Scam rules, LLM verdict, risk fusion, synthetic voice check |
| `lily/memory/` | Typed memories, hybrid search, expiry and redaction |
| `lily/hub.py` | Dashboard updates and notifications |
| `tests/` | The test suite |

## Documentation

[Features](docs/features.md) · [Configuration](docs/configuration.md) · [API](docs/api.md) ·
[Security and privacy](docs/security.md) · [Research](docs/research.md)

## Limitations

Calls in progress live in memory in a single process, and only the caller's side is transcribed. The
dashboard here is a protocol, and the heyLily site is its interface. More in
[known limitations](docs/features.md#known-limitations).
