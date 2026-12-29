# Hermes Kaggle Tools

AI-agent-native, token-efficient tools for operating Kaggle notebooks — list, create, run, stop, monitor, and manage kernel sessions entirely from the CLI.

Built for [Hermes Agent](https://github.com/NousResearch/hermes-agent) but works standalone — any AI agent can consume the compact JSON output.

## Quick Start

```bash
git clone https://github.com/lesterppo/hermes-kaggle-tools.git
cd hermes-kaggle-tools
./install.sh
```

## What's Included

| File | Purpose |
|------|---------|
| `kg.py` | Main CLI — 20 commands for notebook lifecycle management |
| `oauth_login.py` | One-time OAuth authentication helper |
| `medgemma_deploy.py` | Deploy template for GGUF models on Kaggle GPU (with vision) |
| `unimerge_qwen4_35b_kaggle.py` | Uni-Merge-Qwen4-35B-A3B Q4_K_S + PLE deep-test kernel for Kaggle 2×T4 (GREEN 2026-12-30) |
| `medgemma` | Chat CLI for deployed LLMs — text + image analysis |
| `SKILL.md` | AI agent skill — load this in Hermes for guided workflows |
| `AGENTS.md` | AI coding agent guide — design patterns, API internals, vision setup |

## Commands

```bash
kg.py whoami                     # Check auth
kg.py list --mine --full         # List notebooks with full metadata
kg.py get owner/slug             # Full kernel metadata
kg.py status owner/slug          # Session status (idle/queued/running/complete/error)
kg.py run owner/slug --gpu --wait  # Start + wait for completion
kg.py stop owner/slug            # Cancel running session
kg.py sessions                   # List active sessions
kg.py logs owner/slug            # Get session logs
kg.py url owner/slug             # Discover tunnel API URL
kg.py health owner/slug          # Probe tunnel API health
kg.py output owner/slug          # Download output files
kg.py quota                      # Check GPU quota
```

### Chat with Deployed Model

```bash
medgemma chat                     # Interactive multimodal chat
medgemma ask "medical question"   # Single question
medgemma view xray.jpg            # Analyze medical image
medgemma view image.jpg "query"   # Image with specific question
medgemma health                   # Check API (text + vision probe)
medgemma save-url URL             # Persist API URL
```

All commands output JSON on stdout: `{"ok": true, "summary": "..."}`. Large outputs (logs, files) go to `~/.hermes/kaggle_output/`.

## Proven model recipe

Uni-Merge-Qwen4-35B-A3B (35B MoE merge) on Kaggle 2×T4: Q4_K_S + mandatory PLE engram,
battery 12/12, decode 36.2 tok/s, VRAM ~10.5GB/card. Recipe, Q3/Q4 paired numbers, and the
PLE + CUDA library-path pitfalls: [docs/unimerge-qwen4-35b-kaggle.md](docs/unimerge-qwen4-35b-kaggle.md).

## Requirements

- Python 3.10+
- Kaggle account with phone verification (for GPU)
- One-time OAuth setup (see [Authentication](#authentication))

## Authentication

```bash
python3 oauth_login.py
# → prints URL → open in browser → sign in → paste code
```

After OAuth, credentials are stored at `~/.kaggle/credentials.json` and auto-refresh.

## Design

Token-efficient by design: each command returns 30-100 tokens of JSON. Full data (logs, file lists) is written to disk with a file path pointer in the response. No browser automation — everything goes through the Kaggle OAuth REST API.

## License

MIT
