# Privacy

Eche is designed to keep **secrets and tokens on your machine**. This document describes what stays local and what may leave your PC when you opt into a feature.

## Tokens and secrets (never leave your machine for “our” servers)

Eche has **no cloud account** and **no Eche backend**.

| Data | Where it lives | Leaves the machine? |
|------|----------------|---------------------|
| Discord bot token | Local config / DPAPI-protected store under your install folder | Only to **Discord** when the bot connects (required for Discord) |
| Groq / other LLM API keys | Local settings / env | Only to the **provider you configure** (e.g. Groq) when SI replies run |
| Unsplash keys (`US_ACCESS_TOKEN`, etc.) | Local env / settings | Only to **Unsplash** when you use the image search command |
| Home server / guild IDs | Local settings / env | Used only by your bot process |

**We do not collect telemetry, crash reports, or analytics.** There is no Eche analytics endpoint.

Do **not** paste tokens into GitHub Issues, Discord public channels, or screenshots.

## Local memory and context

Depending on your setup, Eche may store:

- Conversation **context** and **summaries** (channels/files under `context/`, `memories/`)
- Structured long-term memory per person (`memories/user-{id}/profile.json`) and Eche's notes on its own replies to them (`self.json`), mirrored to that person's memory pin
- Server **episodes** (`memories/{server id}/episodes.jsonl`): when, which channel, participant Discord user ids (never names), what happened, outcome, tone, and a salience score
- Logs under `logs/`
- Optional cookies (e.g. music) under `cookies/`

The memory summarizer is told not to keep other people's names, health, sex-life, money, address, phone, email, password details, or anything about minors, and a code filter drops entries that still look like they do. Old summaries moved to the new format are kept as a local backup (`legacy` in `profile.json` / `self.json`, `episodes_legacy.json`) until **Reset all memory**.

These are **local files** (or Discord channels your bot creates in **your** servers). They are not uploaded to an Eche service. Anyone with access to that Discord server or your install folder can read what you store there—treat memory channels as sensitive.

## What third parties may receive

| Feature | Provider | Typical data sent |
|---------|----------|-------------------|
| Discord bot online | Discord | Messages/events your bot is allowed to see; token for auth |
| SI chat (if enabled) | Groq cloud (`api.groq.com`), xAI (`api.x.ai`), Meta (`api.meta.ai`, alternate `api.llama.com`), OpenRouter (`openrouter.ai`), Google Gemini (`generativelanguage.googleapis.com`) | Prompt text you/the bot builds (may include recent context) + that provider's API key. xAI chat reuses the Imagine xAI key. A model-list refresh sends the key and receives model ids. |
| llama.cpp runtime | `127.0.0.1` only | The local prompt to llama-server on your machine. It does not leave the PC. |
| Confirmed GGUF download | `huggingface.co`, `hf.co` | The file request for a repo, revision, and file you accepted in the Runtime window (repo, tag or revision, file, size, sha256). Nothing is fetched at startup. |
| Confirmed llama.cpp release | `github.com`, `objects.githubusercontent.com`, `release-assets.githubusercontent.com`, `github-releases.githubusercontent.com` | The pinned release zip you accepted in the Runtime window. |
| Image search (`?image`) | Unsplash | Search query + access key |

`chat_ctx` (2048 to 8192, default 4096) is one local setting. Memory and history scale with it. It is not sent anywhere by itself. Ollama, when you use it, uses this same window (its old default of 8192 is now 4096).
| Music / downloads (if used) | YouTube / other via yt-dlp | URLs and public media metadata |

Disable a feature (or omit its API key) if you do not want that traffic.

## Portable installs

Copying the whole app folder (onedir: `Eche.exe` + `_internal/` + `config/`) copies **local secrets and memory** with it. Scrub `config/`, `logs/`, `context/`, `memories/`, and `.env` before sharing a folder.

## Questions

Prefer **GitHub Issues** on [sevinOG/eche](https://github.com/sevinOG/eche) for privacy questions. Do not include tokens in issues.
