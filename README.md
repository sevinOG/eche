
# Eche

Eche is an open-source Discord bot + desktop control panel, preloaded with games and utilities.

Eche can run with or without an inference engine, with inference all your context stays on discord. 
Without inference bot reference files and images stay stored on discord only.

*free storage means read/write rate limtations via the discord api*

Tokens and secrets stay on your machine. See [PRIVACY.md](PRIVACY.md).

**Version:** see [VERSION](VERSION) (currently **2.2.0**)

**Repo:** https://github.com/sevinOG/eche

---

## Quick start (recommended)

### 0) Install Git and Python (Windows)

Download:

- https://git-scm.com/downloads  
- https://www.python.org/downloads — check **Add python.exe to PATH**

Or with winget (then **close and reopen** the terminal):

```cmd
winget install --id Git.Git -e --source winget --accept-package-agreements --accept-source-agreements
winget install --id Python.Python.3.12 -e --source winget --accept-package-agreements --accept-source-agreements
```

### 1) Download the installer

Use **only** these official GitHub links (unsigned builds may trip SmartScreen — **More info → Run anyway**).

| Method | Link |
|--------|------|
| **Direct download** | [Eche-Installer.exe](https://github.com/sevinOG/eche/raw/main/eche_installer/final/Eche-Installer.exe) |
| **Browse folder** | [eche_installer/final/](https://github.com/sevinOG/eche/tree/main/eche_installer/final) |
| **Repo home** | [github.com/sevinOG/eche](https://github.com/sevinOG/eche) |

**Option A — browser**

1. Download: [Eche-Installer.exe](https://github.com/sevinOG/eche/raw/main/eche_installer/final/Eche-Installer.exe)
2. Run it (SmartScreen: official link only → **More info** → **Run anyway**).
3. Prefer **Install from GitHub**, pick a folder, install.
4. Open **Eche.exe** (keep the `_internal` folder next to it).

**Option B — PowerShell**

```powershell
Invoke-WebRequest -Uri "https://github.com/sevinOG/eche/raw/main/eche_installer/final/Eche-Installer.exe" -OutFile "$env:USERPROFILE\Downloads\Eche-Installer.exe"
& "$env:USERPROFILE\Downloads\Eche-Installer.exe"
```

**Option C — sparse clone (installer only)**

```cmd
mkdir eche
cd eche
git clone --filter=blob:none --no-checkout https://github.com/sevinOG/eche.git .
git sparse-checkout set --no-cone eche_installer/final
git checkout main
eche_installer\final\Eche-Installer.exe
```

### What the installer does

```
Eche-Installer.exe
       ↓
Fetches eche_source/ from GitHub (live main)
       ↓
Builds portable app (first time ~2–3 min; needs Python on PATH)
       ↓
Eche.exe + _internal/  (onedir layout)
```

Default install location is typically `%LOCALAPPDATA%\Eche`.

The install page keeps a spinner on through the download and the first build. That build is the long part. The window is still working while the spinner is moving.

After Eche is installed, **Settings → Updates** can fetch `eche_source` from GitHub or build a local source folder. Eche closes first, because Windows cannot replace `Eche.exe` while it is open. A command window named **Eche update** finishes the build and starts Eche again. Installer directions live in [eche_installer_source/README.md](eche_installer_source/README.md).

---

## For developers (full clone)

```cmd
git clone https://github.com/sevinOG/eche.git
cd eche\eche_source
SETUP_AND_BUILD.bat
cd ..\eche
Eche.exe
```

Keep `_internal` next to `Eche.exe`. Do not distribute `Eche.exe` alone.

### Run from source (no freeze)

```cmd
cd eche_source
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe eche_app.py
```

Or double-click **`RUN_ECHE.bat`** (refreshes deps from `requirements.txt` when the venv already exists).

Optional verbose logs: set `ECHE_DEBUG=1` before launching.

### Build the installer

```cmd
cd eche_installer_source
build.bat
```

Copy `dist\Eche-Installer.exe` to `eche_installer\final\` for the public download path above.

---

## SI providers

Eche can talk to **Groq cloud**, **xAI**, **Meta**, **OpenRouter**, **llama.cpp**, and **Ollama** (optional fallback). Each keeps its own model. xAI chat reuses the Imagine xAI key. Ollama is not required.

There is one **Context window** setting, `chat_ctx`, from 2048 to 8192, default 4096. Memory and history scale with this. llama.cpp and Ollama both use it. Ollama's old default of 8192 is now 4096.

**Runtime** (Settings, next to Provider & Model) lists GGUF files, sets the llama.cpp backend (auto, vulkan, or hip), the llama-server path, and extra GGUF folders. Downloads of llama-server, the checker pair, and the default chat model wait for a confirmation that shows the repo, tag or revision, file, size, and sha256. Nothing is fetched at startup.

llama.cpp and the checker share one GPU queue. Set `ECHE_LOCAL_QUEUE=off` to run local calls with no queue and no GPU lock. The local llama-server listens on 127.0.0.1 only.

**Sharing the GPU with Waerhouse.** When Waerhouse's own model holds the room Eche's model needs, Eche asks Waerhouse to unload it and waits (up to `ECHE_GPU_SHARE_WAIT_S`, default 180 s). Waerhouse unloads only once it is idle. In the same way, Eche unloads its own idle model when Waerhouse asks. A model is never stopped mid-reply, and each app stops only the servers it started. A model stays loaded for at least 45 s after it loads, so the two apps don't swap back and forth. The handshake uses small files beside the GPU lock (`gpu.yield.*.json`, next to `gpu.resident.*.json`). `ECHE_GPU_SHARE=off` turns it off.

**Idle unload.** Eche unloads its chat model after 10 minutes with no call (`ECHE_IDLE_UNLOAD_S`, default 600; `0` keeps it loaded). The next message loads it again, which takes a few seconds. The chat model is memory-mapped by default (the mapped file shows as RAM in Task Manager, but it is file cache Windows can drop). `ECHE_LLAMA_MMAP=off` reads it instead when every layer is on the GPU; Eche sends whichever flag the llama-server build advertises (`--no-mmap` on older builds, `--load-mode none` on newer ones) and nothing when it advertises neither. A server that exits before loading logs why in the Eche feed (`llama-server chat did not load (exit): ...`).

Outbound hosts, each only after you opt in: `api.groq.com` (Groq chat and the model list), `api.x.ai` (xAI chat and the model list), `api.meta.ai` and `api.llama.com` (Meta chat and the model list), `openrouter.ai` (OpenRouter chat and the model list), `generativelanguage.googleapis.com` (Google Gemini chat and the model list), `huggingface.co` and `hf.co` (a confirmed GGUF download), `github.com`, `objects.githubusercontent.com`, `release-assets.githubusercontent.com`, and `github-releases.githubusercontent.com` (a confirmed llama.cpp release download), and `127.0.0.1` (the local llama-server). A model-list call sends the provider key and receives model ids. A GGUF or release download sends the file request only after you accept the confirmation. The loopback runtime receives the local prompt.

Cloud Groq mode uses the official **`groq`** Python SDK. Default model:

```text
qwen/qwen3.6-27b
```

(Older `llama-3.3-70b-versatile` is deprecated on Groq.)

Dependency is listed in `eche_source/requirements.txt` as `groq>=0.9.0`.  
Source runs / rebuilds install it via `pip install -r requirements.txt`.  
Frozen `Eche.exe` needs a **rebuild** after adding the package so it appears in `_internal`.

---

## Why onedir (not one-file)

| Mode | Issue |
|------|--------|
| One-file | Unpacks under `%TEMP%` every launch — often flagged like a dropper |
| Onedir (we use) | Small `Eche.exe` + `_internal/` beside it — normal app layout |

Spec: `eche_source/build_exe.spec` · UPX off · `console=False`.

---

## Repo layout

```
eche/
  eche_installer/final/Eche-Installer.exe   ← ready-to-run installer (download this)
  eche_installer_source/                    ← installer source + build scripts
  eche_source/                              ← app source + BUILD.bat
  eche/                                     ← portable app after build (local; not required in git)
```

| Path | Role |
|------|------|
| `eche_installer/final/` | Prebuilt installer for end users |
| `eche_source/` | Bot + GUI source; run `SETUP_AND_BUILD.bat` or `BUILD.bat` |
| `eche_installer_source/` | Wizard source; run `build.bat` to produce the installer |
| `eche/` | Output folder after a successful app freeze |

---

## Common commands

| Goal | Command / link |
|------|----------------|
| Download installer | [Eche-Installer.exe](https://github.com/sevinOG/eche/raw/main/eche_installer/final/Eche-Installer.exe) |
| PowerShell download | `Invoke-WebRequest -Uri "https://github.com/sevinOG/eche/raw/main/eche_installer/final/Eche-Installer.exe" -OutFile "Eche-Installer.exe"` |
| Full clone | `git clone https://github.com/sevinOG/eche.git` |
| Build portable app | `eche_source\SETUP_AND_BUILD.bat` |
| Build installer | `eche_installer_source\build.bat` |
| Run from source | `eche_source\RUN_ECHE.bat` |

---

## After install / first run

1. Launch **Eche.exe** (not a random `.bat` if the EXE exists).
2. Settings → Discord bot token (stored locally).
3. **Provider & Model** → Groq cloud, xAI, Meta, OpenRouter, llama.cpp, or optional Ollama. Groq keys come from [console.groq.com](https://console.groq.com/). xAI chat reuses the Imagine xAI key. llama.cpp uses a local GGUF; open **Runtime** (next to Provider & Model) for the server path, extra GGUF folders, and confirmed downloads. One **Context window** (`chat_ctx`, 2048 to 8192, default 4096) is shared, including by Ollama, so Ollama's old default of 8192 is now 4096. → **Save**.
4. Run the bot from the control panel.

If you only have source: install Python → `SETUP_AND_BUILD.bat` once → use `..\eche\Eche.exe` or `dist\Eche\Eche.exe`.

---

## Privacy

No Eche cloud account. Tokens stay local except what you send to Discord / optional providers (e.g. Groq, Unsplash). Details: [PRIVACY.md](PRIVACY.md).

**Never paste tokens or API keys into GitHub Issues.**

---

## Troubleshooting

| Symptom | What to try |
|---------|-------------|
| SmartScreen / “virus” flag | Official GitHub download only → More info → Run anyway. Unsigned PyInstaller builds often false-positive. |
| Installer keeps old app | Uninstall → delete `%LOCALAPPDATA%\Eche` → re-download installer → Install from GitHub |
| `groq` package not installed | Source: `pip install -r requirements.txt` or `RUN_ECHE.bat`. EXE: rebuild with `SETUP_AND_BUILD.bat` |
| Model still shows Llama | Settings → set Model ID to `qwen/qwen3.6-27b` → Save → restart bot |
| No `Eche.exe` after install | Python on PATH; re-run install or `eche_source\SETUP_AND_BUILD.bat` |
| Installer looks stuck near the end | The spinner and the clock on the install page mean the build is still running. The first one often takes several minutes. |
| In-app update stops early | Settings → Updates. Eche closes on purpose. Leave the **Eche update** command window open until it starts Eche again. |
| Black console on launch | Run `Eche.exe` next to `_internal` |
| Build fails | Close `Eche.exe`, delete `build` and `dist` under `eche_source`, retry; prefer Python 3.12 |

---

## Version

See root [VERSION](VERSION). The source tree is **2.2.0**. A previously built `Eche.exe` or `Eche-Installer.exe` keeps its old version until that program is built again.

**Official download (copy-paste):**  
https://github.com/sevinOG/eche/raw/main/eche_installer/final/Eche-Installer.exe

---

## License

Eche is MIT licensed ([LICENSE](LICENSE)). The GUI uses PySide6 / Qt 6 (LGPL-3.0); see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
