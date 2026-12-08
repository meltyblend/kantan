# kantan

<img width="286" height="98" alt="image" src="https://github.com/user-attachments/assets/786d7334-078c-4b87-837a-0f741a8bc135" />


**Kantan** is a local-first **Computer-Use Agent (CUA)** that you run from your terminal. You give it a single plain-language task (like *"Organize the text files in my folder"* or *"Open a site and summarize what's on the page"*), and it looks at your workspace, browser, or screen, asks a Vision-Language Model (VLM) what step to take next, checks that step against hard-coded safety rules, executes it, and keeps track of progress until the job is done.

This repository currently implements **v0.1: the Thin CLI** — a lean, runnable, Windows-first starting point built on the full architecture in [proj_specs/project_specification_architecture.md](proj_specs/project_specification_architecture.md).

---

## How a Task Runs (Step-by-Step in Plain English)

When you run `kantan run "<your goal>"`, the agent runs a repeating loop until the task finishes or reaches the step limit:

1. **Start Bookend & Keep-Awake:** Kantan sweeps away any leftover temporary screenshots from crashed runs, writes your goal into a local SQLite database (`.kantan/ledger.db`), stops Windows from going to sleep during the run, and takes a quick **Start** snapshot.
2. **Perceive (Look):** It captures a downscaled screenshot (up to 840px on the long edge) into a rolling temp folder, checks that the screen isn't black or locked, and reads structured text info (such as the active window title or the open browser's DOM elements).
3. **Think (Ask the VLM):** It sends a locked system prompt, a short summary from the SQLite ledger, recent text history, and the latest screenshot to any OpenAI-compatible VLM endpoint (`llama-server`, Ollama, LM Studio, vLLM, or a cloud API). The model replies with **one structured JSON action**.
4. **Policy Gate (Deterministic Safety Check):** Before anything touches your files, browser, or mouse/keyboard, Python code outside the AI checks the action against 3 strict security tiers:
   - **Tier 1 (Auto-Run):** Safe, read-only, or easily reversible actions run automatically.
   - **Tier 2 (Ask You First):** Writing/deleting files, non-allowlisted shell commands, or submit/send/delete clicks pause and show you a clear preview box (`ActionDiff`). You choose **`[a]pprove`**, **`[s]kip`**, or **`[q]uit`**. Approvals generate a single-use token tied to that exact action.
   - **Tier 3 (Hard-Blocked):** Sensitive paths (`.ssh`, `.env`, Chrome/Edge profiles, `Windows/System32`, password managers), destructive system commands, and `file://` / `chrome://` URLs are unconditionally blocked — there is no prompt to approve them.
5. **Act (Structured-First Execution):** Kantan picks the most reliable way to perform the action:
   - **Local file & CLI tools** first (`READ_FILE`, `LIST_DIR`, `WRITE_FILE`, `RUN_COMMAND`, etc.)
   - **Playwright Managed browser** second (`BROWSER_NAVIGATE`, `BROWSER_CLICK`, `BROWSER_TYPE`, `BROWSER_EXTRACT`)
   - **Windows desktop GUI** as a fallback (`OS_CLICK`, `OS_TYPE`, `OS_HOTKEY`, `OS_SCROLL`) using exact coordinate conversion between the downscaled screenshot and your physical monitor.
6. **Verify, Loop Check & Shift Changes:**
   - A **Tri-Signal Loop Detector** watches for stuck loops (same action + unchanged window/DOM + nearly identical screenshot). If stuck, it nudges the model to vary its approach, try another tool, replan, or pause.
   - When a milestone completes—or context usage hits **70%** of the token budget—Kantan performs an automatic **Shift Change**: it saves progress to SQLite, wipes old temp screenshots, clears the conversation history, and starts a fresh context window cleanly.
7. **Complete Bookend & Cleanup:** At the end (even if something fails or you quit early), Kantan takes a final **Complete** snapshot, deletes all temporary screenshots, closes the managed browser, and releases the keep-awake lock.

---

## What Is Implemented Today (v0.1 Thin CLI)

- **Typer + Rich CLI (`kantan`)**: Interactive `kantan>` REPL plus `bestfit`, `run`, `doctor`, `history`, and `clean` commands.
- **Hardware-Aware Model Picker (`/bestfit`)**: Auto-detects GPU/VRAM, RAM, disk space, and already-installed local models (Ollama, Kantan, `llama.cpp`, LM Studio, Hugging Face cache), scores Vision/CUA models with `mmproj` + KV cache math, supports fuzzy + live Hugging Face search (`/bestfit search <model>`), and safely downloads & activates models via Ollama or `llama-server` (GGUF).
- **Windows-First `OSAdapter`**: Screen capture (`mss` + Pillow), per-monitor DPI awareness, active window metadata, Win32 `SendInput` mouse/Unicode keyboard/hotkeys, and keep-awake assertions (`SetThreadExecutionState`), hidden behind an `OSAdapter` protocol so macOS and Linux adapters can plug in later.
- **Playwright Managed Browser**: Isolated Chromium profile under `.kantan/managed_browser_profile` with DOM extraction and viewport screenshots.
- **Scoped Local File & CLI Tools**: Read, write, delete, list directory, and run bounded commands inside your workspace.
- **OpenAI-Compatible VLM Client**: `httpx` client with `/chat/completions` JSON parsing (plus fallback if a server rejects `response_format`) and `/models` health probing.
- **Actor-Layer Security**: Deterministic 3-tier `PolicyGate`, interactive terminal `ActionDiff` approvals with single-use tokens, and `<untrusted_observation>` tags to keep screen/web text separate from instructions.
- **SQLite Task Ledger**: Synchronous (`PRAGMA synchronous = FULL`, WAL mode) task, milestone, and step history storing metadata and screenshot references only (never image blobs).
- **Coordinate Math & Capture Watchdog**: Pixel-center `ScreenSpace <-> ModelSpace` conversion tested to `< 3 px` round-trip error across 1080p/1440p/4K/Retina/negative-origin multi-monitor layouts, plus black/blank frame detection and rolling temp screenshot cleanup.
- **Automated Test Suite**: 134 unit, CLI, and Hypothesis property tests covering hardware profiling, GGUF/local model discovery, VLM fit scoring, safe downloading, TUI picking, coordinates, security tiers, loop detection, SQLite ledger, capture buffer, and an end-to-end mocked agent run.

---

## Repository & Folder Guide

### Top-Level Files & Folders

| Path | What It Does |
| --- | --- |
| [`proj_specs/`](proj_specs/) | Contains [`project_specification_architecture.md`](proj_specs/project_specification_architecture.md), the long-term product and architecture blueprint (full daemon, mobile companion, eval suite, etc.). |
| [`scripts/`](scripts/) | Helper scripts including [`install-cli.ps1`](scripts/install-cli.ps1) to install the global `kantan` terminal command. |
| [`src/kantan/`](src/kantan/) | The main Python package containing all source code for the thin CLI agent. |
| [`tests/`](tests/) | Automated unit and property tests (all run locally without needing a live VLM server or moving your real mouse). |
| [`pyproject.toml`](pyproject.toml) | Package definition, Python `>=3.12` requirement, dependencies, `kantan` CLI entrypoint, and `pytest`/`ruff` settings. |
| [`.env.example`](.env.example) | Template environment variables (`KANTAN_BASE_URL`, `KANTAN_MODEL`, etc.). Copy this to `.env` to configure your local model. |
| [`.gitignore`](.gitignore) | Keeps `.venv/`, `.env`, `.kantan/` runtime data, databases, and caches out of git. |
| [`README.md`](README.md) | This guide. |

### Inside `src/kantan/`

| File / Folder | What It Does |
| --- | --- |
| [`cli.py`](src/kantan/cli.py) | The terminal entrypoint (`kantan` interactive mode plus `bestfit`, `run`, `doctor`, `history`, `clean`). |
| [`repl.py`](src/kantan/repl.py) | Interactive `kantan>` shell, startup banner, and slash commands (`/help`, `/bestfit`, `/logo`, `/doctor`, `/mode`, `/exit`, etc.). |
| [`banner.py`](src/kantan/banner.py) | Built-in default ASCII wordmark, `~/.kantan/logo.txt` persistence, and adaptive any-size banner layout. |
| [`config.py`](src/kantan/config.py) | Loads settings from `~/.kantan/.env`, `.env`, and `KANTAN_*` environment variables (`KantanConfig`). |
| [`types.py`](src/kantan/types.py) | Shared data models and enums (`ActionType`, `SecurityTier`, `ProposedAction`, `ScreenshotRef`, `ActionResult`). |
| [`agent/`](src/kantan/agent/) | **The brain loop:** [`engine.py`](src/kantan/agent/engine.py) runs the `perceive -> think -> gate -> act -> verify -> shift change` loop; [`state.py`](src/kantan/agent/state.py) tracks current shift tokens/history; [`loop_detector.py`](src/kantan/agent/loop_detector.py) detects stuck loops. |
| [`execution/`](src/kantan/execution/) | **The hands:** [`router.py`](src/kantan/execution/router.py) dispatches approved actions structured-first (Local -> Browser -> OS GUI); [`local_tools.py`](src/kantan/execution/local_tools.py) handles file reading/writing/listing and shell commands. |
| [`inference/`](src/kantan/inference/) | **VLM client & `/bestfit` engine:** [`prompts.py`](src/kantan/inference/prompts.py) and [`client.py`](src/kantan/inference/client.py) talk to your OpenAI-compatible VLM server; [`profiler.py`](src/kantan/inference/profiler.py), [`gguf_meta.py`](src/kantan/inference/gguf_meta.py), [`local_models.py`](src/kantan/inference/local_models.py), [`catalog.py`](src/kantan/inference/catalog.py), [`fit.py`](src/kantan/inference/fit.py), [`downloader.py`](src/kantan/inference/downloader.py), [`runtime_mgr.py`](src/kantan/inference/runtime_mgr.py), [`picker.py`](src/kantan/inference/picker.py), and [`bestfit.py`](src/kantan/inference/bestfit.py) power hardware-aware model picking, discovery, and installation. |
| [`ledger/`](src/kantan/ledger/) | **Persistent memory:** [`store.py`](src/kantan/ledger/store.py) manages `.kantan/ledger.db` in SQLite (`tasks`, `milestones`, `steps` tables) and builds compact shift-change summaries. |
| [`os_adapter/`](src/kantan/os_adapter/) | **OS boundary:** [`base.py`](src/kantan/os_adapter/base.py) defines the cross-platform `OSAdapter` interface; [`windows.py`](src/kantan/os_adapter/windows.py) implements monitor capture, DPI scaling, Win32 `SendInput`, and keep-awake for Windows. |
| [`perception/`](src/kantan/perception/) | **How Kantan sees:** [`capture.py`](src/kantan/perception/capture.py) downscales images, computes perceptual hashes (`dHash`), flags black frames, and auto-prunes temp JPEGs; [`coords.py`](src/kantan/perception/coords.py) maps model coordinates to real monitor pixels; [`browser_dom.py`](src/kantan/perception/browser_dom.py) drives Playwright Chromium and extracts page elements. |
| [`security/`](src/kantan/security/) | **Hard-coded safety:** [`policy_gate.py`](src/kantan/security/policy_gate.py) enforces Tier 1/2/3 rules and single-use tokens; [`action_diff.py`](src/kantan/security/action_diff.py) formats Tier 2 confirmation previews; [`provenance.py`](src/kantan/security/provenance.py) wraps observations in `<untrusted_observation>` tags. |

### Inside `tests/`

| Test File | What It Verifies |
| --- | --- |
| [`test_coords.py`](tests/test_coords.py) | Hypothesis property tests ensuring `< 3 px` round-trip accuracy and bounds safety across 1080p, 1440p, 4K, Retina, and negative-origin multi-monitors. |
| [`test_policy_gate.py`](tests/test_policy_gate.py) | Verifies Tier 1 auto-runs, Tier 2 prompts, Tier 3 hard-blocks (`.ssh`, `.env`, chained commands, `file://`), and single-use approval tokens. |
| [`test_loop_detector.py`](tests/test_loop_detector.py) | Verifies stuck-loop escalation (`RETRY -> ALTERNATIVE -> REPLAN -> PAUSE`) and confirms real progress does not false-trigger. |
| [`test_ledger.py`](tests/test_ledger.py) | Verifies SQLite `PRAGMA synchronous = FULL`, task/milestone/step logging, shift summaries, and zero image blobs stored in SQLite. |
| [`test_capture.py`](tests/test_capture.py) | Verifies image downscaling, black-frame detection, rolling temp file limits, and stale directory cleanup. |
| [`test_engine.py`](tests/test_engine.py) | End-to-end test of `AgentEngine` with mocked OS/VLM/approval handlers verifying Tier 1, Tier 2, Tier 3, shift changes, and full cleanup. |
| [`test_banner.py`](tests/test_banner.py) | Tests small, medium, wide anime-style, and oversized ASCII/Unicode logos, Rich markup safety, and persistence. |
| [`test_repl.py`](tests/test_repl.py) | Unit and CLI tests for the `kantan>` interactive prompt, `/bestfit` & `/logo` commands, and `--logo` / `--no-logo` flags. |
| [`test_profiler.py`](tests/test_profiler.py) | Tests GPU/VRAM (`nvidia-smi`, Apple Silicon, ROCm, CPU-only), RAM, disk headroom, and concurrent runtime probing. |
| [`test_local_models.py`](tests/test_local_models.py) | Tests pure-Python GGUF v2/v3 header parsing, sibling `mmproj` pairing, Ollama API/manifest discovery, and permission safety. |
| [`test_bestfit_fit.py`](tests/test_bestfit_fit.py) | Tests VLM memory/KV math, dynamic quantization, MoE `--cpu-moe` routing, and hardware tier scoring. |
| [`test_catalog_search.py`](tests/test_catalog_search.py) | Tests curated catalog schema, fuzzy search, mocked Hugging Face GGUF search, offline fallback, and similar-model suggestions. |
| [`test_downloader.py`](tests/test_downloader.py) | Tests URL/tag allowlists, disk headroom guards, resumable `.part` + SHA-256 GGUF downloads, Ollama pulls, and `RuntimeManager`. |
| [`test_picker.py`](tests/test_picker.py) | Tests interactive `prompt-toolkit` TUI picker navigation/filtering, non-TTY fallback, and Rich markup sanitization. |
| [`test_bestfit_cli.py`](tests/test_bestfit_cli.py) | End-to-end tests for `/bestfit`, `/bestfit search`, `/bestfit local`, `/bestfit hardware`, and `kantan bestfit`. |

---

## Getting Started

### 1. Install the global `kantan` command

```powershell
# Creates .venv (if needed), installs kantan, and adds a global `kantan` shim to %USERPROFILE%\.local\bin
powershell -ExecutionPolicy Bypass -File .\scripts\install-cli.ps1
```

Or if you prefer setting up the dev environment manually:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

*(Optional, if you want browser automation via Playwright)*:

```powershell
.\.venv\Scripts\playwright.exe install chromium
```

### 2. Install a Local Inference Runtime & Pick a Model with `/bestfit`

> **Prerequisite — Local Inference Runtime Required:** Kantan is a Python orchestrator and does not bundle a GPU inference engine itself. To download and run local models via `/bestfit`, install **at least one** supported local runtime first (Ollama is **optional** — either runtime works):
> - **Ollama** *(easiest setup — handles model + vision projector bundling and background serving automatically)*:
>   `winget install Ollama.Ollama` (or download from [ollama.com](https://ollama.com))
> - **`llama.cpp` (`llama-server`)** *(direct Hugging Face GGUF + `mmproj` downloads, plus `--cpu-moe` offloading)*:
>   `winget install ggml.llamacpp`
>
> **How `/bestfit` picks a backend & where models are stored:**
> - In default `AUTO` mode, `/bestfit` automatically uses whichever runtime it detects on your machine (preferring Ollama if installed, or `llama-server` / GGUF if only `llama-server` is installed). Press **`b`** inside the `/bestfit` picker (or pass `--backend gguf` / `--backend ollama`) to switch backends anytime.
> - **Ollama downloads** are stored in Ollama's local model store (`~/.ollama/models` or `%OLLAMA_MODELS%`).
> - **Hugging Face GGUF downloads** are stored in `~/.kantan/models/` (configurable via `KANTAN_MODELS_DIR`).
> - You can also point Kantan at any external OpenAI-compatible VLM server (LM Studio, vLLM, or cloud API) manually via `.env` or `/url` + `/model`.

Copy `.env.example` to `~/.kantan/.env` (for global access from any directory) or `.env` in your working folder, or let `/bestfit` save `KANTAN_BASE_URL` and `KANTAN_MODEL` for you automatically after activating a model:

```powershell
New-Item -ItemType Directory -Force -Path "$env:USERPROFILE\.kantan" | Out-Null
Copy-Item .env.example "$env:USERPROFILE\.kantan\.env"
```

Edit `.env` to customize your setup:

| Variable | Default | Description |
| --- | --- | --- |
| `KANTAN_BASE_URL` | `http://127.0.0.1:8080/v1` | OpenAI-compatible API base URL |
| `KANTAN_MODEL` | `local-vlm` | Model identifier sent to `/chat/completions` |
| `KANTAN_API_KEY` | `not-needed` | Bearer token (if required by your endpoint) |
| `KANTAN_MAX_IMAGE_EDGE` | `840` | Max pixel edge for downscaled VLM screenshots |
| `KANTAN_JPEG_QUALITY` | `75` | JPEG compression quality for ephemeral frames |
| `KANTAN_DATA_DIR` | `.kantan` | Directory for `ledger.db`, temp screenshots, and browser profile |
| `KANTAN_MODELS_DIR` | `~/.kantan/models` | Directory where Kantan stores downloaded Hugging Face GGUF + `mmproj` models |
| `KANTAN_EXTRA_MODEL_DIRS` | `[]` | Additional directories scanned by `/bestfit local` for standalone `.gguf` files |
| `KANTAN_PREFERRED_BACKEND` | `auto` | Default `/bestfit` backend (`auto`, `ollama`, or `gguf`) |
| `KANTAN_ALLOW_HF_SEARCH` | `true` | Allow `/bestfit search` to query Hugging Face GGUF repositories online |
| `KANTAN_SHOW_LOGO` | `true` | Show the ASCII/Unicode startup logo banner (`--no-logo` to disable) |
| `KANTAN_LOGO_PATH` | *(unset)* | Optional path to a custom logo file (overrides `~/.kantan/logo.txt`) |

### 3. Interactive CLI & Custom Startup Logo

Just type `kantan` from any terminal to launch the interactive CLI session:

```powershell
kantan
```

You can also pass `--logo path\to\art.txt` or `--no-logo` when starting `kantan`. By default, Kantan renders its built-in Braille art logo, or any custom art you save to `~/.kantan/logo.txt` (automatically switching between side-by-side and stacked layouts to fit any logo size).

Inside the `kantan>` prompt, type any plain-language task directly, or use built-in slash commands:

| Slash Command | What It Does |
| --- | --- |
| `/help` | Show available commands |
| `/bestfit` | Detect hardware & open interactive picker of best-fitting local VLMs |
| `/bestfit search <name>` | Search curated & Hugging Face GGUF models (plus similar fitting alternatives) |
| `/bestfit local` | List and activate models already installed on your machine |
| `/bestfit hardware` | Display detected GPU, VRAM, RAM, disk space, and local runtimes |
| `/logo` | Show active logo dimensions and source |
| `/logo set <file>` | Save any ASCII/Unicode art file to `~/.kantan/logo.txt` |
| `/logo paste` | Paste multi-line art directly in the terminal (`END` to save) |
| `/logo reset` | Restore the built-in default logo |
| `/logo off` / `/logo on` | Hide or show the startup logo |
| `/doctor` | Run environment, capture, Playwright, and VLM diagnostics |
| `/history [limit]` | Show recent tasks from the SQLite Task Ledger |
| `/mode [auto\|desktop\|browser]` | View or switch execution mode |
| `/model [name]` | View or switch VLM model |
| `/url [base_url]` | View or switch VLM base URL |
| `/workspace [path]` | View or switch approved workspace directory |
| `/dry-run [on\|off]` | Toggle or set dry-run mode |
| `/clean` | Sweep leftover temporary screenshot directories |
| `/clear` | Clear the terminal screen |
| `/exit`, `/quit` | Exit the interactive CLI |

You can also run one-shot subcommands directly:

```powershell
# Detect your hardware and pick, search, or install the best local VLM
kantan bestfit
kantan bestfit search qwen2.5
kantan bestfit local
kantan bestfit hardware

# Check Python, monitors, screen capture, Playwright, and VLM server connectivity
kantan doctor

# Preview what the agent plans and how PolicyGate classifies actions without executing them
kantan run "List the files in this folder" --dry-run

# Run a real task (modes: auto, desktop, or browser)
kantan run "Summarize README.md and save notes to summary.txt" --mode auto

# View past tasks from the SQLite Task Ledger
kantan history

# Remove any leftover temporary screenshot directories
kantan clean
```

### 4. Run Tests & Linter

```powershell
.\.venv\Scripts\pytest.exe -v
.\.venv\Scripts\ruff.exe check src tests
```

---

## What Is Next?

### Immediate Next Steps (To Try Kantan Today)
1. **Start or connect a VLM server:** Start a local multimodal model server (e.g., `llama-server` with a Qwen2.5-VL / UI-TARS model on port `8080`, Ollama, or LM Studio) or set `KANTAN_BASE_URL` / `KANTAN_API_KEY` in `.env`.
2. **Verify everything is green:** Run `.\.venv\Scripts\kantan.exe doctor` and confirm `VLM` reports **`OK`** (and install Chromium via `.\.venv\Scripts\playwright.exe install chromium` if you want browser tasks).
3. **Run your first test task:** Start with `--dry-run` on a small workspace task to watch the perceive/think/gate loop, then run a real task without `--dry-run`.

### Upcoming Engineering Steps (From `proj_specs/project_specification_architecture.md`)
1. **Live VLM Latency & Grounding Spike:** Benchmark real end-to-end step latency (`pp_tok_s`, `tg_tok_s`, vision encode time) on your hardware with a local VLM and tune prompt/downscaling size.
2. **Windows UI Automation (UIA) Tree Support:** Add native Windows UIA element extraction to `os_adapter/windows.py` so desktop apps expose clickable controls structurally before falling back to raw pixel clicks.
3. **Local Eval Suite (15–20 Tasks):** Add a repeatable benchmark folder of real file, browser, and desktop tasks to measure completion accuracy as prompts and models evolve.
4. **Background Daemon & Mobile Companion (Later Phases):** Expand from the single-run CLI into a background supervisor with HTTPS Bookend snapshots and remote `Approve / Skip / Stop` mobile notifications.
