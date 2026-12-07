# Local-First General Computer-Use Agent (CUA) — Project Specification

> **Document Purpose:** This document defines the product vision, architectural boundaries, technical stack, security model, and phased build plan for a local-first, general-purpose desktop automation agent. It is written both as a living design reference and as a high-signal context blueprint for coding assistants and language models collaborating on implementation.

## 1. Executive Summary

This project is a **local-first, general-purpose desktop daemon** that executes any single plain-language task on a user's computer—ranging from 30-second remote errands to multi-hour repetitive workflows—powered by **local Vision-Language Models (VLMs)** and supervised asynchronously from a mobile companion app.

Rather than streaming live video or hardcoding narrow integrations, the system runs a single unified **perceive → think → policy-gate → act → verify** loop:

* **Prefers structured control over raw pixels:** Uses MCP / CLI tools, Playwright DOM automation, and OS accessibility trees first, falling back to visual coordinate clicking only when an application lacks programmatic interfaces.

* **Runs indefinitely without context decay:** Externalizes task state into a persistent **Task Ledger (SQLite)** and performs automatic **shift-change context resets** when milestones finish or context reaches ~70% capacity.

* **Supervises asynchronously via Bookend Snapshots:** Drops live WebRTC video streaming completely in favor of lightweight (~50 KB) compressed JPEG snapshots sent over standard HTTPS at three key moments: **Start**, **Interrupt**, and **Complete**.

* **Enforces safety outside the model:** A deterministic actor-layer policy engine enforces hard security tiers in execution code, never relying on prompt-layer instructions to stop destructive actions or indirect prompt injection.

## 2. Core Goals & Product Wedge

### Product Wedge

* **Privacy & local ownership:** All screenshots, credentials, files, and model inference remain on the user's machine. Nothing is sent to third-party cloud LLM providers.

* **Zero marginal token cost:** Local execution makes long-running, multi-hour tasks economically viable without API bill anxiety.

* **Asynchronous trust:** Visual proof at task start and completion—paired with one-tap diff approvals for irreversible actions—lets users delegate tasks and walk away without babysitting the screen.

### Core Engineering Goals

1. **Universal task engine:** One unified loop handles any plain-language goal without hardcoding domain-specific modes or bespoke app workflows.

2. **Predictable local latency:** Design around real multimodal step latency (prefill + vision encoding + decode) rather than raw decode tokens/second.

3. **Indefinite runtime resilience:** Survive crashes, memory leaks, OS sleep, and multi-hour task spans via OS supervision, synchronous checkpointing, and automatic resource recycling.

4. **Containment-first guardrails:** Restrict actions by reversibility and blast radius rather than blocking useful everyday applications.

5. **Minimal operational overhead:** Eliminate live video streaming, NAT traversal, and hardware video encoding so engineering effort stays focused on agent reliability.

## 3. General Workload Categories (Illustrative Scope)

The application is designed as a **general-purpose execution layer** over the user's desktop and browser. Specific tasks are prompts supplied at runtime, not hardcoded features. Typical workloads span five broad categories:

* **Local file & document operations:** Locating, organizing, converting, or packaging local files; cleaning up spreadsheets or CSVs; preparing and drafting communications from files on the user's machine while away.

* **Cross-application workflows (bridging apps without APIs):** Extracting data or notes from one desktop or web application, reconciling them in another, and assembling a structured output or report.

* **Authenticated web & portal routines:** Navigating web portals using managed or opt-in attached browser sessions to gather records/receipts, complete multi-page forms, update portal entries, or compile research across multiple sites.

* **Technical, QA, & legacy software tasks:** Checking out repositories, running local verification/test commands, reviewing code diffs, walking through web flows to verify UI behavior, or operating legacy GUI-only desktop software without APIs.

* **Long-running repetitive & batch work:** Working sequentially through multi-item lists (such as bulk web submissions, recurring data entry, or multi-file processing) using the Task Ledger and automatic shift changes to maintain accuracy over hours.

## 4. Intended User Experience & Supervision Model

### End-to-End User Flow

1. **Assign one task:** The user submits a single plain-language task from either the desktop launcher or their mobile companion app.

2. **Verify the Start snapshot:** Once the agent opens the target app, file, or URL, it silently logs a compressed **Start** photo card to the user's mobile feed. One glance confirms the agent understood the target; the user can tap **Stop** early if it went to the wrong place.

3. **Walk away:** The agent executes all read-only and reversible preparation automatically without nagging the user.

4. **Respond only to high-signal alerts:** The user's phone buzzes *only* when the actor-layer Policy Gate blocks an irreversible external action (e.g., sending an email, submitting a final form, deleting a file, posting a review) or encounters an unrecoverable blocker (CAPTCHA, 2FA, repeated loop). The alert includes an **Interrupt** screenshot plus an exact action diff and **Approve / Skip / Stop** buttons.

5. **Confirm via Complete snapshot:** After verifying the end state, the agent captures a **Complete** proof photo, sends a concise summary to the user's phone, wipes all temporary screenshots from disk, and releases the display keep-awake lock.

### Notification Discipline (Feed vs. Push Alerts)

To prevent notification fatigue during long tasks, silent logging is separated from active alerts:

| Event Type | Visual Attachment | Delivery Behavior |
| ----- | ----- | ----- |
| **Start Snapshot** | ~50 KB JPEG of target app/file/URL | Logged silently to mobile feed (no buzz) |
| **Milestone / Progress Update** | Optional thumbnail + ledger counter | Logged silently to mobile feed |
| **Interrupt (Approval / Blocker)** | ~50 KB JPEG + exact action diff (`To`, `File`, `Command`) | **Active push alert** with `Approve`, `Skip`, and `Stop` actions |
| **Complete Snapshot** | ~50 KB JPEG proving finished state | **Active push alert** (for short tasks) or final summary alert (for long tasks) |

## 5. End-to-End Pipeline & Architecture Diagram

### Pipeline Stages

1. **Initialization & Ledger Setup:** The daemon writes the user's goal and initial milestone plan to the persistent **Task Ledger (SQLite)**, acquires an OS keep-awake assertion, and initializes the workspace.

2. **Start Bookend Snapshot:** Immediately after navigating to the initial target, captures and dispatches a ~50 KB Start JPEG to the mobile feed.

3. **Perceive (Structure + Still Frame):** Captures the browser DOM or native accessibility tree (`AXUIElement` / UIA) first, alongside one downscaled still screenshot (**~720–900px long edge**). Screenshots live in RAM or an auto-deleting rolling temp directory—never inside SQLite.

4. **Think (Local VLM):** A single local VLM reads a byte-identical locked system prompt (preserving KV prefix cache), the current Task Ledger summary, and the active observation, emitting a GBNF grammar-constrained tool call or action.

5. **Actor-Layer Policy Gate & Loop Detector:** Deterministic execution code intercepts the proposed action before execution, converts model coordinates via `ScreenSpace <-> ModelSpace`, checks a **tri-signal loop detector** (action-tuple hash + structural DOM/a11y diff + perceptual hash), and enforces the 3-tier security rules.

6. **Act (Structured-First Execution):** Approved actions dispatch through the highest-reliability adapter available:
   1. MCP servers / local CLI tools (highest accuracy, lowest token cost)
   2. Playwright DOM / CDP actions
   3. Native OS accessibility actions (`AXUIElement`) or mouse/keyboard events (fallback)

7. **Verify & Automatic Shift Change:** Confirms step/milestone completion against real UI or filesystem state. When a milestone completes—or context reaches **~70% capacity**—the daemon writes progress to the Task Ledger, flushes the LLM context window, wipes old temp screenshots, recycles the browser process if needed, and starts a fresh work shift seamlessly.

8. **Complete Bookend & Teardown:** Once the full task passes verification (or is stopped by the user), captures the **Complete** proof photo, sends the final summary, deletes all remaining temporary files, and releases the keep-awake lock.

### Architecture Diagram

```mermaid
flowchart TB
    Start(["START: User sends one task<br/>(Desktop Launcher or Mobile Companion)"])

    subgraph Daemon ["Desktop Daemon (OS Supervisor: launchd / Windows Service)"]
        Init["1. Initialize Session & Keep-Awake Lock<br/>Write goal + plan to Task Ledger (SQLite)"]
        StartShot["2. Capture START Snapshot<br/>(Confirm target app / file / URL)"]

        subgraph Shift ["Bounded Work Shift (Disposable LLM Context)"]
            Perceive["3. Perceive: DOM / A11y Tree +<br/>1 Downscaled Frame (~720–900px) in Temp Buffer"]
            Think["4. Think: Single Local VLM (llama.cpp / MLX)<br/>Reads Task Ledger + Active Step (GBNF Tool Calls)"]
            Gate{"5. Actor-Layer Policy Gate<br/>& Tri-Signal Loop Detector"}
            Act["6. Act: MCP / CLI → Playwright →<br/>Native Helper (ScreenSpace ↔ ModelSpace)"]
            Verify{"7. Verify Step /<br/>Milestone Progress"}
        end

        Reset["8. Shift Change (Auto-Reset)<br/>Save to Ledger · Flush LLM Context<br/>Wipe Temp Shots · Recycle Browser"]
        EndShot["9. Capture COMPLETE Snapshot<br/>(Visual proof of finished task)"]
        Teardown["10. Teardown<br/>Delete all temp files · Release Keep-Awake Lock"]
    end

    subgraph Mobile ["Mobile Companion App (React Native or PWA over HTTPS)"]
        Feed["Silent Status Feed<br/>(Start photo, milestone logs, Complete proof)"]
        Alert["High-Signal Push Alert (APNs / FCM / Web Push)<br/>(Interrupt photo + exact action diff:<br/>Approve / Skip / Stop)"]
    end

    End(["END: Final Summary on Mobile & Desktop"])

    Start --> Init --> StartShot
    StartShot -.->|"~50 KB JPEG"| Feed
    StartShot --> Perceive

    Perceive --> Think --> Gate
    Gate -->|"Tier 1: Safe / Reversible"| Act --> Verify
    Gate -->|"Tier 3: Hard-Blocked<br/>(return denial)"| Think
    Gate -->|"Tier 2: Irreversible /<br/>CAPTCHA / Stuck"| Alert

    Alert -->|"Approve / Resume"| Act
    Alert -->|"Skip / Try another path"| Think
    Alert -->|"Stop Task"| Teardown

    Verify -->|"Keep working"| Perceive
    Verify -->|"Milestone done or<br/>context ~70% full"| Reset
    Reset -->|"Reload fresh Ledger"| Perceive
    Verify -->|"Task verified done"| EndShot

    EndShot -.->|"~50 KB JPEG"| Feed
    EndShot --> Teardown --> End
```

## 6. Key Architectural Decisions & Rationale

> **Note for collaborating LLMs:** The decisions below were intentionally finalized after technical stress-testing. Do **not** re-introduce rejected patterns (such as WebRTC streaming, dual-model defaults, SQLite image storage, or custom macOS virtual display drivers) unless explicitly requested.

| Area | Final Decision | Rejected Alternative & Why |
| ----- | ----- | ----- |
| **Remote Visibility** | **Bookend HTTPS photo snapshots** (~50 KB JPEGs at Start / Interrupt / Complete) + interactive approval buttons. | *Rejected: Live WebRTC / LiveKit video streaming.* Local CUA steps take 5–12 seconds; 30fps video adds massive engineering complexity (NAT traversal, HW encoding, iOS reconnect bugs) to show a mostly static screen. |
| **Model Topology** | **Single VLM default** (Qwen2.5-VL / UI-TARS class) handling both planning and grounding. Optional second planner only when free wired memory headroom exceeds ~6 GB. | *Rejected: Always-on dual models (8B planner + 7B VLM).* macOS Metal caps default wired GPU memory at ~2/3 of unified RAM up to 36 GB (~3/4 above). Two resident models + KV caches OOM or thrash swap on 16–24 GB Macs. |
| **Performance Metric** | **End-to-end p50 step latency** measured on a realistic ~6k-token multimodal prompt (`pp_tok_s`, `tg_tok_s`, `vision_encode_ms`) with screenshots downscaled to ~720–900px and KV prefix caching enabled. | *Rejected: Raw decode tokens/second (`tg_tok_s`).* Agent steps are prefill- and vision-dominated (~1,200–2,800 tokens per screenshot vs. ~150–200 decode tokens). Downscaling to ~720p cuts vision prefill by >50%. |
| **Screenshot Storage** | **Ephemeral rolling temp buffer / RAM**, auto-deleted on completion + startup crash sweep. SQLite stores only `{shot_id, sha256, path}` references. | *Rejected: Raw screenshots in LangGraph SQLite state.* Every graph write re-serializes state history, bloating SQLite to gigabytes and degrading step latency. |
| **Display Surface** | **Shared-screen mode as v1 default.** Virtual displays or background targeting (`CGEventPostToPid`) treated as an optional external dependency / gated spike. | *Rejected: Building `virtual_disp.py` in-house.* macOS has no public virtual display API (`CGVirtualDisplay` is private and still shares one cursor/focus per login session); Windows requires elevated signed IddCx drivers. |
| **OS Boundary** | **Python orchestration + thin native Swift helper (macOS v1)** (Win32/UIA helper for Windows v2). | *Rejected: Pure Python / PyObjC.* `AXUIElement` traversal via PyObjC suffers heavy XPC overhead on large Electron/Chrome trees, and native code is cleaner for ScreenCaptureKit and IOKit power assertions. |
| **Browser Strategy** | **Two explicit modes:** `Managed` (Playwright Chromium with isolated profile, default) and `Attached` (CDP via `--remote-debugging-port` + explicit non-default `--user-data-dir`, opt-in with security badge). | *Rejected: Assuming Playwright attaches seamlessly to user Chrome.* Chrome requires a non-default `--user-data-dir` for remote debugging, and CDP exposes session cookies to local processes. |
| **Hardware Profiling** | **Measure actual usable wired/VRAM budget** (`recommendedWorkingSetSize`, `hw.memsize`, `iogpu.wired_limit_mb`, NVML/AMD/Intel fallbacks) and cache by hardware hash. | *Rejected: Hardcoding RAM tiers or relying on `psutil`/`pynvml` alone.* `psutil` cannot see GPU memory and `pynvml` is NVIDIA-only. |
| **MoE Offloading** | **Platform-aware MoE strategy:** Discrete GPU + high RAM machines (Windows/Linux) use `llama.cpp` `--cpu-moe` / expert caching; Apple Silicon uses MoE strictly when total weights fit within unified wired memory (decode bandwidth win). | *Rejected: Claiming VRAM/RAM expert split applies to Apple Silicon.* Apple Silicon uses unified memory with no PCIe VRAM/RAM split. |
| **Crash & Pause Recovery** | **Always re-observe + diff on wake.** LangGraph `SqliteSaver(durability="sync")` under `launchd` / Windows Service. | *Rejected: Blind checkpoint replay.* After a crash or multi-hour pause, UI state, sessions, or page positions have changed. |

## 7. Tech Stack

| Layer | Choice | Purpose & Implementation Notes |
| ----- | ----- | ----- |
| **Local Inference** | `llama.cpp` (`llama-server`) / `mlx-vlm` (macOS) | Serves local VLMs with Metal/CUDA acceleration, KV prefix caching, and GBNF grammar-constrained tool calls. |
| **Orchestration & Ledger** | Python 3.12+ · LangGraph · SQLite (`durability="sync"`) | Executes the bounded work-shift graph, manages interrupts/resumes, and maintains the structured Task Ledger (text + temp file references only). |
| **Structured Tools** | MCP (Model Context Protocol) · Local CLI Wrappers | Exposes scoped filesystem, git/dev, and structured utility tools so the agent avoids pixel-clicking whenever a deterministic tool exists. |
| **Browser Automation** | Playwright (Python) | Runs `Managed` (isolated) and `Attached` (opt-in CDP) browser modes with direct DOM actions and `set_input_files()` uploads. |
| **Native OS Layer** | Swift CLI/IPC Helper (macOS v1) · Win32/UIA Helper (Windows v2) | Owns ScreenCaptureKit still captures, `AXUIElement` tree extraction, IOKit power assertions (`caffeinate`-style), and display metadata. |
| **Coordinate Contract** | Dedicated `ScreenSpace <-> ModelSpace` Python module | Single source of truth mapping downscaled model output coordinates across Retina 2x, fractional scaling, and multi-monitor layouts (property-tested to <3 px error). Includes all-black/secure-frame detection. |
| **Background Supervisor** | `launchd` (macOS) · Windows Service (v2) | Keeps the daemon alive across crashes/reboots and triggers startup temp-file cleanup and unfinished-task inspection. |
| **Mobile Supervision** | Dedicated Mobile Companion (React Native or PWA) + Lightweight HTTPS / Push Relay (Expo Push / APNs / FCM) | Communicates with the desktop daemon over a clean JSON + image HTTPS API to deliver Start/Interrupt/Complete ~50 KB photo cards and interactive `Approve / Skip / Stop` callbacks with zero video streaming overhead. |
| **Packaging & Evals** | Apple Developer ID Signing + Notarization · Local Eval Harness | Stable signing identity preserves macOS Accessibility and Screen Recording TCC grants across rebuilds. Deterministic 15–30 task eval suite gates model, prompt, and downscaling changes. |

## 8. Security & Actor-Layer Guardrail Model

Indirect prompt injection against hybrid web-OS agents has been demonstrated at up to ~50% end-to-end attack success rates (RedTeamCUA, ICLR 2026). Therefore, **security is enforced deterministically in the execution layer outside the model's reach**, never solely via system prompt instructions.

### Four Defense Layers

1. **Scoped Containment:** Default browser runs in an isolated managed profile; filesystem tools are scoped to user-approved working directories (`Desktop`, `Documents`, `Downloads`, or explicitly granted project paths).

2. **Provenance Labeling:** Every input carries an explicit trust tag (`trusted_instruction` vs. `untrusted_observation`). Page text and screen contents are never promoted into the instruction channel.

3. **Actor-Layer Policy Engine (3 Tiers):** Every proposed tool call or UI action is evaluated in code before execution:
   * **Tier 1 — Auto-Run (Reversible & Read-Only):** Searching approved directories, reading files/diffs, browsing pages, running local tests, filling form inputs, creating email/comment drafts. Runs silently and logs to the Task Ledger.
   * **Tier 2 — Pause & Confirm (Irreversible or External Side Effects):** Sending emails/messages, submitting final forms or purchases, posting public comments/PR reviews, deleting or overwriting files, executing unknown shell commands. Blocks execution, captures an Interrupt frame, and pushes an **exact action diff** (`Action`, `Recipient/URL`, `File/Command`) to the user's phone. Approval grants a single-use token for that exact call only.
   * **Tier 3 — Hard-Blocked (No Approval Path):** Reading/exfiltrating SSH keys (`~/.ssh`), `.env` files, password managers, Keychain dumps, browser credential stores outside the active session, or modifying OS security/TCC settings. Unconditionally denied by the actor; returns a permission-denied message to the model.

4. **Loop & Capture Watchdogs:**
   * **Tri-Signal Loop Detector:** Combines action-tuple hash + structural DOM/a11y diff + perceptual hash (pHash) with an escalation ladder (`retry with variation -> try alternative element -> re-plan -> pause & alert user`) to avoid false pauses on animated pages or missed loops on static ones.
   * **Capture Health Watchdog:** Detects consecutive identical or all-black frames (screen sleep, secure password prompt, locked display) and immediately halts execution rather than clicking blind.

## 9. Proposed Monorepo Layout

```text
local-cua/
├── PROJECT_SPEC.md                     # This specification
├── pyproject.toml                      # Workspace & Python dependency management
├── apps/
│   ├── desktop-daemon/                 # Core Python daemon
│   │   ├── src/daemon/
│   │   │   ├── main.py                 # Entrypoint, launchd lifecycle, startup sweep
│   │   │   ├── ledger/                 # SQLite Task Ledger + migrations
│   │   │   ├── agent/
│   │   │   │   ├── graph.py            # LangGraph workflow & shift-change controller
│   │   │   │   ├── state.py            # Lightweight state schema (refs only, no blobs)
│   │   │   │   └── loop_detector.py    # Tri-signal loop detector + escalation ladder
│   │   │   ├── inference/
│   │   │   │   ├── profiler.py         # Hardware wired-memory/VRAM probe + multimodal bench
│   │   │   │   ├── runtime_mgr.py      # llama-server / mlx-vlm lifecycle & GBNF grammars
│   │   │   │   └── downloader.py       # Resumable model + mmproj fetcher w/ checksums
│   │   │   ├── perception/
│   │   │   │   ├── capture.py          # Downscaling (~720-900px) & rolling temp buffer
│   │   │   │   ├── coords.py           # ScreenSpace <-> ModelSpace contract
│   │   │   │   └── browser_dom.py      # Playwright Managed & Attached CDP modes
│   │   │   ├── security/
│   │   │   │   ├── policy_gate.py      # Deterministic 3-tier actor-layer enforcement
│   │   │   │   ├── provenance.py       # Trust tagging (instruction vs. observation)
│   │   │   │   └── action_diff.py      # Human-readable preview generator for Tier 2
│   │   │   ├── execution/
│   │   │   │   ├── router.py           # Structured-first adapter (MCP/CLI -> DOM -> OS)
│   │   │   │   └── mcp_client.py       # Local MCP tool host
│   │   │   └── notify/
│   │   │       └── api_client.py       # Outbound HTTPS snapshots + push/approval callbacks
│   │   └── tests/
│   │       ├── test_coords.py          # Property tests across Retina/fractional/multi-monitor
│   │       ├── test_policy_gate.py     # Tier 1/2/3 & prompt-injection boundary tests
│   │       └── test_loop_detector.py   # Animation false-positive & stuck-loop tests
│   ├── macos-helper/                   # Thin Swift CLI/IPC binary (ScreenCaptureKit, AX, IOKit)
│   ├── mobile-companion/               # React Native app or PWA (feed, snapshots, approvals)
│   ├── push-relay/                     # Lightweight HTTPS push & device-token relay
│   ├── evals/                          # Frozen 15-30 task suite + latency/accuracy scorecards
│   └── packaging/                      # Developer ID signing, notarization, launchd plists
└── docs/
    └── decisions/                      # ADRs for future architectural changes
```

## 10. Phased Build Plan & Go/No-Go Gates

### Phase 0 — Feasibility Spikes (1 Week)

* **Spike A (Real Multimodal Latency):** Measure actual `pp_tok_s`, `tg_tok_s`, and `vision_encode_ms` on target hardware (e.g., Apple Silicon Mac and/or RTX desktop) using a realistic ~6k-token prompt + 720p vs. 1080p screenshot with KV prefix caching enabled.

* **Spike B (Native Helper & Coordinate Accuracy):** Build the minimal Swift helper for ScreenCaptureKit + `AXUIElement` + IOKit power assertions, and verify `ScreenSpace <-> ModelSpace` property tests hit under 3 px error on Retina and multi-monitor displays.

* **Gate:** Confirm acceptable p50 step latency (target: <= 12 s/step) and single-VLM memory fit without swap thrashing.

### Phase 1 — Core Local Engine & Lean Eval Suite

* Implement the LangGraph single-VLM loop, SQLite Task Ledger (`durability="sync"`), rolling auto-deleting temp screenshot buffer, Playwright Managed mode, and structured-first MCP/CLI tool routing.

* Build an initial **15–20 task local eval suite** spanning file operations, browser forms, and simple technical tasks.

* Set up Developer ID code signing early so macOS TCC permissions persist across local rebuilds.

* **Gate:** >= 50% reliable end-to-end completion on the local eval suite with zero SQLite bloat or unrecovered crashes.

### Phase 2 — Security Gate, Shift Changes & Mobile Companion

* Implement the deterministic 3-tier `policy_gate.py`, provenance tagging, action-diff generator, tri-signal loop detector, and capture-health watchdog.

* Implement automatic **Shift Change** context resets (~70% context / milestone boundary) and periodic browser recycling.

* Stand up the HTTPS snapshot/approval API, lightweight push relay, and mobile companion frontend (React Native or PWA) supporting Start/Interrupt/Complete ~50 KB photo cards and `Approve / Skip / Stop` callbacks.

* **Gate:** Agent completes a multi-hour repetitive task cleanly across multiple shift changes and correctly halts/prompts on all Tier 2 and Tier 3 security test cases.

### Phase 3 — Polish, Attached Mode & Cross-Platform Expansion

* Add opt-in `Attached` Chrome CDP mode with explicit session warnings.

* Package installer/updater preserving signing identity + resumable model/mmproj downloader.

* Port the thin OS helper to Windows (`Win32 / UIA` + discrete-GPU `--cpu-moe` profiling) and Linux (`Xvfb / Wayland`) against the exact same Python daemon contract.

## 11. Explicit Non-Goals (v1)

To protect shipping velocity and system reliability, the following are explicitly **out of scope for v1**:

* Real-time 30fps WebRTC / LiveKit video streaming or remote touch takeover (use existing tools like Tailscale + Screen Sharing / Parsec if manual desktop control is ever needed).

* Custom in-house macOS virtual display drivers (`CGVirtualDisplay`) or Mac App Store distribution.

* Hardcoded vertical/domain-specific modes (e.g., bespoke ATS scrapers or single-app bots).

* Running the agent under a secondary macOS user account (defer full OS-user isolation until post-v1).