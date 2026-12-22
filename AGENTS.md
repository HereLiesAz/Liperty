## Workflow outcomes and events

Before polling GitHub, read what the repo already records.

- **Where to look:** `.github/workflows/README.md` lists outcomes by original workflow (Execution: Central or Local). Append `&view=json` to a badge URL for the exact `execution_repository`, `run_id`, `attempt`, `run_url` and, when available, `logs_url`. Append `&view=run` for the stored outcome/log directory or native execution. After cloning a template, verify the badge URL uses the new repository ID and confirm it in JSON when an outcome exists.
- **Logs:** central outcomes and logs live on the original repository's `workflow-outcomes` branch under `runs/<run-id>/<attempt>/` (primary) or `runs/1504479950/<run-id>/<attempt>/` (secondary). Use the JSON or terminal Check Run rather than guessing the path. Concatenate numbered ZIP parts if needed. Local CI logs remain in native Actions. A green hand-off tracker is not a green execution; a pending archive is not missing or failed.
- **Live reporting:** subscribe to the PR (`subscribe_pr_activity`) where available and use [the Worker progress stream](https://github.com/HereLiesAz/workflows/blob/main/docs/WORKFLOW_OUTCOMES.md#live-progress-subscriptions) for run/job lifecycle and archive updates. Reconnect with the last sequence; identify runs by execution repository, run ID and attempt. Never put bearer credentials in URLs. Do not poll, sleep, add a reporting workflow, or dispatch a duplicate run just to get results.
- **Execution:** ordinary CI stays in the target repository; the Worker directly dispatches eligible registered central workflows without a runner-bound gateway. The secondary account is CodeQL-only overflow, not another controller; do not copy central secrets or choose an executor in target workflow requests.
- **How automation works here:** workflows are centralized in `HereLiesAz/workflows` (public; you need no access to it and should not ask for it, everything you need is in this section). The files in `.github/workflows/` are trackers that only hand off. The real source lives in the controller's `registry/<repository-id>/`. A Worker (`workflows.hereliesaz.workers.dev`) receives this repo's webhooks, matches them to the registered triggers and dispatches the shared implementation. Results return as commit statuses and Check Runs on the commit. This repo's own CI (one workflow, the only one allowed to stay local; it reports with the `ci-report` action) runs in this repo, and its progress is on the controller's `ci-status` branch under `repositories/<repository-id>.json`.
- **Rules:** you MUST use the generalized workflows. Do not add a new workflow file here to get new automation: sync rejects an unregistered workflow file, and editing a tracker changes nothing that runs. Do not hard-code a repository name, copy a central secret, or choose an executor. At most one local CI per repository.
- **Setting up or changing a workflow:** submit the capability to `HereLiesAz/workflows` (use its "Generalized workflow submission" issue form, or a PR built from `templates/generalized-workflow.yml`). The workflow must declare `# workflow-policy: generalized-v1` and a generic `# workflow-purpose:`, take a required `target_repository` input, parameterize every repository-specific path, branch, package ID and artifact, declare each secret as `# required-secret: NAME | purpose` (reuse names from `policy/workflow-policy.json#secret_catalog`) and start with a `policy_secret_preflight` job. Scripts and composite actions that belong to this project stay here; the central run checks this repo out at the triggering SHA. After it merges, run "Sync repository workflows" (`sync-repository.yml`) for this repo. Full rules: https://github.com/HereLiesAz/workflows/blob/main/docs/WORKFLOW_POLICY.md and https://github.com/HereLiesAz/workflows/blob/main/docs/REPOSITORY_ONBOARDING.md.
- **Where a failure is:** a central run executes in the controller's Actions (or the overflow `Azcamehere/workflows-overflow`), never here. Read its archived log on `workflow-outcomes` (above) before opening the controller. A failed sync is a `sync-repository` run in the controller.
- **Bots:** summaries and "review unavailable" notices are information, not tasks. Act only on a finding you have verified.
- **Honesty:** if you could not run a check, say so. A pending check is not a passing one.

# AGENTS.md

Guidance for AI agents (WARP, Claude, etc.) working in this repo.

> **The maintained, authoritative contributor guide is [`CLAUDE.md`](CLAUDE.md).** Read it first — it has the full architecture, conventions, pitfalls, and current model/backend facts. This file is a short orientation only.

## Project overview

**Liperty** is a real-time, on-device Visual Speech Recognition (VSR) and Voice Reconstruction app: it converts lip movements into text, or reconstructs speech via bone-conduction / electrolarynx pipelines.

### Key facts
- **Platform**: Android (Kotlin-first, C++/NDK for OpenCV + KenLM). minSdk 26.
- **Production VSR**: **SyncVSR** (visual-only, LRS3-trained), served by `OnnxModelEngine` via **ONNX Runtime Mobile** — seq2seq encoder + attention decoder by default, CTC head as a low-RAM fallback. Auto-AVSR is a legacy/alternate ONNX backend; the TFLite phoneme path is legacy/auxiliary only. (Backend selected by `MainActivity.VSR_BACKEND`.)
  - ⚠️ Accuracy is **not yet validated on in-domain data** (only eval = 100% WER on out-of-distribution GRID — see `docs/EVAL_RESULTS_2026-05-13.md`).
- **Vision**: MediaPipe face mesh (468 landmarks) + JNI/OpenCV 4.13.0 lip-crop/normalization.
- **Voice reconstruction / SSI**: multimodal contact-mic + accelerometer fusion; glottal-carrier BC mode + electrolarynx capture.
- **Privacy**: no cloud inference; biometric data is RAM-only except the explicitly-consented, user-deletable on-device personalization store. The app declares `INTERNET` for the one-time first-launch model download (`setup/ModelDownloadManager.kt`) and explicit Settings update checks. Recognition never uses the network.

## Setup & build
```bash
./setup_libs.sh          # OpenCV SDK + MediaPipe .task + models; patches AGP 9 / JDK 17
./gradlew assembleDebug  # build (JDK 17)
./gradlew testDebugUnitTest
```
Large ML models are pruned from the APK and downloaded on first launch. Physical devices are required for real ML/sensor/vibrator testing.

## Coding guidelines
- **Backends are swappable via `ModelEngine`** — never touch a concrete engine from `VSRInference`. Wrap delegate init in try/catch with CPU fallback.
- **Zero-allocation** camera callbacks: reuse buffers (`BitmapPool`); use JNI for >30 Hz frame work.
- **Compose** UI; state in `ViewModel`/`TranscriptionManager` (StateFlow).
- **Legal/BIPA/GDPR**: never write raw frames, landmarks, or audio to persistent storage; never bypass the consent gate. `PrivacyTest` enforces this.

Consult [`docs/TODO.md`](docs/TODO.md) for what's shipped vs planned before starting a task.
