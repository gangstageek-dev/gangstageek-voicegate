![GangstaGeek™ - VoiceGate](assets/hero.svg)

# GangstaGeek™ - VoiceGate

**A local voice-identity gate for talking to your AI in a crowded room.**

If you use an AI assistant by voice — Muse, or any agent you drive from your
own machine — a crowded room is a problem: other people's voices, a TV, or a
smart speaker can end up in the transcript as if *you* said them. VoiceGate
fixes that at the source. It listens only when you push to talk, checks the
voice against your own enrolled voiceprint **before** transcribing anything,
and only then hands a verified transcript to your assistant.

- **Verify first** — speaker embedding (NVIDIA NeMo TitaNet-small via
  sherpa-onnx) compared against your enrollment. Not you? The audio is
  discarded locally. Nothing is transcribed, nothing is queued, nothing
  leaves the machine.
- **Transcribe second** — Whisper base.en (via sherpa-onnx) runs only after
  acceptance, entirely on-device.
- **Route third** — the verified transcript is written as an atomic JSON
  packet into `queue/inbox/`, routed by its opening word, for your assistant
  (or any watcher process) to pick up.

No always-listening. No cloud. No raw-audio archive. Rejected audio is
discarded; only metadata is logged.

## Why

Voice is the fastest way to drive an agent, but a live voice call gives your
assistant words as text — no voiceprint, no way to know who actually spoke.
In a studio, classroom, workshop, or living room, that means anyone in
earshot can "talk to" your assistant. VoiceGate is the layer in front:
push-to-talk capture on your own machine, identity check first, and a
verified packet queue your assistant polls. Other people in the room use the
keyboard; only your verified voice becomes a command.

## Architecture

```
mic (push-to-talk, Enter start/stop, 30s cap)
  └─> trim silence
        └─> TitaNet-small embedding ── cosine vs enrollment
              ├─ score < 0.45        REJECT  (audio discarded, metadata log)
              ├─ 0.45 ≤ score < 0.60 STEP-UP (repeat closer, nothing queued)
              └─ score ≥ 0.60        ACCEPT
                    └─> Whisper base.en transcribe (local)
                          └─> route by opening word
                                └─> queue/inbox/<id>.json  (atomic write)
                                      └─> your assistant / watcher polls the queue
```

Thresholds are configurable and should be calibrated on your voice, mic,
and room (see *Calibration* below).

## Install

Requirements: Python 3.10+ (developed on 3.12), a microphone, macOS or Linux.

```bash
git clone <this-repo> voicegate && cd voicegate
./setup.sh
```

`setup.sh` creates `.venv/`, installs `requirements.txt`
(`sherpa-onnx`, `numpy`, `sounddevice`), and downloads the two models into
`models/`:

| Model | File(s) | Source |
|---|---|---|
| Speaker embedding | `models/nemo_en_titanet_small.onnx` (~38 MB) | sherpa-onnx release `speaker-recongition-models` (upstream spelling) |
| Speech-to-text | `models/sherpa-onnx-whisper-base.en/` containing `base.en-encoder.onnx`, `base.en-decoder.onnx`, `base.en-tokens.txt` (int8 variants also in the archive) | sherpa-onnx release `asr-models`, archive `sherpa-onnx-whisper-base.en.tar.bz2` |

Models are **not** in this repo (see `.gitignore`); setup downloads them from
the sherpa-onnx project releases. Manual equivalents:

```bash
mkdir -p models && cd models
curl -LO https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/nemo_en_titanet_small.onnx
curl -LO https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-whisper-base.en.tar.bz2
tar xjf sherpa-onnx-whisper-base.en.tar.bz2 && rm sherpa-onnx-whisper-base.en.tar.bz2
```

## Enroll your voice

Record 8 enrollment clips (6 seconds each) in a terminal, so your OS can
grant microphone permission:

```bash
.venv/bin/python scripts/record_enrollment.py enroll
.venv/bin/python scripts/record_enrollment.py test   # 6 held-out clips
```

Then build the enrollment embedding and check separation:

```bash
.venv/bin/python scripts/bench.py \
  --model models/nemo_en_titanet_small.onnx \
  --enroll clips/enroll --test clips/test \
  --save-enrollment enrollment/speaker-titanet.npy \
  --out results/bench.json
```

Add `--impostor clips/impostor` with clips of other voices (or TV/radio
recordings) to measure false-accept margin. Your clips and the enrollment
embedding are biometric data — they stay local; `clips/`, `enrollment/`,
`queue/`, and `logs/` are gitignored. **Never commit or share them.**

## Usage

```bash
.venv/bin/python scripts/voicegate.py
# Enter = start talking, Enter = stop, q + Enter = quit
```

Handy alias (zsh/bash):

```bash
alias voicegate="cd ~/voicegate && .venv/bin/python scripts/voicegate.py"
```

Then just type `voicegate` in a terminal.

Pipeline test on a recorded clip:

```bash
.venv/bin/python scripts/voicegate.py --file clips/test/speaker-test-01.wav
```

### Configuration

CLI flags override environment variables:

| Flag | Env | Default | Meaning |
|---|---|---|---|
| `--speaker` | `VOICEGATE_SPEAKER` | `speaker` | label written into packets |
| `--enrollment` | `VOICEGATE_ENROLLMENT` | `enrollment/speaker-titanet.npy` | enrollment embedding |
| `--accept` | `VOICEGATE_ACCEPT` | `0.60` | accept threshold |
| `--step-up` | `VOICEGATE_STEP_UP` | `0.45` | step-up (repeat) threshold |
| `--routes` | `VOICEGATE_ROUTES` | `gg:gg,note:note` | `prefix:route` list; first is default |
| `--device` | `VOICEGATE_DEVICE` | `local` | device label in packets |
| `--max-seconds` | `VOICEGATE_MAX_SECONDS` | `30` | recording cap |

Routes: if the transcript starts with a configured prefix word, the packet
goes to that route; otherwise the first route. Customize for your setup,
e.g. `--routes "assistant:assistant,note:note,team:team"`.

### Packet format

Accepted speech lands in `queue/inbox/<id>.json`:

```json
{
  "created_at": "2026-12-25T07:33:24-05:00",
  "device": "local",
  "speaker_score": 0.7742,
  "source": "mic",
  "audio_seconds": 2.78,
  "audio_retained": false,
  "id": "20261225T073324-924-a1b2c3",
  "speaker": "speaker",
  "decision": "accept",
  "route": "gg",
  "transcript": "GG, can you hear exactly what I'm saying?",
  "asr_model": "whisper base.en (sherpa-onnx)",
  "speaker_model": "nemo_en_titanet_small",
  "asr_seconds": 1.56
}
```

Your assistant (or a small watcher) polls `queue/inbox/`, claims a packet by
moving it to `queue/processing/`, acts on the transcript, and moves it to
`queue/done/` — each packet processed exactly once. No raw audio or
embedding is ever included in a packet.

## Calibration

Do not trust the default thresholds blindly — calibrate on your voice, mic,
and room:

1. Enroll with 8 clips; hold out 6 test clips.
2. Collect impostor clips: other people, TV, smart-speaker playback, and a
   recording of your own voice played back.
3. Run `bench.py` and look at the separation gap (lowest true score minus
   highest impostor score). Set `--accept` comfortably below your lowest
   true score and well above the highest impostor score; set `--step-up`
   between the impostor ceiling and accept.
4. Re-check when you change mic, room, or enrollment.

## Proven results (one-speaker bench)

From the original build (Intel MacBook Pro, macOS, built-in mic), one
enrolled speaker, TitaNet-small (192-dim, ~45 ms/embed):

- 8 enrollment clips, 6 held-out test clips: true-speaker scores
  **0.840–0.927** (mean 0.896).
- 5 synthetic impostor voices: **−0.068–0.009**. Separation gap **0.832**.
- Pipeline test: true clip verified at 0.905 with exact transcript;
  impostor rejected at −0.002, no packet, audio discarded.
- Live push-to-talk packets verified in the 0.77–0.93 range in normal room
  use; Whisper base.en transcribed a ~10 s command in ~1.5 s.

These are one speaker in one room, not a benchmark claim. Your numbers will
differ — that's what the bench is for.

## Security model

Read this before relying on VoiceGate for anything that matters.

- **A voice match is an identity signal, not authorization.** It says "this
  sounds like the enrolled speaker." It must never, by itself, authorize
  sending, posting, publishing, filing, spending, deleting, permission
  changes, or sharing private data. Keep exact-words/tap approval for
  sensitive actions in your assistant layer.
- **Replay risk is real.** A recording of the enrolled voice played at the
  mic can match. Push-to-talk limits exposure (someone must be at the
  keyboard), but this is not liveness detection and not a password
  replacement.
- **Privacy is local by design.** Verification and transcription run
  on-device; rejected audio is discarded; accepted audio is not retained
  (`audio_retained: false`); only metadata is logged. The enrollment
  embedding is biometric data — protect it like a credential and never
  commit it.
- **Thresholds are a tradeoff.** Higher accept = fewer false accepts, more
  step-ups. Calibrate with real impostors, including playback.

## Limitations

- Push-to-talk in a terminal; no menu-bar/global hotkey yet, and no
  always-listening mode (by design — that needs its own consent decision).
- Single enrolled speaker. Multi-speaker enrollment is future work.
- English ASR (Whisper base.en); swap the model for other languages.
- Bench numbers above are one speaker/one room; a 50/50 true/impostor trial
  run is recommended before teaching or product use.

## Licenses

VoiceGate code: MIT (see `LICENSE`). Third-party components are **not**
bundled in this repo; `setup.sh` downloads them from their publishers:

- **sherpa-onnx** (runtime library) — Apache-2.0.
- **Whisper base.en weights** (OpenAI) — MIT; OpenAI's repo states code and
  model weights are MIT-licensed. The ONNX export is by the sherpa-onnx
  project.
- **TitaNet-small weights** (NVIDIA NeMo) — the NGC model card states use is
  covered by the NeMo Toolkit license (Apache-2.0); the ONNX export is by
  the sherpa-onnx project. Note: some third-party listings label TitaNet
  variants CC-BY-4.0, so if you redistribute the weights or build a product
  on them, verify the current terms on the NGC model card yourself.

See `NOTICE` for attribution details. This summary is not legal advice.

## Credits

Built by Juan K. Wilson Jr. (GangstaGeek™) — street knowledge, machine
intelligence. Enrich. Empower. Equip.

## How the flow works

![VoiceGate flow schematic](assets/flow.svg)

```mermaid
flowchart LR
    A[Push to talk<br/>Enter start / Enter stop] --> B[Verify voice<br/>TitaNet-small vs enrolled voiceprint]
    B -->|score ≥ 0.60 accept| C[Transcribe<br/>Whisper base.en, local]
    B -->|0.45–0.60 step-up| D[Repeat / move closer<br/>nothing queued]
    B -->|< 0.45 reject| E[Audio discarded locally<br/>no transcript, no packet]
    C --> F[Atomic JSON packet<br/>route by opening word]
    F --> G[Your assistant<br/>claims once, acts, archives]
```

Verify first, transcribe second, route third — everything local. A voice
match is an identity signal, not authorization: sensitive actions still
require exact-words approval.
