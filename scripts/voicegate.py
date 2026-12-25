#!/usr/bin/env python3
"""VoiceGate — local push-to-talk voice-identity gate.

Verify first (speaker embedding vs your enrollment), transcribe second
(Whisper via sherpa-onnx, only after acceptance), route third (atomic JSON
packet queue). Rejected audio is discarded; only metadata is logged.
No raw-audio retention. Everything runs locally; nothing leaves the machine.

Usage:
  voicegate.py                 # push-to-talk: Enter = start, Enter = stop, q = quit
  voicegate.py --file clip.wav # pipeline test on one 16 kHz wav

Configuration (CLI flags override environment variables):
  --speaker NAME          VOICEGATE_SPEAKER      label written into packets (default: speaker)
  --enrollment PATH       VOICEGATE_ENROLLMENT   enrollment .npy (default: enrollment/speaker-titanet.npy)
  --accept FLOAT          VOICEGATE_ACCEPT       accept threshold (default: 0.60)
  --step-up FLOAT         VOICEGATE_STEP_UP      step-up threshold (default: 0.45)
  --routes SPEC           VOICEGATE_ROUTES       "prefix:route,prefix:route" (default: "gg:gg,note:note")
  --device NAME           VOICEGATE_DEVICE       device label in packets (default: local)
  --max-seconds INT       VOICEGATE_MAX_SECONDS  recording cap (default: 30)

Routes: if the transcript starts with a configured prefix word, the packet is
routed to that route; otherwise it goes to the first route in the list.
Customize freely, e.g. --routes "assistant:assistant,note:note,team:team".
"""
import argparse, json, math, os, re, select, sys, tempfile, time, uuid
from datetime import datetime
from pathlib import Path

import numpy as np
import sherpa_onnx

ROOT = Path(__file__).resolve().parent.parent
SR = 16000

# Populated by configure() in main().
SPEAKER = "speaker"
DEVICE = "local"
ACCEPT = 0.60
STEP_UP = 0.45
MAX_SECONDS = 30
ROUTES = [("gg", "gg"), ("note", "note")]
_enroll = None
_extractor = None
_asr = None


def parse_routes(spec):
    routes = []
    for part in spec.split(","):
        part = part.strip().lower()
        if not part:
            continue
        prefix, _, route = part.partition(":")
        routes.append((prefix.strip(), (route or prefix).strip()))
    return routes or [("gg", "gg")]


def configure(args):
    global SPEAKER, DEVICE, ACCEPT, STEP_UP, MAX_SECONDS, ROUTES, _enroll, _extractor
    SPEAKER = args.speaker
    DEVICE = args.device
    ACCEPT = args.accept
    STEP_UP = args.step_up
    MAX_SECONDS = args.max_seconds
    ROUTES = parse_routes(args.routes)

    enroll_path = Path(args.enrollment)
    if not enroll_path.is_absolute():
        enroll_path = ROOT / enroll_path
    if not enroll_path.exists():
        raise SystemExit(
            f"Enrollment file not found: {enroll_path}\n"
            "Record clips with scripts/record_enrollment.py, then create the "
            "embedding with scripts/bench.py --save-enrollment "
            "enrollment/speaker-titanet.npy (see README).")
    _enroll = np.load(enroll_path)

    model = ROOT / "models" / "nemo_en_titanet_small.onnx"
    if not model.exists():
        raise SystemExit(f"Speaker model not found: {model}\nRun ./setup.sh (see README).")
    _extractor = sherpa_onnx.SpeakerEmbeddingExtractor(
        sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=str(model), num_threads=2, provider="cpu"))


def load_asr():
    global _asr
    if _asr is None:
        m = ROOT / "models" / "sherpa-onnx-whisper-base.en"
        if not m.exists():
            raise SystemExit(f"Whisper model not found: {m}\nRun ./setup.sh (see README).")
        _asr = sherpa_onnx.OfflineRecognizer.from_whisper(
            encoder=str(m / "base.en-encoder.onnx"),
            decoder=str(m / "base.en-decoder.onnx"),
            tokens=str(m / "base.en-tokens.txt"),
            num_threads=4)
    return _asr


def trim_silence(x, thresh=0.01):
    idx = np.where(np.abs(x) > thresh)[0]
    if len(idx) == 0:
        return x
    pad = SR // 4
    return x[max(0, idx[0] - pad): min(len(x), idx[-1] + pad)]


def embed(x):
    stream = _extractor.create_stream()
    stream.accept_waveform(sample_rate=SR, waveform=np.ascontiguousarray(x, dtype=np.float32))
    stream.input_finished()
    v = np.array(_extractor.compute(stream), dtype=np.float32)
    return v / (np.linalg.norm(v) + 1e-9)


def transcribe(x):
    rec = load_asr()
    stream = rec.create_stream()
    stream.accept_waveform(SR, np.ascontiguousarray(x, dtype=np.float32))
    rec.decode_stream(stream)
    return stream.result.text.strip()


def parse_route(text):
    t = re.sub(r"[^a-z ]", "", text.lower()).strip()
    for prefix, route in ROUTES:
        if t.startswith(prefix):
            return route
    return ROUTES[0][1]


def log_meta(entry):
    logs = ROOT / "logs"; logs.mkdir(exist_ok=True)
    with open(logs / "voicegate.jsonl", "a") as f:
        f.write(json.dumps(entry) + "\n")


def process(x, source="mic"):
    """Returns (decision, score, packet_or_None)."""
    x = trim_silence(np.asarray(x, dtype=np.float32))
    dur = len(x) / SR
    if dur < 1.0:
        print("Too short — say a full command.")
        return "too_short", 0.0, None
    score = float(np.dot(_enroll, embed(x)))
    if not math.isfinite(score):
        log_meta({"created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                  "device": DEVICE, "source": source, "decision": "reject_nonfinite",
                  "audio_retained": False})
        print("REJECTED (non-finite score) — audio discarded, nothing queued.")
        return "reject", 0.0, None
    now = datetime.now().astimezone()
    base = {"created_at": now.isoformat(timespec="seconds"), "device": DEVICE,
            "speaker_score": round(score, 4), "source": source,
            "audio_seconds": round(dur, 2), "audio_retained": False}
    if score < STEP_UP:
        log_meta({**base, "decision": "reject"})
        print(f"REJECTED (score {score:.3f}) — not the enrolled speaker. Audio discarded, nothing queued.")
        return "reject", score, None
    if score < ACCEPT:
        log_meta({**base, "decision": "step_up"})
        print(f"UNCERTAIN (score {score:.3f}) — move closer and repeat. Nothing queued yet.")
        return "step_up", score, None
    t0 = time.perf_counter()
    text = transcribe(x)
    packet = {**base, "id": now.strftime("%Y%m%dT%H%M%S") + f"-{int(now.microsecond/1000):03d}-{uuid.uuid4().hex[:6]}",
              "speaker": SPEAKER, "decision": "accept", "route": parse_route(text),
              "transcript": text, "asr_model": "whisper base.en (sherpa-onnx)",
              "speaker_model": "nemo_en_titanet_small",
              "asr_seconds": round(time.perf_counter() - t0, 2)}
    inbox = ROOT / "queue" / "inbox"; inbox.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=inbox, prefix=packet["id"] + "-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(json.dumps(packet, indent=2))
        os.rename(tmp_name, inbox / (packet["id"] + ".json"))
    except BaseException:
        try: os.unlink(tmp_name)
        except OSError: pass
        raise
    log_meta({**base, "decision": "accept", "route": packet["route"], "id": packet["id"]})
    print(f"VERIFIED {SPEAKER} (score {score:.3f}) -> route={packet['route']}")
    print(f"  \"{text}\"")
    print(f"  queued {packet['id']}.json")
    return "accept", score, packet


def read_wav(path):
    sys.path.insert(0, str(Path(__file__).parent))
    from bench import read_wav as rw
    sr, x = rw(Path(path))
    assert sr == SR, f"expected 16kHz, got {sr}"
    return x


def push_to_talk():
    import sounddevice as sd
    print("VoiceGate ready. Verify first, transcribe second, route third.")
    print("Press Enter to start talking, Enter again to stop. q + Enter quits.")
    while True:
        cmd = input("\n[Enter] talk  ·  q quit > ").strip().lower()
        if cmd == "q":
            print("VoiceGate off. Mic released.")
            return
        chunks = []
        stream = sd.InputStream(samplerate=SR, channels=1, dtype="float32",
                                callback=lambda d, f, t, s: chunks.append(d[:, 0].copy()))
        try:
            stream.start()
            print(f"● Listening… speak, then press Enter (auto-stop at {MAX_SECONDS}s).")
            ready, _, _ = select.select([sys.stdin], [], [], MAX_SECONDS)
            if ready:
                sys.stdin.readline()
            else:
                print(f"Max {MAX_SECONDS}s reached — stopping.")
        finally:
            try: stream.stop()
            finally: stream.close()
        x = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
        process(x[: MAX_SECONDS * SR], source="mic")


def main():
    ap = argparse.ArgumentParser(description="VoiceGate push-to-talk voice-identity gate")
    ap.add_argument("--file", help="process one 16kHz wav through the gate")
    ap.add_argument("--speaker", default=os.environ.get("VOICEGATE_SPEAKER", "speaker"))
    ap.add_argument("--enrollment",
                    default=os.environ.get("VOICEGATE_ENROLLMENT",
                                           "enrollment/speaker-titanet.npy"))
    ap.add_argument("--accept", type=float,
                    default=float(os.environ.get("VOICEGATE_ACCEPT", "0.60")))
    ap.add_argument("--step-up", type=float,
                    default=float(os.environ.get("VOICEGATE_STEP_UP", "0.45")))
    ap.add_argument("--routes", default=os.environ.get("VOICEGATE_ROUTES", "gg:gg,note:note"),
                    help='"prefix:route,prefix:route" — first route is the default')
    ap.add_argument("--device", default=os.environ.get("VOICEGATE_DEVICE", "local"))
    ap.add_argument("--max-seconds", type=int,
                    default=int(os.environ.get("VOICEGATE_MAX_SECONDS", "30")))
    args = ap.parse_args()
    configure(args)
    if args.file:
        process(read_wav(args.file), source=f"file:{Path(args.file).name}")
    else:
        push_to_talk()


if __name__ == "__main__":
    main()
