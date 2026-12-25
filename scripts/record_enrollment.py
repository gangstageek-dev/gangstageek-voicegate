#!/usr/bin/env python3
"""Record enrollment/test clips for VoiceGate. Run in a terminal so your OS
can grant microphone permission.

Usage:
  record_enrollment.py enroll            # 8 clips -> clips/enroll/
  record_enrollment.py test              # 6 clips -> clips/test/
  record_enrollment.py enroll --speaker alex   # clips named alex-enroll-01.wav ...

Your clips and enrollment embedding are biometric data. They stay on your
machine: clips/, enrollment/, queue/, and logs/ are gitignored. Never commit
or share them.
"""
import argparse, os, wave
from pathlib import Path

import numpy as np
import sounddevice as sd

PROMPTS = [
    "Assistant, check the status and report what needs my decision.",
    "Note, remember this for the team meeting tomorrow morning.",
    "Show the presentation on the big display, please.",
    "Verify first, transcribe second, route third.",
    "This is my voice, and only my voice should open the gate.",
    "Nothing sends or posts without my exact approval.",
    "The crowded room is loud, but the gate knows who is speaking.",
    "Assistant, what is open today and what comes first?",
]
SR = 16000
SECONDS = 6


def record(path: Path, prompt: str):
    input(f"\nPress Enter, then say:\n  \"{prompt}\"\n")
    print(f"Recording {SECONDS}s... speak now.")
    audio = sd.rec(int(SECONDS * SR), samplerate=SR, channels=1, dtype="float32")
    sd.wait()
    x = np.clip(audio[:, 0], -1, 1)
    peak = float(np.max(np.abs(x))) if len(x) else 0.0
    print(f"Done. Peak level {peak:.2f}" + ("  (very quiet - move closer)" if peak < 0.05 else ""))
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((x * 32767).astype(np.int16).tobytes())
    print(f"Saved {path}")


def main():
    ap = argparse.ArgumentParser(description="Record VoiceGate enrollment/test clips")
    ap.add_argument("mode", choices=["enroll", "test"], nargs="?", default="enroll")
    ap.add_argument("--speaker", default=os.environ.get("VOICEGATE_SPEAKER", "speaker"),
                    help="clip filename prefix (default: speaker)")
    args = ap.parse_args()
    root = Path(__file__).resolve().parent.parent
    if args.mode == "enroll":
        folder, prompts = root / "clips" / "enroll", PROMPTS
    else:
        folder, prompts = root / "clips" / "test", PROMPTS[:6]
    print(f"Recording {len(prompts)} clips into {folder}")
    for i, prompt in enumerate(prompts, 1):
        record(folder / f"{args.speaker}-{args.mode}-{i:02d}.wav", prompt)
    print("\nAll clips recorded. Next: create the enrollment embedding with")
    print("scripts/bench.py --save-enrollment enrollment/speaker-titanet.npy (see README).")


if __name__ == "__main__":
    main()
