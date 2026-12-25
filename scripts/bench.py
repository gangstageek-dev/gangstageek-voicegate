#!/usr/bin/env python3
"""VoiceGate bench: enroll from wav clips, score test/impostor clips.

Usage:
  bench.py --model models/nemo_en_titanet_small.onnx \
           --enroll clips/enroll --test clips/test --impostor clips/impostor \
           --out results/bench.json \
           --save-enrollment enrollment/speaker-titanet.npy
All clips: 16 kHz mono WAV (PCM16 or float32).
"""
import argparse, json, time, wave
from pathlib import Path

import numpy as np
import sherpa_onnx


def read_wav(path: Path):
    with wave.open(str(path), "rb") as w:
        sr, ch, sw, n = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
        raw = w.readframes(n)
    if sw == 2:
        x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 4:
        x = np.frombuffer(raw, dtype=np.float32).copy()
    else:
        raise ValueError(f"{path}: unsupported sample width {sw}")
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    return sr, np.ascontiguousarray(x, dtype=np.float32)


def embed(extractor, path: Path):
    sr, x = read_wav(path)
    t0 = time.perf_counter()
    stream = extractor.create_stream()
    stream.accept_waveform(sample_rate=sr, waveform=x)
    stream.input_finished()
    v = np.array(extractor.compute(stream), dtype=np.float32)
    dt = time.perf_counter() - t0
    v = v / (np.linalg.norm(v) + 1e-9)
    return v, dt, len(x) / sr


def score_dir(extractor, enroll_vec, folder: Path):
    rows = []
    for p in sorted(folder.glob("*.wav")):
        v, dt, dur = embed(extractor, p)
        rows.append({
            "file": p.name,
            "score": round(float(np.dot(enroll_vec, v)), 4),
            "embed_seconds": round(dt, 3),
            "clip_seconds": round(dur, 2),
        })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--enroll", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--impostor", help="folder of non-speaker clips (optional)")
    ap.add_argument("--out", help="write bench JSON here (optional)")
    ap.add_argument("--save-enrollment",
                    help="save the mean enrollment embedding (.npy) here")
    args = ap.parse_args()

    config = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
        model=args.model, num_threads=2, provider="cpu")
    extractor = sherpa_onnx.SpeakerEmbeddingExtractor(config)

    enroll_files = sorted(Path(args.enroll).glob("*.wav"))
    if not enroll_files:
        raise SystemExit(f"no enrollment wavs in {args.enroll}")
    vecs, enroll_rows = [], []
    for p in enroll_files:
        v, dt, dur = embed(extractor, p)
        vecs.append(v)
        enroll_rows.append({"file": p.name, "embed_seconds": round(dt, 3),
                            "clip_seconds": round(dur, 2)})
    enroll_vec = np.mean(vecs, axis=0)
    enroll_vec = enroll_vec / (np.linalg.norm(enroll_vec) + 1e-9)
    # leave-one-out style sanity: each enroll clip vs the mean
    for row, v in zip(enroll_rows, vecs):
        row["score_vs_mean"] = round(float(np.dot(enroll_vec, v)), 4)

    if args.save_enrollment:
        out = Path(args.save_enrollment)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.save(out, enroll_vec)
        print(f"Saved enrollment embedding -> {out}")
    test = score_dir(extractor, enroll_vec, Path(args.test))
    impostor = score_dir(extractor, enroll_vec, Path(args.impostor)) if args.impostor else []

    def stats(rows):
        s = [r["score"] for r in rows]
        return {"n": len(s), "min": min(s) if s else None,
                "max": max(s) if s else None,
                "mean": round(float(np.mean(s)), 4) if s else None}

    result = {
        "model": args.model,
        "embedding_dim": extractor.dim,
        "enroll": enroll_rows,
        "test": test,
        "impostor": impostor,
        "test_stats": stats(test),
        "impostor_stats": stats(impostor),
        "separation_gap": (round(min(r["score"] for r in test) -
                                 max(r["score"] for r in impostor), 4)
                           if test and impostor else None),
    }
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result, indent=2))
    print(json.dumps({k: result[k] for k in
                      ("model", "embedding_dim", "test_stats",
                       "impostor_stats", "separation_gap")}, indent=2))
    print("TEST", [(r["file"], r["score"]) for r in test])
    print("IMPOSTOR", [(r["file"], r["score"]) for r in impostor])


if __name__ == "__main__":
    main()
