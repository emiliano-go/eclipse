"""Interleave a small fraction of earlier prose into an instruction corpus.

A short stage on a narrow distribution erases some of what the previous stage
learned; replaying a few percent of the earlier bytes is the cheapest measured
protection against that (2403.08763: 5% of compute-equivalent replay restored
loss parity at 405M parameters). The mix is by document, so the two streams
keep their own separators and the ratio holds in bytes as well as documents.
"""
from __future__ import annotations

import argparse
from pathlib import Path

SEP = b"\n<|endoftext|>\n"


def docs(path: Path) -> list[bytes]:
    out = []
    for piece in path.read_bytes().split(b"<|endoftext|>"):
        piece = piece.strip(b"\n")
        if len(piece) >= 256:
            out.append(piece)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prose", required=True)
    ap.add_argument("--instruct", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--replay-frac", type=float, default=0.05)
    a = ap.parse_args()

    inst = docs(Path(a.instruct))
    prose = docs(Path(a.prose))
    mean_inst = sum(len(d) for d in inst) / max(1, len(inst))
    mean_prose = sum(len(d) for d in prose) / max(1, len(prose))
    # One prose document per every k instruct documents. f = p / (p + k*i),
    # so k = ((1-f)/f) * (p/i) with p and i the mean document sizes.
    k = max(1, round((1.0 - a.replay_frac) / a.replay_frac * (mean_prose / mean_inst)))
    need = len(inst) // k + 1
    if need > len(prose):
        raise SystemExit("not enough prose documents for that fraction")

    chunks, pi = [], 0
    for i, d in enumerate(inst):
        chunks.append(d)
        if (i + 1) % k == 0 and pi < len(prose):
            chunks.append(prose[pi])
            pi += 1
    blob = SEP.join(chunks)
    Path(a.out).write_bytes(blob)
    n_prose_bytes = sum(len(d) for d in prose[:pi])
    print("wrote %s  docs %d instruct + %d prose  bytes %.1f MB  replay %.2f%% by bytes"
          % (a.out, len(inst), pi, len(blob) / 1e6, 100.0 * n_prose_bytes / len(blob)))


if __name__ == "__main__":
    main()
