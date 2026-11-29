"""Build plain-symbol shards from text files.

Usage:
  mkplain.py --out /data/ornith-byte/plain/train --cap 4000000 a.txt b.txt ...
  mkplain.py --out /data/ornith-byte/plain/train --limit-mb 1500 corpus/*.txt

Documents are separated by a line containing <|endoftext|> or <|doc|>; a file
without either is cut into 8 KiB pseudo-documents so that BOS/EOT markers keep
appearing. Nothing here touches the GPU.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from textshards import PlainWriter, iter_docs  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--cap", type=int, default=4_000_000,
                    help="positions per shard (9 bytes each on disk)")
    ap.add_argument("--limit-mb", type=float, default=0.0,
                    help="stop after this many MB of source text")
    ap.add_argument("--files", nargs="+", required=True)
    a = ap.parse_args()

    limit = a.limit_mb * 1e6
    w = PlainWriter(a.out, cap=a.cap)
    t0 = time.time()
    seen = 0.0
    for name in a.files:
        p = Path(name)
        if not p.is_file():
            print("skip missing", p, file=sys.stderr)
            continue
        if p.name.endswith(".part"):
            print("note: reading an in-progress download", p.name, file=sys.stderr)
        for doc in iter_docs(p):
            w.add_doc(doc)
            seen += len(doc)
            if limit and seen >= limit:
                break
        print("done %-40s total %.1f MB  %.0fs" % (p.name, seen / 1e6, time.time() - t0),
              flush=True)
        if limit and seen >= limit:
            break
    m = w.close()
    m["sources"] = [str(Path(x).name) for x in a.files]
    (Path(a.out) / "manifest.json").write_text(json.dumps(m, indent=2))
    print(json.dumps({k: v for k, v in m.items() if k != "shards"}, indent=2))


if __name__ == "__main__":
    main()
