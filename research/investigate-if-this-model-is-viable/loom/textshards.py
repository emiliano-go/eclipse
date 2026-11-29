"""Plain-text shards for byte-level training without teacher targets.

TargetDataset stores a 260-way distribution for every position, 520 bytes of
disk per byte of text, because the Ornith teacher priced every continuation.
Real prose arrives without those labels, and copying the format would cost
600 GB for 1.2 GB of text. Hard-target training only needs the next symbol,
which is 9 bytes per position: symbols.u16, kinds.u8, doc_ids.i32 and
next_symbols.u16 for a little over 4 bytes.

Documents are separated in the source files by a line holding
``<|endoftext|>`` or ``<|doc|>``. A file with neither is cut into
PSEUDO_DOC-byte pieces so that boundaries still appear at a steady rate and
doc_ids stay meaningful.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

VOCAB = 260
EOT = 256
BOS = 257
PSEUDO_DOC = 8192
SEPARATORS = ("<|endoftext|>", "<|doc|>")


def iter_docs(path: Path):
    """Yield document byte strings from one text file."""
    raw = path.read_bytes()
    # Split on separator lines without decoding: the corpus may contain any
    # byte sequence, and the model reads bytes, not text.
    pieces = [raw]
    for sep in SEPARATORS:
        needle = sep.encode()
        nxt = []
        for p in pieces:
            nxt.extend(p.split(needle))
        pieces = nxt
    if len(pieces) == 1:
        for i in range(0, len(raw), PSEUDO_DOC):
            yield raw[i : i + PSEUDO_DOC]
        return
    for p in pieces:
        p = p.strip()
        if len(p) >= 256:
            yield p


class PlainWriter:
    """Write symbols/kinds/doc_ids/next_symbols shards, no targets."""

    def __init__(self, root: str | Path, cap: int = 4_000_000) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.cap = cap
        self.sym = np.empty(cap, dtype=np.uint16)
        self.kind = np.empty(cap, dtype=np.uint8)
        self.doc = np.empty(cap, dtype=np.int32)
        self.i = 0
        self.shard_index = 0
        self.shards: list[str] = []
        self.total = 0
        self.doc_id = 0
        self.counts = {"byte": 0, "eot": 0, "bos": 0}

    def _put(self, values: np.ndarray, kinds: int, doc_id: int) -> None:
        n = len(values)
        self.sym[self.i : self.i + n] = values
        self.kind[self.i : self.i + n] = kinds
        self.doc[self.i : self.i + n] = doc_id
        self.i += n
        if kinds == 0:
            self.counts["byte"] += n
        elif kinds == 1:
            self.counts["eot"] += n
        else:
            self.counts["bos"] += n

    def add_doc(self, payload: bytes) -> None:
        if not payload:
            return
        need = len(payload) + 2
        if need > self.cap:
            return
        # Flush only between documents: a shard boundary inside a document
        # would drop its BOS and leave a window that starts mid-sentence.
        if self.i + need > self.cap:
            self.flush()
        self._put(np.array([BOS], dtype=np.uint16), 2, self.doc_id)
        body = np.frombuffer(payload, dtype=np.uint8).astype(np.uint16)
        self._put(body, 0, self.doc_id)
        self._put(np.array([EOT], dtype=np.uint16), 1, self.doc_id)
        self.doc_id += 1

    def flush(self) -> None:
        n = self.i
        if n == 0:
            return
        d = self.root / f"shard-{self.shard_index:05d}"
        d.mkdir(parents=True, exist_ok=True)
        sym = self.sym[:n]
        sym.tofile(d / "symbols.u16")
        self.kind[:n].tofile(d / "kinds.u8")
        self.doc[:n].tofile(d / "doc_ids.i32")
        nxt = np.empty(n, dtype=np.uint16)
        nxt[:-1] = sym[1:]
        nxt[-1] = EOT
        nxt.tofile(d / "next_symbols.u16")
        kinds = self.kind[:n]
        (d / "manifest.json").write_text(json.dumps({
            "shard": d.name,
            "n_positions": int(n),
            "vocab": VOCAB,
            "counts": {
                "byte": int((kinds == 0).sum()),
                "eot": int((kinds == 1).sum()),
                "bos": int((kinds == 2).sum()),
                "next_byte": int((nxt < 256).sum()),
                "next_eot": int((nxt == EOT).sum()),
            },
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }, indent=2))
        self.shards.append(d.name)
        self.total += int(n)
        self.shard_index += 1
        self.i = 0

    def close(self) -> dict:
        self.flush()
        manifest = {
            "n_positions": self.total,
            "n_shards": len(self.shards),
            "cap": self.cap,
            "vocab": VOCAB,
            "format": "plain-symbols-v1",
            "shards": self.shards,
            "counts": self.counts,
            "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        (self.root / "manifest.json").write_text(json.dumps(manifest, indent=2))
        return manifest


class PlainDataset:
    """Fixed-length windows over plain shards; same interface as TargetDataset.

    Item 1 of the tuple is None: there are no teacher distributions, so the
    trainer must not ask for them.
    """

    def __init__(self, root: str | Path, seq_len: int = 1024) -> None:
        self.root = Path(root)
        root_manifest = json.loads((self.root / "manifest.json").read_text())
        self.seq_len = seq_len
        self.shards: list[dict] = []
        for name in root_manifest["shards"]:
            d = self.root / name
            m = json.loads((d / "manifest.json").read_text())
            m["path"] = d
            m["n"] = m["n_positions"]
            self.shards.append(m)
        self.windows: list[tuple[int, int]] = []
        for si, m in enumerate(self.shards):
            for start in range(0, m["n"] - seq_len + 1, seq_len):
                self.windows.append((si, start))
        self.n_positions = sum(m["n"] for m in self.shards)
        self._mm: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    def _maps(self, si: int):
        if si not in self._mm:
            m = self.shards[si]
            d = m["path"]
            symbols = np.memmap(d / "symbols.u16", dtype=np.uint16, mode="r", shape=(m["n"],))
            nexts = np.memmap(d / "next_symbols.u16", dtype=np.uint16, mode="r", shape=(m["n"],))
            docs = np.memmap(d / "doc_ids.i32", dtype=np.int32, mode="r", shape=(m["n"],))
            self._mm[si] = (symbols, nexts, docs)
        return self._mm[si]

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx: int):
        si, start = self.windows[idx]
        symbols, nexts, docs = self._maps(si)
        return (
            np.asarray(symbols[start : start + self.seq_len], dtype=np.int64),
            None,
            np.asarray(nexts[start : start + self.seq_len], dtype=np.int64),
            np.asarray(docs[start : start + self.seq_len], dtype=np.int64),
        )
