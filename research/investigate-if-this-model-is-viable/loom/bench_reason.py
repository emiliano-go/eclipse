"""Retrieval inside the reasoning loop, with the retriever and the reader scored apart.

bench_qa asked questions whose tail *is* the cue the table indexes, so the index
did all the work and the model contributed nothing: 0/32 alone, 32/32 with the
table. That answers "is the bytes-to-bytes path exact" and not "can a question be
answered from a document". A real question is phrased differently from the
sentence that answers it, names the entity and not the bytes preceding the value,
and arrives in a window that holds the same kind of value for a different entity.

Four arms share one document, one question set and one scoring rule:

  model_alone    no retrieval. Candidates are the document's own codes and the
                 model scores each from the question alone. Floor.
  index_literal  the sixteen-byte table queried with the question's last sixteen
                 bytes. On a paraphrase that cue does not occur in the document,
                 so this arm is expected to miss every question: it measures the
                 cost of an exact key rather than attacking a strawman.
  retr_k1        exact substring retrieval by the question's content terms, top
                 sentence only, then the model scores the codes that sentence
                 holds. Retrieval and reading are separable here.
  retr_k2        top two sentences. Both codes are in the window, so a reader that
                 takes the number after the matched phrase instead of binding it
                 to the named entity picks the wrong one. The difference from k1
                 is the binding test.

The reader is likelihood scoring, not generation: the base checkpoint is a
language model, and teacher-forcing each candidate code measures whether the
window makes the right code more probable without needing an instruction-tuned
model to phrase an answer.

Scored separately, because a right answer with wrong retrieval is not evidence
that retrieval worked:

  retrieval_hit    any retrieved window contains the true code
  top1_hit         the highest-ranked sentence is the one holding the true code
  answer_exact     the model's argmax candidate is the true code
  exact_given_top1 answer_exact restricted to questions where top1_hit
  chance           1 / candidates, the floor for that arm

Retrieval latency and reading latency are reported separately.
"""
from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom")
from loomloop_fast import load_model  # noqa: E402
from bench_needle import Table16  # noqa: E402

dev = "cuda"
WIKI = "/data/ornith-byte/text/simplewiki_20231101.txt"
NAMES = [b"Henderson", b"Quillon", b"Marchetti", b"Oyelaran", b"Halvorsen",
         b"Zephyr", b"Vasquez", b"Okonkwo", b"Lindqvist", b"Ferreira",
         b"Novak", b"Nakamura", b"Avellaneda", b"Trollmann", b"Petrossian",
         b"Kowalczyk", b"Baptiste", b"Sandoval", b"Vukovic", b"Hargreave",
         b"Delacroix", b"Anand", b"Ishiguro", b"Ostrowski", b"Rasmussen",
         b"Colquhoun", b"Fontaine", b"Bertolucci", b"Yildirim", b"Thackeray",
         b"Mbeki", b"Solberg"]
# Terms that carry no discriminating power between the fact sentence and a
# neighbouring sentence of the same shape.
STOP = {"what", "this", "that", "with", "from", "when", "which", "does", "did",
        "were", "have", "your", "they", "there", "then", "than", "into", "over"}


def corpus(total: int) -> bytes:
    with open(WIKI, "rb") as f:
        f.seek(200 * 2**20)
        buf = f.read(total + 4096)
    if len(buf) < total:
        raise SystemExit("corpus short")
    return buf[:total]


def build(total: int, facts: int, digits: int = 6) -> tuple:
    """Prose with a fact sentence and a same-entity decoy every total//facts bytes.

    The decoy carries a different number under the same phrase shape, so a
    retriever that keys on the entity alone, or a reader that takes the number
    after the matched phrase, is punished by construction. Their order alternates
    so a positional heuristic cannot score by construction either.
    """
    body = corpus(total)
    step = total // max(1, facts)
    out = [body[:2048]]
    pos = 2048
    planted = []
    used = set()
    for i in range(facts):
        end = min(pos + step - 700, len(body))
        out.append(body[pos:end])
        pos = end
        ent = NAMES[i % len(NAMES)]
        cd = (917_311 + i * 76_003) % 10**digits
        dc = (483_907 + i * 51_217) % 10**digits
        while cd in used or cd == dc:
            cd = (cd + 1) % 10**digits
        used.add(cd)
        code = b"%0*d" % (digits, cd)
        decoy = b"%0*d" % (digits, dc)
        fact_s = (b"The station at %s logged calibration token %s when the "
                  b"survey closed.\n" % (ent, code))
        dec_s = (b"The station at %s filed claim %s when the survey closed.\n"
                 % (ent, decoy))
        base = sum(len(x) for x in out)
        block = fact_s + dec_s if i % 2 == 0 else dec_s + fact_s
        planted.append({"name": ent, "code": code, "decoy": decoy,
                        "at": base + block.index(code),
                        "q": b"What calibration token did the station at %s log?"
                             % ent})
        out.append(block)
    out.append(body[pos:])
    return b"".join(out), planted


def sentences(doc: bytes) -> list:
    """(start, end) spans ending at a period or newline. One pass, no regex."""
    spans, start, n, i = [], 0, len(doc), 0
    while i < n:
        c = doc[i]
        if c == 46 and i + 1 < n and doc[i + 1] in (32, 10):
            spans.append((start, i + 1))
            start = i + 1
            i += 1
        elif c == 10:
            spans.append((start, i + 1))
            start = i + 1
        i += 1
    if start < n:
        spans.append((start, n))
    return spans


def terms(question: bytes) -> list:
    words, cur = [], []
    for ch in question.lower():
        if 97 <= ch <= 122:
            cur.append(chr(ch))
        else:
            if len(cur) >= 4:
                words.append("".join(cur))
            cur = []
    if len(cur) >= 4:
        words.append("".join(cur))
    return [w for w in words if w not in STOP]


def rank(lows: list, spans: list, ts: list, k: int) -> list:
    """Exact term overlap, highest first. No embeddings, no learned index."""
    scored = []
    for i, low in enumerate(lows):
        s = sum(low.count(t.encode()) for t in ts)
        if s:
            scored.append((s, i))
    scored.sort(key=lambda x: (-x[0], x[1]))
    return scored[:k]


def digits_in(text: bytes, n: int) -> list:
    got, cur = [], b""
    for ch in text + b" ":
        if 48 <= ch <= 57:
            cur += bytes([ch])
        else:
            if len(cur) == n and cur not in got:
                got.append(cur)
            cur = b""
    return got


def cue_of(b: bytes) -> tuple:
    return (int.from_bytes(b[:8], "big"), int.from_bytes(b[8:16], "big"))


def score_candidates(model, window: bytes, question: bytes, cands: list,
                     nbytes: int = 6) -> np.ndarray:
    """Teacher-forced log probability of each candidate in the window's context.

    Rows are left-padded with spaces to a common length so the candidate always
    occupies the last nbytes positions and one forward scores the whole batch.
    """
    rows = [window + b" " + question + b" " + c for c in cands]
    L = max(len(r) for r in rows)
    buf = np.full((len(rows), L), 32, dtype=np.uint8)
    for i, r in enumerate(rows):
        buf[i, L - len(r):] = np.frombuffer(r, dtype=np.uint8)
    ids = torch.as_tensor(buf.astype(np.int64)).to(dev)
    with torch.no_grad():
        out = model(ids, ids_cpu=ids.cpu(), persistent_index=None)
    lg = out[0] if isinstance(out, tuple) else out
    lp = torch.log_softmax(lg[:, -1 - nbytes:-1, :].float(), -1)
    pick = torch.as_tensor(np.array([[b for b in c] for c in cands])).to(lp.device)
    rows_i = torch.arange(len(cands), device=lp.device)
    tot = torch.zeros(len(cands), device=lp.device)
    for j in range(nbytes):
        tot += lp[rows_i, j, pick[:, j]]
    return tot.cpu().numpy()


def window_for(it: dict, spans: list, doc: bytes, k: int, nbytes: int,
               all_codes: list) -> tuple:
    """The window a retriever hands the reader, its candidate set, and the flags.

    One out-of-window distractor is always added to the candidates. Without it a
    k=1 window holds a single number and the argmax cannot fail, so the arm would
    report 1.000 by construction and measure nothing about the reader.
    """
    p = it["p"]
    sel = it["ranked"][:k]
    win = b" ".join(doc[spans[i][0]:spans[i][1]].strip() for _, i in sel)
    top_txt = doc[spans[sel[0][1]][0]:spans[sel[0][1]][1]] if sel else b""
    in_win = digits_in(win, nbytes)
    hit_win = p["code"] in in_win
    hit_top1 = p["code"] in digits_in(top_txt, nbytes)
    decoy_in = p["decoy"] in in_win
    cands = list(in_win)
    if not hit_win:
        cands.append(p["code"])  # retrieval miss: keep the truth scoreable
    for off in range(1, len(all_codes) + 1):
        d = all_codes[(it["i"] + off) % len(all_codes)]
        if d not in cands:
            cands.append(d)
            break
    return win, cands, hit_win, hit_top1, decoy_in


def load_any(path: str):
    """Load either checkpoint format.

    runwide checkpoints carry their own shape (d, layers, heads, tile, arm
    overrides), so say.build rebuilds the exact model. loomloop_fast.load_model
    only knows the older fixed d=128 Loom7 arm. Which one is loaded matters: the
    older checkpoint scores 5.0 nats per byte on wiki against 5.56 for a uniform
    distribution, so it is not a trained reader on this domain and any arm that
    asks it to read measures nothing.
    """
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if "d" in ck:
        from say import build as build_ckpt
        return build_ckpt(ck, dev)
    from loomloop_fast import load_model
    return load_model(path)


def cell(rows: list) -> dict:
    """Aggregate one arm. Retrieval and answer accuracy stay separate fields."""
    n = len(rows)
    hit = [r["retrieval_hit"] for r in rows]
    top1 = [r["top1_hit"] for r in rows]
    ans = [r["answer_exact"] for r in rows]
    both = [a for a, t in zip(ans, top1) if t]
    return {"n": n,
            "retrieval_hit": round(sum(hit) / n, 4),
            "top1_hit": round(sum(top1) / n, 4),
            "answer_exact": round(sum(ans) / n, 4),
            "exact_given_top1": round(sum(both) / len(both), 4) if both else None,
            "chance": round(sum(r["chance"] for r in rows) / n, 4),
            "mean_candidates": round(sum(r["ncand"] for r in rows) / n, 2)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--total", type=int, default=1024 * 1024)
    ap.add_argument("--facts", type=int, default=32)
    ap.add_argument("--digits", type=int, default=6)
    ap.add_argument("--topk", default="1,2")
    ap.add_argument("--dry_run", action="store_true",
                    help="construction and retrieval only, no model load")
    ap.add_argument("--ckpt", default="/data/ornith-byte/runs/final_ts.pt")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    t0 = time.perf_counter()
    doc, planted = build(a.total, a.facts, a.digits)
    build_s = time.perf_counter() - t0
    spans = sentences(doc)
    lows = [doc[s:e].lower() for s, e in spans]
    print(json.dumps({"stage": "doc", "bytes": len(doc), "facts": len(planted),
                      "sentences": len(spans), "build_s": round(build_s, 2),
                      "sample_q": planted[0]["q"].decode(),
                      "sample_fact": doc[max(0, planted[0]["at"] - 70):
                                         planted[0]["at"] + 10].decode("latin-1")}),
          flush=True)

    # Retrieval pass: one ranking per question, shared by every arm that reads.
    t0 = time.perf_counter()
    plan = []
    for i, p in enumerate(planted):
        ts = terms(p["q"])
        ranked = rank(lows, spans, ts, max(int(x) for x in a.topk.split(",")))
        plan.append({"i": i, "p": p, "terms": ts, "ranked": ranked})
    retr_s = time.perf_counter() - t0
    print(json.dumps({"stage": "retrieval", "s": round(retr_s, 3),
                      "ms_per_question": round(retr_s * 1000 / len(plan), 2)}),
          flush=True)

    # What a literal cue lookup does on a paraphrase: the question's last
    # sixteen bytes against the document's own table.
    tbl = Table16(np.frombuffer(doc, dtype=np.uint8))
    tbl_mb = round(tbl.n * tbl.bytes_per_entry / 2**20, 1)
    lit = []
    for p in planted:
        got, src = tbl.thread(cue_of(p["q"][-16:]), a.digits)
        lit.append({"retrieval_hit": got[:a.digits] == p["code"],
                    "top1_hit": got[:a.digits] == p["code"],
                    "answer_exact": got[:a.digits] == p["code"],
                    "chance": 1.0 / tbl.n, "ncand": tbl.n})
    print(json.dumps({"stage": "arm", "arm": "index_literal", **cell(lit),
                      "table_mb": tbl_mb, "build_included": True}), flush=True)

    all_codes = [p["code"] for p in planted]

    if a.dry_run:
        for k in [int(x) for x in a.topk.split(",")]:
            rows, decoy = [], 0
            for it in plan:
                _, cands, hit_win, hit_top1, decoy_in = window_for(
                    it, spans, doc, k, a.digits, all_codes)
                decoy += int(decoy_in)
                rows.append({"retrieval_hit": hit_win, "top1_hit": hit_top1,
                             "answer_exact": False,
                             "chance": 1.0 / len(cands), "ncand": len(cands)})
            r = cell(rows)
            r.pop("answer_exact")
            r.pop("exact_given_top1")
            print(json.dumps({"stage": "arm", "arm": f"retr_k{k}_retrieval_only",
                              "decoy_in_window_frac": round(decoy / len(rows), 4),
                              **r}), flush=True)
        return

    model = load_any(a.ckpt)

    # Floor: no retrieval, candidates are every code in the document.
    rows, t0 = [], time.perf_counter()
    for p in planted:
        sc = score_candidates(model, b"", p["q"], all_codes, a.digits)
        rows.append({"retrieval_hit": False, "top1_hit": False,
                     "answer_exact": all_codes[int(np.argmax(sc))] == p["code"],
                     "chance": 1.0 / len(all_codes), "ncand": len(all_codes)})
    read_s = time.perf_counter() - t0
    print(json.dumps({"stage": "arm", "arm": "model_alone", **cell(rows),
                      "ms_per_question": round(read_s * 1000 / len(rows), 1)}),
          flush=True)

    for k in [int(x) for x in a.topk.split(",")]:
        rows, t0 = [], time.perf_counter()
        for it in plan:
            p = it["p"]
            win, cands, hit_win, hit_top1, _ = window_for(
                it, spans, doc, k, a.digits, all_codes)
            sc = score_candidates(model, win, p["q"], cands, a.digits)
            rows.append({"retrieval_hit": hit_win, "top1_hit": hit_top1,
                         "answer_exact": cands[int(np.argmax(sc))] == p["code"],
                         "chance": 1.0 / len(cands), "ncand": len(cands)})
        read_s = time.perf_counter() - t0
        print(json.dumps({"stage": "arm", "arm": f"retr_k{k}", **cell(rows),
                          "ms_per_question": round(read_s * 1000 / len(rows), 1)}),
              flush=True)

    summary = {"stage": "reason", "doc_bytes": len(doc), "facts": len(planted),
               "sentences": len(spans), "table_mb": tbl_mb,
               "retrieval_ms_per_question": round(retr_s * 1000 / len(plan), 2)}
    print(json.dumps(summary), flush=True)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
