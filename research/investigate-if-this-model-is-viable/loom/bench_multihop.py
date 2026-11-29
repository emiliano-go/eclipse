"""Two passages, two queries: does rewriting the query between hops work?

Every recall number so far, and bench_reason's single-hop arms, retrieve with the
question's own words. That never tests the loop the design needs: a question whose
answer is not in any passage the question itself matches, so the first hop can
only yield a *pointer*, and the second hop must be issued against the pointer
rather than against the question.

The document holds two sentences per fact, far apart:

  The station at Okonkwo passes its traffic through relay R-0703.
  Relay R-0703 carries calibration token 448819 on the northern route.

and the question names only the station:

  What calibration token does the relay of the station at Okonkwo carry?

Neither sentence contains the answer in a window the question can rank first, so
one query cannot do it. Hop one ranks the document with the question's terms,
expects the station sentence, and extracts the relay identifier from it. Hop two
ranks the document with that identifier alone and reads the token.

Arms:

  given_relay   the relay identifier is handed to the retriever, so hop one is
                removed. Isolates whether hop two works at all.
  two_hop       the relay identifier comes from hop one's own extracted text.
                The difference from given_relay is the cost of the rewrite, not
                of the reader.

The rewrite here is deterministic extraction, not a learned query. The base
checkpoint cannot be asked to phrase a query, so a scripted extraction is what
makes the second hop measurable at all; the arm is named for what it does.

Scored separately: hop1_hit (the relay found equals the true relay), hop2_hit (the
sentence holding the token is ranked first), answer_exact, exact_given_hop2.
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
from bench_reason import corpus, NAMES, STOP, sentences, terms, rank, digits_in  # noqa: E402
from bench_reason import score_candidates, cell, load_any  # noqa: E402

dev = "cuda"


def relay_id(i: int) -> bytes:
    return b"R-%04d" % (700 + i)


def build2(total: int, facts: int, digits: int = 6) -> tuple:
    """Two sentences per fact, half a stride apart, so one query cannot see both."""
    body = corpus(total)
    step = total // max(1, facts)
    out = [body[:2048]]
    pos = 2048
    planted = []
    for i in range(facts):
        # first sentence at the stride start
        end = min(pos + step // 2 - 200, len(body))
        out.append(body[pos:end])
        pos = end
        ent, rid = NAMES[i % len(NAMES)], relay_id(i)
        s1 = (b"The station at %s passes its traffic through relay %s.\n"
              % (ent, rid))
        out.append(s1)
        # second sentence half a stride later, so it shares no neighbourhood
        end = min(pos + step // 2 - 200, len(body))
        out.append(body[pos:end])
        pos = end
        code = b"%06d" % ((448_819 + i * 37_013) % 10**digits)
        s2 = (b"Relay %s carries calibration token %s on the northern route.\n"
              % (rid, code))
        out.append(s2)
        planted.append({"name": ent, "relay": rid, "code": code,
                        "q": b"What calibration token does the relay of the "
                             b"station at %s carry?" % ent,
                        "q2": b"What calibration token does relay %s carry?" % rid,
                        "gap": step // 2})
    out.append(body[pos:])
    return b"".join(out), planted


def rank_anchored(lows: list, ts: list, k: int, anchor_df: int = 2,
                  need_digits: int = 0, anchor_terms=None) -> list:
    """Rank sentences so rare query terms decide and common ones break ties.

    Plain term counting ties here: the station sentence matches station, relay and
    the name, and every token sentence matches calibration, token and relay, so the
    count cannot separate them and document order decides, which sends every
    question to the first token sentence in the file. Terms that occur in at most
    anchor_df sentences are the ones that identify the passage, so they filter
    first and the count only orders what survives.

    need_digits keeps only sentences holding a run of that many digits. The second
    hop asks for a token, so the passage it wants must contain a number; without
    that filter the pointer matches both the sentence that names the relay and the
    sentence that says what the relay carries, and the naming sentence wins on
    shared wording while holding no answer.
    """
    df = {t: 0 for t in ts}
    for t in ts:
        b = t.encode()
        df[t] = sum(1 for low in lows if b in low)
    # The second hop anchors on the pointer alone: the station name occurs in the
    # naming sentence and nowhere else, so requiring it would filter out the
    # sentence that carries the token before ranking ever sees it.
    anchors = (anchor_terms if anchor_terms is not None
               else [t for t in ts if 0 < df[t] <= anchor_df])
    ranked = []
    for i, low in enumerate(lows):
        if anchors and not all(a.encode() in low for a in anchors):
            continue
        if need_digits and not digits_in(low, need_digits):
            continue
        s = sum(1 for t in ts if t.encode() in low)
        if s:
            ranked.append((s, i))
    if not ranked:
        return rank(lows, list(range(len(lows))), ts, k)
    ranked.sort(key=lambda x: (-x[0], x[1]))
    return ranked[:k]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--total", type=int, default=1024 * 1024)
    ap.add_argument("--facts", type=int, default=24)
    ap.add_argument("--digits", type=int, default=6)
    ap.add_argument("--ckpt", default="/data/ornith-byte/runs/final_ts.pt")
    ap.add_argument("--dry_run", action="store_true",
                    help="retrieval only, no model load")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    doc, planted = build2(a.total, a.facts, a.digits)
    spans = sentences(doc)
    lows = [doc[s:e].lower() for s, e in spans]
    print(json.dumps({"stage": "doc", "bytes": len(doc), "facts": len(planted),
                      "sentences": len(spans),
                      "gap_bytes": planted[0]["gap"],
                      "sample_q": planted[0]["q"].decode(),
                      "sample_relay": planted[0]["relay"].decode()}), flush=True)

    all_codes = [p["code"] for p in planted]

    if a.dry_run:
        # Retrieval only. Which span answers, and whether that span holds exactly
        # one candidate number, is a property of the loop and not of the model.
        ok1 = ok2 = single = 0
        t0 = time.perf_counter()
        for i, p in enumerate(planted):
            rd = rank_anchored(lows, terms(p["q"]), 1)
            top = doc[spans[rd[0][1]][0]:spans[rd[0][1]][1]] if rd else b""
            got = b""
            for j in range(len(top) - 5):
                c = top[j:j + 6]
                if c[:2] == b"R-" and c[2:].isdigit():
                    got = c
                    break
            ok1 += got == p["relay"]
            # The identifier is a literal, not a word: terms() keeps only
            # alphabetic runs and would reduce R-0700 to an empty query.
            h2 = (rank_anchored(lows, terms(p["q"]) + [got.decode().lower()], 1,
                                need_digits=a.digits,
                                anchor_terms=[got.decode().lower()])
                  if got else [])
            win = b" ".join(doc[spans[k][0]:spans[k][1]].strip() for _, k in h2)
            cands = digits_in(win, a.digits)
            ok2 += p["code"] in cands
            single += cands == [p["code"]]
        el = time.perf_counter() - t0
        print(json.dumps({"stage": "retrieval_only", "n": len(planted),
                          "hop1_frac": round(ok1 / len(planted), 4),
                          "hop2_frac": round(ok2 / len(planted), 4),
                          "single_candidate_frac": round(single / len(planted), 4),
                          "ms_per_question": round(el * 1000 / len(planted), 2)}),
              flush=True)
        return

    model = load_any(a.ckpt)

    rows = {"given_relay": [], "two_hop": []}
    t0 = time.perf_counter()
    for i, p in enumerate(planted):
        # hop one: the question's own terms, then the pointer read out of the
        # highest-ranked sentence by pattern, not by model.
        ranked = rank_anchored(lows, terms(p["q"]), 1)
        top = doc[spans[ranked[0][1]][0]:spans[ranked[0][1]][1]] if ranked else b""
        got_relay = b""
        for j in range(len(top) - 5):
            cand = top[j:j + 6]
            if cand[:2] == b"R-" and cand[2:].isdigit():
                got_relay = cand
                break
        hop1_hit = got_relay == p["relay"]

        for arm, q, query in (("given_relay", p["q2"], p["relay"]),
                              ("two_hop", p["q"], got_relay)):
            cells = [doc[spans[k][0]:spans[k][1]].strip()
                     for _, k in rank_anchored(lows, terms(q) + [query.decode().lower()], 1,
                                       need_digits=a.digits,
                                       anchor_terms=[query.decode().lower()])] if query else []
            win = b" ".join(cells)
            cands = digits_in(win, a.digits)
            hop2_hit = p["code"] in cands
            if not hop2_hit:
                cands.append(p["code"])
            for off in range(1, len(all_codes) + 1):
                d = all_codes[(i + off) % len(all_codes)]
                if d not in cands:
                    cands.append(d)
                    break
            sc = score_candidates(model, win, q, cands, a.digits)
            rows[arm].append({"hop1_hit": hop1_hit, "hop2_hit": hop2_hit,
                              "retrieval_hit": hop2_hit, "top1_hit": hop2_hit,
                              "answer_exact": cands[int(np.argmax(sc))] == p["code"],
                              "chance": 1.0 / len(cands), "ncand": len(cands)})
    elapsed = time.perf_counter() - t0

    print(json.dumps({"stage": "arm", "arm": "hop1_pointer_extracted",
                      "n": len(planted),
                      "relay_found_frac": round(
                          sum(r["hop1_hit"] for r in rows["two_hop"]) / len(planted), 4)}),
          flush=True)
    for arm, v in rows.items():
        r = cell(v)
        r["answer_exact_given_hop2"] = (
            round(sum(x["answer_exact"] for x in v if x["top1_hit"])
                  / max(1, sum(x["top1_hit"] for x in v)), 4))
        print(json.dumps({"stage": "arm", "arm": arm, **r,
                          "ms_per_question": round(elapsed * 1000 / len(v), 1)}),
              flush=True)
    if a.out:
        with open(a.out, "w") as f:
            json.dump({"facts": len(planted), "bytes": len(doc),
                       "arms": {k: cell(v) for k, v in rows.items()}}, f, indent=2)


if __name__ == "__main__":
    main()
