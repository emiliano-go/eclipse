"""How much probability does the model put on the ten digit bytes?

A byte model that cannot emit a digit cannot write numeric literals, version
numbers, or any identifier that contains one, which decides whether code is in
reach at all. This reports the mean probability of each byte 0x30..0x39 over
12,276 next-byte positions in mid-file prose from the training corpus, against
the 1/256 baseline, conditioned on a byte being emitted (4 of the 260 logits
are specials; they take 0.10% of the mass).

Measured on final_ts.pt: every digit is 487x to 38,636x below uniform, the
digit bytes together take 1.4e-5 of the mass (2,889x below uniform), no digit
is ever the argmax, and letters sit 7.3x above uniform. So this is not one
unlucky token, it is the whole digit range: the corpus holds a few dozen digits
in 536 MB, and the output distribution reflects that.
"""
import sys

sys.path.insert(0, "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom")

import numpy as np
import torch

from say import build

TEXT = "/data/ornith-byte/text/tinystories_v2_train.txt"
CKPT = "/data/ornith-byte/runs/final_ts.pt"
SEQ = 1024
ROWS = 12
OFF = 200 * 1024 * 1024


def main():
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    model = build(ck, "cuda")
    raw = np.fromfile(TEXT, dtype=np.uint8, count=ROWS * SEQ + OFF)[OFF:]
    rows = torch.from_numpy(raw[: ROWS * SEQ].astype(np.int64)).view(ROWS, SEQ).cuda()
    with torch.no_grad():
        lg, _ = model(rows)
        p = torch.softmax(lg.float(), dim=-1)
    q = p[:, :-1, :].reshape(-1, p.shape[-1])
    b = q[:, :256]
    b = b / b.sum(-1, keepdim=True)
    unif = 1.0 / 256.0
    per = [b[:, 48 + k].mean().item() for k in range(10)]
    mass10 = b[:, 48:58].sum(-1).mean().item()
    letters = float(np.mean([b[:, 97 + k].mean().item() for k in range(26)]))
    am = b.argmax(-1)
    print({
        "positions": b.shape[0],
        "per_digit_below_uniform": {str(k): round(unif / v, 1) for k, v in enumerate(per)},
        "digit_mass": round(mass10, 8),
        "digit_mass_below_uniform": round((10 * unif) / mass10, 1),
        "letter_above_uniform": round(letters / unif, 2),
        "letter_over_digit": round(letters / (mass10 / 10), 0),
        "argmax_is_digit_frac": round(float(((am >= 48) & (am <= 57)).float().mean()), 8),
        "max_digit_mass_at_one_position": round(b[:, 48:58].sum(-1).max().item(), 5),
        "special_mass": round(1 - q[:, :256].sum(-1).mean().item(), 6),
    })


main()
