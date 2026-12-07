"""
labs.py: the hand-checkable Huffman lab. All numbers come from itcore.py (our own code).
It takes the text the user typed and returns Markdown with every intermediate quantity,
so a hand calculation can be compared line by line.
"""
import math

import itcore

MAX_SYMBOLS = 200


def _numbers(text):
    parts = [p for p in text.replace(";", ",").replace("\n", ",").replace(" ", ",").split(",") if p.strip()]
    return [float(p) for p in parts]


def _fmt(x, d=4):
    if abs(x) < 0.5 * 10 ** -d:
        x = 0.0  # no "-0.0000"
    return f"{x:.{d}f}"


def _ok(flag):
    return "✓" if flag else "✗"


def huffman_lab(mode, text, step):
    quant_md = ""
    try:
        text = (text or "").strip()
        if not text:
            raise ValueError("enter some input")
        if mode.startswith("Real"):
            if step is None or float(step) <= 0:
                raise ValueError("the step Δ must be positive")
            step = float(step)
            ys = _numbers(text)
            if len(ys) > MAX_SYMBOLS:
                raise ValueError(f"at most {MAX_SYMBOLS} values")
            seq = itcore.quantize(ys, step)
            yhat = itcore.dequantize(seq, step)
            err = [y - h for y, h in zip(ys, yhat)]
            mse = sum(e * e for e in err) / len(err)
            rows = ["| i | yᵢ | yᵢ/Δ + ½ | qᵢ | ŷᵢ = qᵢΔ | yᵢ − ŷᵢ |", "|---|---|---|---|---|---|"]
            for i, (y, q, h, e) in enumerate(zip(ys, seq, yhat, err), 1):
                rows.append(f"| {i} | {_fmt(y)} | {_fmt(y / step + 0.5)} | **{q}** | {_fmt(h)} | {_fmt(e)} |")
            quant_md = (f"### Step 0 · Quantize  (Δ = {_fmt(step)}, qᵢ = floor(yᵢ/Δ + ½))\n\n"
                        + "\n".join(rows)
                        + f"\n\nMSE = {_fmt(mse, 6)}  (Δ²/12 = {_fmt(step ** 2 / 12, 6)})\n\n")
        else:
            toks = text.split() if (" " in text or "," in text) else list(text)
            seq = [t for t in (t.strip(",") for t in toks) if t]
            if len(seq) > MAX_SYMBOLS:
                raise ValueError(f"at most {MAX_SYMBOLS} symbols")
        r = itcore.huffman(seq)
    except ValueError as e:
        return f"**Input problem:** {e}."

    n, k = len(seq), len(r.symbols)
    md = [quant_md + f"### Step 1 · Count  (n = {n}, {k} symbol{'s' if k != 1 else ''})\n"]
    md.append("| x | count | p(x) | −log₂ p(x) | codeword | ℓ(x) |\n|---|---|---|---|---|---|")
    for s in r.symbols:
        p = r.probs[s]
        md.append(f"| {s} | {r.counts[s]} | {_fmt(p)} | {_fmt(-math.log2(p))} | `{r.codes[s] or '(empty)'}` | {len(r.codes[s])} |")
    md.append(f"\n### Step 2 · Entropy\n\nH = −Σ p(x) log₂ p(x) = **{_fmt(r.entropy)} bits/symbol**")

    if k == 1:
        md.append(f"\n### Edge case · one symbol\n\n"
                  f"| Check | Value | |\n|---|---|---|\n"
                  f"| Codeword | (empty), L = 0 | |\n"
                  f"| H ≤ L < H + 1 | 0 ≤ 0 < 1 | {_ok(r.bound_holds())} |\n"
                  f"| Kraft sum | 2⁰ = 1 ≤ 1 | ✓ |\n\n"
                  "The receiver already knows the only symbol, so nothing is sent.")
        return "\n".join(md)

    md.append("\n### Step 3 · Merge the two lightest  (tie: older node first; first taken = 0)\n")
    md.append("| step | bit 0 | weight | bit 1 | weight | new weight |\n|---|---|---|---|---|---|")
    for st, a, wa, b, wb, w in r.merges:
        md.append(f"| {st} | {a} | {wa} | {b} | {wb} | {w} |")

    bits = itcore.encode(seq, r.codes)
    back = itcore.decode(bits, r.codes)
    fixed = math.ceil(math.log2(k))
    shown = bits if len(bits) <= 400 else bits[:400] + "…"
    md.append(f"\n### Step 4 · Encode and decode\n\n{n} symbols → **{len(bits)} bits**\n\n`{shown}`\n\n"
              f"Decoded back to the input: **{'yes' if back == seq else 'NO'}**")
    md.append(f"\n### Step 5 · Check against the theory\n\n"
              f"| Check | Value | |\n|---|---|---|\n"
              f"| Average length L | {len(bits)}/{n} = {_fmt(r.avg_length)} | |\n"
              f"| H ≤ L < H + 1 | {_fmt(r.entropy)} ≤ {_fmt(r.avg_length)} < {_fmt(r.entropy + 1)} | {_ok(r.bound_holds())} |\n"
              f"| Kraft sum Σ 2^(−ℓ) | {_fmt(r.kraft_sum)} ≤ 1 | {_ok(r.kraft_sum <= 1 + 1e-12)} |\n"
              f"| Efficiency H/L | {_fmt(100 * r.entropy / r.avg_length, 1)}% | |\n"
              f"| Fixed-length code | {fixed} bits/symbol = {fixed * n} bits | |")
    return "\n".join(md)
