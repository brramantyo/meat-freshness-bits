"""
itcore.py: the information-theory core of the app, written from scratch (no compression libraries).

Conventions (stated so a hand calculation can match the app exactly)
  - Logarithms are base 2, so rates and entropies are in bits.
  - Quantizer: q = floor(y / step + 1/2)  (round half up), reconstruction y_hat = q * step.
  - Huffman tie-breaking: nodes are kept in a priority queue ordered by (weight, creation order).
    Original symbols are created first, in sorted order; every merged node is created after them.
    The first node taken from the queue (the lighter one, or on a tie the older one) gets bit 0,
    the second gets bit 1.
  - A source with a single symbol gets the empty codeword (length 0): the decoder already knows it.
"""
from __future__ import annotations

import heapq
import math
from collections import Counter
from dataclasses import dataclass, field

# ------------------------------------------------------------------ basic measures


def entropy(probs) -> float:
    """H = -sum p log2 p, with 0 log 0 = 0."""
    h = -sum(p * math.log2(p) for p in probs if p > 0)
    return h if h > 0 else 0.0  # avoid printing -0.0


def relative_entropy(p, q) -> float:
    """D(p || q) in bits. Infinite if q(x) = 0 where p(x) > 0."""
    total = 0.0
    for pi, qi in zip(p, q):
        if pi > 0:
            if qi <= 0:
                return math.inf
            total += pi * math.log2(pi / qi)
    return total


def mutual_information_2x2(n00, n01, n10, n11) -> float:
    """I(A;B) from a 2x2 table of counts, rows = A, columns = B."""
    n = n00 + n01 + n10 + n11
    if n == 0:
        return 0.0
    joint = [n00 / n, n01 / n, n10 / n, n11 / n]
    pa = [(n00 + n01) / n, (n10 + n11) / n]
    pb = [(n00 + n10) / n, (n01 + n11) / n]
    return entropy(pa) + entropy(pb) - entropy(joint)


# ------------------------------------------------------------------ uniform scalar quantizer


def quantize(values, step: float):
    """Uniform scalar quantizer. Returns integer indices q = floor(y/step + 1/2)."""
    if step <= 0:
        raise ValueError("step must be positive")
    return [math.floor(y / step + 0.5) for y in values]


def dequantize(indices, step: float):
    return [q * step for q in indices]


# ------------------------------------------------------------------ Huffman code


@dataclass
class HuffmanResult:
    symbols: list                      # in sorted order
    counts: dict
    probs: dict
    codes: dict                        # symbol -> codeword string
    merges: list = field(default_factory=list)  # (step, left_label, left_w, right_label, right_w, new_w)
    entropy: float = 0.0
    avg_length: float = 0.0
    kraft_sum: float = 0.0

    @property
    def lengths(self):
        return {s: len(c) for s, c in self.codes.items()}

    def bound_holds(self) -> bool:
        """Source coding theorem for an optimal symbol code: H <= L < H + 1.
        The single-symbol case uses the empty codeword, so L = 0 = H."""
        if len(self.symbols) == 1:
            return self.avg_length == 0.0
        return self.entropy - 1e-12 <= self.avg_length < self.entropy + 1


def huffman(sequence) -> HuffmanResult:
    """Build a Huffman code for the empirical distribution of `sequence` (any hashable, sortable symbols)."""
    counts = Counter(sequence)
    if not counts:
        raise ValueError("empty input")
    symbols = sorted(counts)
    n = sum(counts.values())
    probs = {s: counts[s] / n for s in symbols}
    res = HuffmanResult(symbols=symbols, counts=dict(counts), probs=probs, codes={})
    res.entropy = entropy(probs.values())

    if len(symbols) == 1:  # edge case: nothing to send
        res.codes = {symbols[0]: ""}
        res.kraft_sum = 1.0  # 2^-0 = 1
        return res

    # node: (weight, creation_order, label, children or symbol)
    heap = []
    order = 0
    for s in symbols:
        heapq.heappush(heap, (counts[s], order, str(s), ("leaf", s)))
        order += 1
    step = 0
    while len(heap) > 1:
        w0, o0, lab0, node0 = heapq.heappop(heap)   # gets bit 0
        w1, o1, lab1, node1 = heapq.heappop(heap)   # gets bit 1
        step += 1
        label = f"({lab0}+{lab1})"
        res.merges.append((step, lab0, w0, lab1, w1, w0 + w1))
        heapq.heappush(heap, (w0 + w1, order, label, ("node", node0, node1)))
        order += 1

    def walk(node, prefix):
        if node[0] == "leaf":
            res.codes[node[1]] = prefix
        else:
            walk(node[1], prefix + "0")
            walk(node[2], prefix + "1")

    walk(heap[0][3], "")
    res.avg_length = sum(probs[s] * len(res.codes[s]) for s in symbols)
    res.kraft_sum = sum(2.0 ** -len(res.codes[s]) for s in symbols)
    return res


def encode(sequence, codes: dict) -> str:
    return "".join(codes[s] for s in sequence)


def decode(bits: str, codes: dict, n_symbols: int | None = None):
    """Decode a prefix code by reading bits left to right. For the single-symbol (empty codeword)
    case the number of symbols must be given, since no bits are sent."""
    if len(codes) == 1:
        (s,) = codes
        return [s] * (n_symbols or 0)
    inverse = {c: s for s, c in codes.items()}
    out, cur = [], ""
    for b in bits:
        cur += b
        if cur in inverse:
            out.append(inverse[cur])
            cur = ""
    if cur:
        raise ValueError(f"trailing bits do not form a codeword: {cur}")
    return out
