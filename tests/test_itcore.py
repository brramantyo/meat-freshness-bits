"""Tests for the information-theory core. Run from the project folder:  python -m pytest -q"""
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import itcore  # noqa: E402


# ---------------------------------------------------------------- Huffman, source coding theorem
def test_huffman_abracadabra_matches_guide():
    r = itcore.huffman("ABRACADABRA")
    assert r.counts == {"A": 5, "B": 2, "R": 2, "C": 1, "D": 1}
    assert math.isclose(r.entropy, 2.0404, abs_tol=1e-4)
    assert math.isclose(r.avg_length, 23 / 11)          # same L as the course guide's example
    assert math.isclose(r.kraft_sum, 1.0)               # a full prefix code meets Kraft with equality
    assert r.bound_holds()                               # H <= L < H + 1
    bits = itcore.encode("ABRACADABRA", r.codes)
    assert len(bits) == 23
    assert "".join(itcore.decode(bits, r.codes)) == "ABRACADABRA"


def test_huffman_prefix_free():
    r = itcore.huffman([0, 0, 0, 1, 1, -1, 2, 0, -1, 1])
    words = list(r.codes.values())
    assert not any(a != b and b.startswith(a) for a in words for b in words)


def test_huffman_single_symbol_edge_case():
    r = itcore.huffman("AAAA")
    assert r.codes == {"A": ""}
    assert r.entropy == 0 and r.avg_length == 0
    assert r.bound_holds()
    assert itcore.decode("", r.codes, n_symbols=4) == ["A"] * 4


def test_huffman_uniform_four_symbols():
    r = itcore.huffman("ABCD")
    assert all(len(c) == 2 for c in r.codes.values())
    assert math.isclose(r.avg_length, 2.0) and math.isclose(r.entropy, 2.0)


# ---------------------------------------------------------------- quantizer
def test_quantizer_round_half_up():
    assert itcore.quantize([0.25, -0.25, 0.75, -0.8, 0.1], 0.5) == [1, 0, 2, -2, 0]
    assert itcore.dequantize([1, -2], 0.5) == [0.5, -1.0]


# ---------------------------------------------------------------- relative entropy, mutual information
def test_relative_entropy():
    assert itcore.relative_entropy([0.5, 0.5], [0.5, 0.5]) == 0
    assert math.isclose(itcore.relative_entropy([1.0, 0.0], [0.5, 0.5]), 1.0)
    assert itcore.relative_entropy([0.5, 0.5], [1.0, 0.0]) == math.inf


def test_mutual_information_2x2():
    h = itcore.entropy([271 / 566, 295 / 566])
    assert math.isclose(itcore.mutual_information_2x2(271, 0, 0, 295), h)   # decisions identical
    assert math.isclose(itcore.mutual_information_2x2(25, 25, 25, 25), 0.0, abs_tol=1e-12)


# ---------------------------------------------------------------- YOUR trial example (fill in by hand first)
# Trial example from the report (Section 6). Input chosen and worked by hand by the author.
def test_trial_example():
    values = [0.05, 0.07, -0.05, -0.07, 0.31, 0.29, -0.31, -0.29]
    step = 0.25
    q = itcore.quantize(values, step)
    assert q == [0, 0, 0, 0, 1, 1, -1, -1]        # hand-computed, Step 0
    r = itcore.huffman(q)
    assert r.codes == {-1: "10", 0: "0", 1: "11"}  # hand-computed codewords, Step 5
    assert itcore.encode(q, r.codes) == "000011111010"   # 12 bits, Step 6
    assert math.isclose(r.entropy, 1.5)                  # H, Step 4
    assert math.isclose(r.avg_length, 1.5)               # L = 12/8, Step 7
    assert math.isclose(r.kraft_sum, 1.0)
    assert r.bound_holds()                               # 1.5 <= 1.5 < 2.5


def test_trial_edge_case_one_symbol():
    values = [-0.08, -0.03, 0.04, 0.09]              # all round to 0
    r = itcore.huffman(itcore.quantize(values, 0.25))
    assert itcore.quantize(values, 0.25) == [0, 0, 0, 0]
    assert r.codes == {0: ""}                        # empty codeword, nothing is sent
    assert r.entropy == 0.0 and r.avg_length == 0.0
    assert r.bound_holds()                           # 0 <= 0 < 1
