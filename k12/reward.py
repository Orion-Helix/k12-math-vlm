"""Bounded arithmetic answer parser. No execution, no search for numbers in a solution."""

import re
import unicodedata
from fractions import Fraction
from math import comb

NUMBER = r"[+-]?(?:[0-9]{1,12}(?:\.[0-9]{1,8})?|\.[0-9]{1,8})(?:/[1-9][0-9]{0,8}|%)?"


def number(s):
    s = unicodedata.normalize("NFKC", str(s)).replace("−", "-").strip()
    if len(s) > 32 or not re.fullmatch(NUMBER, s):
        return None
    try:
        if s.endswith("%"):
            return Fraction(s[:-1]) / 100
        if "/" in s:
            n, d = s.split("/")
            return Fraction(n) / int(d)
        return Fraction(s)
    except (ValueError, ZeroDivisionError):
        return None


def grade(text, gold, stopped=True, thinking=False):
    if not stopped or len(text) > 220:
        return 0, None
    value = unicodedata.normalize("NFKC", text.strip())
    # Exactly one final line. Optional preceding line must be a short arithmetic step.
    pattern = r"(?:[0-9左右列格+\-= ]{1,72}\n)" if thinking else ""
    m = re.fullmatch(pattern + r"答案: *(" + NUMBER + r")", value)
    if not m:
        return 0, None
    pred = number(m.group(1))
    if pred is None:
        return 0, None
    return (3 if pred == number(gold) else 1), m.group(1)


def pass_k(n, c, k):
    if not (1 <= k <= n and 0 <= c <= n):
        raise ValueError("invalid n,c,k")
    return 1 - comb(n - c, k) / comb(n, k)
