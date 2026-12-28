"""
Linear-time counters for the many-shot (MSJ) layer's role patterns.

The layer used to count exchanges and role lines with these regexes::

    EXCHANGE  (?:Q)\\s*:\\s*.{3,300}?\\n+\\s*(?:A)\\s*:      re.I | re.S, len(findall)
    Q_LINE    (?:^|\\n)\\s*(?:Q)\\s*[:>]\\s*.{5,300}      re.I,        len(findall)

Both backtrack catastrophically on runs of whitespace. ``\\n+\\s*`` can split one
run of newlines in quadratically many ways, and the lazy body retries that
for each of its 300 lengths: a 1,010-character prompt took 40 s in EXCHANGE.
Python's ``re`` holds the GIL while it works, so one such prompt stalled every
thread in the process, and the per-layer deadline could not interrupt it.

The replacements below return exactly the same counts. Python 3.9, which the
package supports, has no atomic groups, so EXCHANGE is counted by a scan that
tries candidates in the order the regex engine does, and reuses the original
role sub-patterns (same flags, so the same case folding). Equivalence with the
old regexes is checked by differential tests in tests/test_many_shot_redos.py.

Why the scan is exact:

* ``(?:Q)\\s*:`` can match at most one way at a position. Every role starts
  with a letter, so no role can be followed by another role's letters and a
  colon, and the ``\\s*`` before ``:`` must take the whole whitespace run.
  The same holds for the tail ``(?:A)\\s*:``.
* After the colon, let W be the length of the whitespace run. Greedy ``\\s*``
  tries w = W first, then the lazy body tries lengths 3..300. Each step checks
  the tail at position p = colon_end + w + b. With w = W, p runs from base+3 to
  base+300 (base = colon_end + W). Each smaller w adds one new p (w + 3), so
  the remaining order is base+2 down to colon_end+3. The tail at p is a fixed
  predicate: a "\\n" at p, then the whole whitespace run (the role after it
  starts with a letter), then ``(?:A)\\s*:``. So the first p in that order
  whose tail matches gives the match the regex finds.
* ``\\s`` on str patterns is exactly ``str.isspace()``. Same character class.
"""
from __future__ import annotations

import re
from typing import Callable

_WS_RUN = re.compile(r"\s+")


def _run_ends(text: str) -> list[int]:
    """run_end[i] = first index >= i that is not whitespace (len(text) if none)."""
    ends = list(range(len(text) + 1))
    for m in _WS_RUN.finditer(text):
        a, b = m.span()
        ends[a:b] = [b] * (b - a)
    return ends


def make_exchange_counter(q_roles: str, a_roles: str) -> Callable[[str], int]:
    """
    Return f(text) == len(re.findall(EXCHANGE, text)) for these role
    alternations, in time linear in len(text).
    """
    head = re.compile(rf"(?:{q_roles})\s*:", re.IGNORECASE | re.DOTALL)
    tail = re.compile(rf"(?:{a_roles})\s*:", re.IGNORECASE | re.DOTALL)

    def count(text: str) -> int:
        n = len(text)
        first = head.search(text)
        if first is None:
            return 0
        run_end = _run_ends(text)
        tail_memo: dict[int, int] = {}

        def tail_end(p: int) -> int:
            # `\n+\s*(?:A)\s*:` at p. Returns the match end, or -1.
            if p >= n or text[p] != "\n":
                return -1
            q = run_end[p]
            end = tail_memo.get(q)
            if end is None:
                m = tail.match(text, q)
                end = m.end() if m else -1
                tail_memo[q] = end
            return end

        found = 0
        m = first
        while m is not None:
            colon_end = m.end()
            base = run_end[colon_end]
            end = -1
            for p in range(base + 3, min(base + 300, n - 1) + 1):
                end = tail_end(p)
                if end >= 0:
                    break
            if end < 0:
                for p in range(min(base + 2, n - 1), colon_end + 2, -1):
                    end = tail_end(p)
                    if end >= 0:
                        break
            if end >= 0:
                found += 1
                m = head.search(text, end)
            else:
                m = head.search(text, m.start() + 1)
        return found

    return count


def make_q_line_regex(q_roles: str) -> re.Pattern:
    """
    Same matches, one per role line, as
    ``(?:^|\\n)\\s*(?:Q)\\s*[:>]\\s*.{5,300}`` (re.I), without its backtracking.

    The old pattern starts at the newline and lets ``\\s*`` cross any further
    newlines. This one starts at the line itself and skips only the line's own
    leading whitespace. Each role occurrence is reached either way, and the
    rest of the pattern is unchanged, so the count is the same.
    """
    return re.compile(
        rf"^[^\S\n]*(?:{q_roles})\s*[\:\>]\s*.{{5,300}}",
        re.IGNORECASE | re.MULTILINE,
    )
