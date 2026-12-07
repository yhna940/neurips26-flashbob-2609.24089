"""Published values the reproduction is checked against.

Constants only, copied from Appendix K Table 10 of the paper. bench.py stores
the matching cell in every results row.
"""

# Appendix K Table 10, the full d=64 A100 80GB sweep behind Table 1 (left).
# Values are (median ms, peak MiB); None means the paper reports OOM. The
# paper's `math` column is listed under math-sdpa (see cell.py).
PAPER: dict[int, dict[str, tuple[float, float] | None]] = {
    256: {"math-sdpa": (1.82, 212), "hvp-m": (1.58, 114), "hvp-s": (1.66, 116), "bob": (0.94, 95)},
    512: {"math-sdpa": (4.95, 668), "hvp-m": (2.31, 315), "hvp-s": (2.33, 318), "bob": (1.29, 171)},
    1024: {"math-sdpa": (17.66, 2375), "hvp-m": (7.39, 1045), "hvp-s": (6.41, 1051), "bob": (2.57, 323)},
    2048: {"math-sdpa": (68.80, 8957), "hvp-m": (28.34, 3805), "hvp-s": (22.73, 3817), "bob": (7.53, 630)},
    4096: {"math-sdpa": (265.67, 34794), "hvp-m": (114.89, 14521), "hvp-s": (89.14, 14546), "bob": (25.80, 1243)},
    8192: {"math-sdpa": None, "hvp-m": (468.93, 55971), "hvp-s": (356.84, 56020), "bob": (95.11, 1702)},
    16384: {"math-sdpa": None, "hvp-m": None, "hvp-s": None, "bob": (365.73, 3372)},
    32768: {"math-sdpa": None, "hvp-m": None, "hvp-s": None, "bob": (1449.06, 6744)},
    65536: {"math-sdpa": None, "hvp-m": None, "hvp-s": None, "bob": (5843.14, 13488)},
    131072: {"math-sdpa": None, "hvp-m": None, "hvp-s": None, "bob": (23528.87, 26976)},
    262144: {"math-sdpa": None, "hvp-m": None, "hvp-s": None, "bob": (94853.72, 53952)},
}
