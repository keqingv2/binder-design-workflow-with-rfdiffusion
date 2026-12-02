"""Measure backbone shape and sequence composition."""

from __future__ import annotations

import math
from collections import Counter, OrderedDict
from dataclasses import dataclass, asdict

from .structure import parse_pdb


def ca_by_chain(path):
    out = OrderedDict()
    for a in parse_pdb(path):
        if a.name == "CA":
            out.setdefault(a.chain, []).append(a.xyz)
    return out


def find_binder_chain(chains, lo, hi):
    """The chain whose length falls in the designed binder window.

    Returns None if zero or more than one chain qualifies — ambiguity here must
    stop the pipeline, not be guessed at.
    """
    hits = [c for c, v in chains.items() if lo <= len(v) <= hi]
    return hits[0] if len(hits) == 1 else None


def radius_of_gyration(pts):
    n = len(pts)
    cen = [sum(p[i] for p in pts) / n for i in range(3)]
    return (sum(sum((p[i] - cen[i]) ** 2 for i in range(3)) for p in pts) / n) ** 0.5


def expected_rg(n):
    """Empirical globular expectation, Rg ~= 2.2 * N^0.38."""
    return 2.2 * n ** 0.38


def helix_flags(pts):
    """Per-residue alpha-helical flag from i->i+3 and i->i+4 CA distances.

    An ideal alpha-helix gives ~5.0 and ~6.2 A. The windows are deliberately
    loose; this classifies geometry, it is not DSSP.
    """
    n, out = len(pts), []
    for i in range(n):
        ok = False
        if i + 4 < n:
            d3, d4 = math.dist(pts[i], pts[i + 3]), math.dist(pts[i], pts[i + 4])
            ok = 4.6 < d3 < 5.8 and 5.6 < d4 < 6.8
        out.append(ok)
    return out


def count_segments(flags, min_len=4, gap=2):
    """Count helical stretches, merging breaks shorter than gap."""
    runs, i, n = [], 0, len(flags)
    while i < n:
        if flags[i]:
            j = i
            while j < n and flags[j]:
                j += 1
            if runs and i - runs[-1][1] < gap:
                runs[-1][1] = j
            else:
                runs.append([i, j])
            i = j
        else:
            i += 1
    return sum(1 for a, b in runs if b - a >= min_len)


def shannon_entropy(seq):
    """Bits per residue. Natural globular proteins sit near 4.1."""
    c, m = Counter(seq), len(seq)
    return -sum((v / m) * math.log2(v / m) for v in c.values())


def top2_fraction(seq):
    """Fraction of the sequence made up by its two commonest residues.

    Catches both degeneracy tails at once — poly-alanine and poly-charged —
    where alanine fraction alone sees only one. Natural proteins ~0.15.
    """
    return sum(v for _, v in Counter(seq).most_common(2)) / len(seq)


@dataclass
class BackboneMetrics:
    design: str
    binder_chain: str
    n: int
    rg: float
    rg_ratio: float
    ete_ratio: float
    helix_frac: float
    segments: int
    target_contacts: int

    def as_dict(self):
        return asdict(self)


def analyze_backbone(path, binder_lo, binder_hi, contact_cutoff=10.0, name=None):
    """Geometry for one designed complex. Returns None if the binder is ambiguous."""
    chains = ca_by_chain(path)
    b = find_binder_chain(chains, binder_lo, binder_hi)
    if b is None:
        return None

    B = chains[b]
    T = [p for c, v in chains.items() if c != b for p in v]
    n = len(B)
    rg = radius_of_gyration(B)
    flags = helix_flags(B)

    return BackboneMetrics(
        design=name or path.rsplit("/", 1)[-1].rsplit(".", 1)[0],
        binder_chain=b,
        n=n,
        rg=round(rg, 1),
        rg_ratio=round(rg / expected_rg(n), 2),
        ete_ratio=round(math.dist(B[0], B[-1]) / (1.5 * n), 2),
        helix_frac=round(sum(flags) / n, 2),
        segments=count_segments(flags),
        target_contacts=sum(1 for u in B for v in T if math.dist(u, v) < contact_cutoff),
    )


def readout(rows, baseline=None, targets=None):
    """Median summary against a pre-registered baseline and targets.

    `targets` is whatever was written down BEFORE the run. Comparing against
    anything decided afterwards is not a readout, it is a rationalisation.
    """
    import statistics

    if not rows:
        return "no backbones analysed"
    med = lambda k: round(statistics.median([getattr(r, k) for r in rows]), 2)
    keys = ["ete_ratio", "segments", "rg_ratio", "helix_frac", "target_contacts"]

    out = [f"n = {len(rows)} backbones", ""]
    for k in keys:
        line = f"  median {k:<16} {med(k):>7}"
        if baseline and k in baseline:
            line += f"   (baseline {baseline[k]})"
        if targets and k in targets:
            line += f"   target {targets[k]}"
        out.append(line)
    return "\n".join(out)
