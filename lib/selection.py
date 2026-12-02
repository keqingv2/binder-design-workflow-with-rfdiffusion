"""Combine scored designs, rank them, and write submission files."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path


def load_pooled(paths, run_names=None):
    """Read several scored CSVs into one list, tagging each row with its run."""
    rows = []
    for i, p in enumerate(paths):
        tag = run_names[i] if run_names else Path(p).stem
        for r in csv.DictReader(open(p)):
            r["run"] = r.get("run") or tag
            rows.append(r)
    return rows


def apply_bar(rows, thresholds, seq_key="seq"):
    """Annotate each row with meets_prespecified_bar. Does not filter anything."""
    for r in rows:
        ok = True
        for field, (op, value) in thresholds.items():
            try:
                v = float(r[field])
            except (KeyError, ValueError, TypeError):
                ok = False
                break
            ok = ok and (v <= value if op == "max" else v >= value)
        r["meets_prespecified_bar"] = ok
    return rows


@dataclass
class PassRate:
    n_total: int
    n_unique: int
    n_pass: int

    @property
    def rate(self):
        return self.n_pass / self.n_total if self.n_total else 0.0

    def __str__(self):
        return (f"{self.n_pass}/{self.n_total} met the bar "
                f"({self.rate:.2%}); {self.n_unique} unique sequences")


def pass_rate(rows, seq_key="seq"):
    """Over all rows generated, not over survivors."""
    return PassRate(
        n_total=len(rows),
        n_unique=len({r[seq_key] for r in rows}),
        n_pass=sum(1 for r in rows if r.get("meets_prespecified_bar")),
    )


def rank(rows, order, seq_key="seq"):
    """Sort by a pre-specified key. `order` is [(field, 'asc'|'desc'), ...]."""
    def key(r):
        return tuple(float(r[f]) * (1 if d == "asc" else -1) for f, d in order)
    return sorted(rows, key=key)


def select(rows, order, n, seq_key="seq", max_per_backbone=None, backbone_key=None):
    """Return up to n distinct sequences in rank order, with an optional limit per backbone."""
    seen, per_bb, out = set(), {}, []
    for r in rank(rows, order, seq_key):
        s = r[seq_key]
        if s in seen:
            continue
        if max_per_backbone and backbone_key:
            bb = r.get(backbone_key)
            if per_bb.get(bb, 0) >= max_per_backbone:
                continue
            per_bb[bb] = per_bb.get(bb, 0) + 1
        seen.add(s)
        out.append(r)
        if len(out) == n:
            break
    return out


def write_submission(selected, path, molecule_class, name_prefix,
                     seq_key="seq", length_range=(10, 250)):
    """Validate the molecule class and sequences, then write the submission CSV."""
    valid = {"single_chain", "nanobody", "scfv", "fab_kappa", "fab_lambda"}
    if molecule_class not in valid:
        raise ValueError(f"molecule_class {molecule_class!r} not in {sorted(valid)}")

    lo, hi = length_range
    problems = []
    seqs = [r[seq_key] for r in selected]
    for s in seqs:
        if not (lo <= len(s) <= hi):
            problems.append(f"sequence of length {len(s)} outside {lo}-{hi}")
        bad = set(s) - set("ACDEFGHIKLMNPQRSTVWY")
        if bad:
            problems.append(f"non-standard residues {sorted(bad)}")
    if len(set(seqs)) != len(seqs):
        problems.append("duplicate sequences")
    if problems:
        raise ValueError("submission failed validation:\n  " + "\n  ".join(problems))

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["name", "sequence", "molecule_class"])
        for i, r in enumerate(selected, 1):
            w.writerow([f"{name_prefix}_{i:02d}", r[seq_key], molecule_class])
    return path


def write_full(selected, path, name_prefix):
    """The same designs with every metric and the pass flag, for the record."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, r in enumerate(selected, 1):
        d = dict(r)
        d["name"] = f"{name_prefix}_{i:02d}"
        rows.append(d)
    cols = ["name"] + [c for c in rows[0] if c != "name"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    return path
