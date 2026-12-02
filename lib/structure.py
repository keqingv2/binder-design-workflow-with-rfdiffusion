"""Read PDB atom records, check structures, and prepare target files."""

from __future__ import annotations

import math
import urllib.request
from collections import OrderedDict, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

RCSB = "https://files.rcsb.org/download/{pdb_id}.pdb"


@dataclass
class Atom:
    name: str
    resn: str
    chain: str
    resi: int
    icode: str
    altloc: str
    xyz: tuple

    @property
    def key(self):
        return (self.chain, self.resi, self.icode)


def parse_pdb(path, keep_altloc_first=True):
    """Return a list of Atom from ATOM records. HETATM is ignored.

    Alternate conformations are a quiet source of duplicate CA atoms, which is
    one of the ways a residue count can lie. By default only the first altloc of
    each atom is kept; pass keep_altloc_first=False to see them all.
    """
    atoms, seen = [], set()
    for line in Path(path).read_text().splitlines():
        if not line.startswith("ATOM"):
            continue
        a = Atom(
            name=line[12:16].strip(),
            resn=line[17:20].strip(),
            chain=line[21],
            resi=int(line[22:26]),
            icode=line[26].strip(),
            altloc=line[16].strip(),
            xyz=(float(line[30:38]), float(line[38:46]), float(line[46:54])),
        )
        if keep_altloc_first:
            k = (a.chain, a.resi, a.icode, a.name)
            if k in seen:
                continue
            seen.add(k)
        atoms.append(a)
    return atoms


def fetch_pdb(pdb_id, dest_dir):
    """Download a PDB from RCSB if it is not already on disk. Returns the path."""
    dest = Path(dest_dir) / f"{pdb_id.upper()}.pdb"
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(RCSB.format(pdb_id=pdb_id.upper()), timeout=60) as r:
        dest.write_bytes(r.read())
    return dest


@dataclass
class ChainReport:
    chain: str
    ca_lines: int
    unique_residues: int
    first: int
    last: int
    gaps: list = field(default_factory=list)
    duplicate_coords: int = 0

    @property
    def contiguous(self):
        return not self.gaps

    @property
    def consistent(self):
        """CA line count should equal unique residue count. If not, something is
        duplicated — overlaid copies, or altlocs that slipped through."""
        return self.ca_lines == self.unique_residues


@dataclass
class Census:
    path: str
    size_bytes: int
    chains: dict
    identity_conflicts: list
    total_atoms: int

    @property
    def problems(self):
        out = []
        for c in self.chains.values():
            if not c.consistent:
                out.append(
                    f"chain {c.chain}: {c.ca_lines} CA lines but {c.unique_residues} "
                    f"unique residues — duplicated or overlaid copies"
                )
            if c.duplicate_coords:
                out.append(f"chain {c.chain}: {c.duplicate_coords} CA atoms share coordinates")
            if c.gaps:
                out.append(f"chain {c.chain}: {len(c.gaps)} internal gap(s) at {c.gaps[:8]}")
        for ch, resi, identities in self.identity_conflicts:
            out.append(
                f"residue {resi} is {'/'.join(sorted(identities))} on different chains — "
                f"the file likely mixes structures"
            )
        return out

    def report(self):
        lines = [
            f"{self.path}  ({self.size_bytes / 1024:.0f} KB, {self.total_atoms} atoms, "
            f"{len(self.chains)} chain(s))"
        ]
        for c in sorted(self.chains.values(), key=lambda x: x.chain):
            flag = "" if c.consistent and not c.gaps else "   <-- CHECK"
            lines.append(
                f"  chain {c.chain}: {c.ca_lines:>4} CA, {c.unique_residues:>4} unique, "
                f"range {c.first}-{c.last}{flag}"
            )
        for p in self.problems:
            lines.append(f"  PROBLEM  {p}")
        if not self.problems:
            lines.append("  no problems found")
        return "\n".join(lines)


def census(path):
    """Full structural census. Report what is in the file, not what you expect."""
    atoms = parse_pdb(path, keep_altloc_first=False)
    by_chain = defaultdict(list)
    for a in atoms:
        if a.name == "CA":
            by_chain[a.chain].append(a)

    chains, resn_by_resi = {}, defaultdict(set)
    for ch, cas in by_chain.items():
        resis = [a.resi for a in cas]
        uniq = sorted(set(resis))
        coords = [tuple(round(v, 2) for v in a.xyz) for a in cas]
        gaps = [i for i in range(uniq[0], uniq[-1] + 1) if i not in set(uniq)] if uniq else []
        chains[ch] = ChainReport(
            chain=ch,
            ca_lines=len(cas),
            unique_residues=len(uniq),
            first=uniq[0] if uniq else 0,
            last=uniq[-1] if uniq else 0,
            gaps=gaps,
            duplicate_coords=len(coords) - len(set(coords)),
        )
        for a in cas:
            resn_by_resi[a.resi].add(a.resn)

    conflicts = [(None, r, v) for r, v in sorted(resn_by_resi.items()) if len(v) > 1]
    return Census(
        path=str(path),
        size_bytes=Path(path).stat().st_size,
        chains=chains,
        identity_conflicts=conflicts,
        total_atoms=len(atoms),
    )


def write_chains(src, dest, chains):
    """Write only the named protein chains to a new PDB. Nothing else is altered."""
    keep = set(chains)
    out = [l for l in Path(src).read_text().splitlines()
           if l.startswith("ATOM") and l[21] in keep]
    Path(dest).write_text("\n".join(out) + "\nEND\n")
    return Path(dest)


def prepare_target(pdb_id, chains, work_dir, expect_hotspots=()):
    """Fetch, crop and census a design target.

    Returns (path, census, residue_range). The residue range comes from the
    census, never from an assumption about the deposit: naming residues the file
    does not model points the design at nothing.

    Raises if the census finds a problem, or if a declared hotspot is absent.
    """
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    src = fetch_pdb(pdb_id, work)
    dest = write_chains(src, work / f"target_{''.join(chains)}.pdb", chains)

    c = census(dest)
    if c.problems:
        raise ValueError("census found problems:\n" + c.report())

    missing = set(chains) - set(c.chains)
    if missing:
        raise ValueError(f"requested chains absent from {pdb_id}: {sorted(missing)}")

    lo = max(r.first for r in c.chains.values())
    hi = min(r.last for r in c.chains.values())

    atoms = {(a.chain, a.resi): a.resn for a in parse_pdb(dest) if a.name == "CA"}
    for h in expect_hotspots:
        ch, resi = h[0], int(h[1:])
        if (ch, resi) not in atoms:
            raise ValueError(f"hotspot {h} is not present in the cropped target")
        if not (lo <= resi <= hi):
            raise ValueError(f"hotspot {h} lies outside the usable range {lo}-{hi}")

    return dest, c, (lo, hi)


def build_contig(chains, lo, hi, binder_min, binder_max):
    """RFdiffusion contig from measured values. `/0` marks a chain break.

    The range must come from the census. Naming 1-157 on a deposit that models
    6-157 points the design at five residues that do not exist.
    """
    parts = [f"{c}{lo}-{hi}/0" for c in chains]
    return "[" + " ".join(parts) + f" {binder_min}-{binder_max}]"


def distance(a, b):
    return math.dist(a, b)


def hotspot_separation(path, hotspots):
    """Max pairwise CA-CA distance across the hotspot set.

    A set whose residues sit further apart than one binder can span is not a
    hotspot set, it is two. Roughly 25 A is the working ceiling for a 40-100 aa
    binder — an estimate, not a measured limit.
    """
    ca = {(a.chain, a.resi): a.xyz for a in parse_pdb(path) if a.name == "CA"}
    pts = []
    for h in hotspots:
        k = (h[0], int(h[1:]))
        if k not in ca:
            raise ValueError(f"hotspot {h} not in {path}")
        pts.append((h, ca[k]))
    worst, pair = 0.0, None
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            d = distance(pts[i][1], pts[j][1])
            if d > worst:
                worst, pair = d, (pts[i][0], pts[j][0])
    return worst, pair
