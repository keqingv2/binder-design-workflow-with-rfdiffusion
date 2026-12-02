"""Load target settings and check required fields."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import yaml

REQUIRED = ["target", "hotspots", "generation", "verification", "selection"]
# Optional stages. Absent means off, as does `enabled: false`. They are not in
# REQUIRED on purpose: a target that needs neither should not carry empty blocks.
OPTIONAL_STAGES = ("ensemble", "md")
VALID_MOLECULE_CLASS = {"single_chain", "nanobody", "scfv", "fab_kappa", "fab_lambda"}


@dataclass
class Config:
    raw: dict
    path: Path

    def __getitem__(self, k):
        return self.raw[k]

    def get(self, k, default=None):
        return self.raw.get(k, default)

    # --- convenience accessors for the values used in more than one place
    @property
    def pdb_id(self):
        return self["target"]["pdb_id"]

    @property
    def chains(self):
        return list(self["target"]["chains"])

    @property
    def hotspots(self):
        return list(self["hotspots"]["residues"])

    @property
    def binder_range(self):
        g = self["generation"]
        return int(g["binder_min"]), int(g["binder_max"])

    @property
    def thresholds(self):
        """{field: (op, value)} for selection.apply_bar."""
        t = self["verification"]["pass_thresholds"]
        out = {}
        for k, v in t.items():
            if k.startswith("max_"):
                out[k[4:]] = ("max", float(v))
            elif k.startswith("min_"):
                out[k[4:]] = ("min", float(v))
            else:
                raise ValueError(f"threshold {k!r} must start with max_ or min_")
        return out

    @property
    def soluble(self) -> bool:
        """SolubleMPNN weights, or plain ProteinMPNN. Absent means plain."""
        return bool(self["generation"].get("soluble", False))

    def stage_enabled(self, name: str) -> bool:
        """Is an optional stage switched on? Absent section means no."""
        if name not in OPTIONAL_STAGES:
            raise KeyError(f"{name!r} is not an optional stage {OPTIONAL_STAGES}")
        block = self.get(name) or {}
        return bool(block.get("enabled", False))

    @property
    def order(self):
        return [(d["field"], d["direction"]) for d in self["selection"]["rank_by"]]


def load(path):
    raw = yaml.safe_load(Path(path).read_text())
    missing = [k for k in REQUIRED if k not in raw]
    if missing:
        raise ValueError(f"{path}: missing required section(s) {missing}")

    mc = raw["selection"].get("molecule_class")
    if mc not in VALID_MOLECULE_CLASS:
        raise ValueError(
            f"{path}: molecule_class {mc!r} is not one of {sorted(VALID_MOLECULE_CLASS)}. "
            f"A de novo single-domain binder is 'single_chain'."
        )

    for name in OPTIONAL_STAGES:
        block = raw.get(name)
        if block is None:
            continue
        if not isinstance(block, dict):
            raise ValueError(f"{path}: {name} must be a mapping, got {type(block).__name__}")
        if "enabled" not in block:
            raise ValueError(
                f"{path}: set {name}.enabled to true or false."
            )

    cfg = Config(raw=raw, path=Path(path))
    cfg.thresholds  # raises if malformed
    cfg.order
    return cfg


def git_committed(path):
    """Return whether the config is committed and unchanged, with a short explanation."""
    p = Path(path).resolve()
    try:
        root = subprocess.run(["git", "rev-parse", "--show-toplevel"],
                              cwd=p.parent, capture_output=True, text=True, check=True)
        repo = Path(root.stdout.strip())
        rel = p.relative_to(repo)
        dirty = subprocess.run(["git", "status", "--porcelain", "--", str(rel)],
                               cwd=repo, capture_output=True, text=True).stdout.strip()
        if dirty:
            return False, f"{rel} has uncommitted changes"
        log = subprocess.run(["git", "log", "-1", "--format=%h %ad", "--date=short",
                              "--", str(rel)], cwd=repo, capture_output=True, text=True)
        out = log.stdout.strip()
        if not out:
            return False, f"{rel} is not committed"
        return True, f"{rel} committed at {out}"
    except Exception as e:
        return False, f"could not check git: {type(e).__name__}: {e}"
