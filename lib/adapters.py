"""Interfaces to the external design and simulation tools."""

from __future__ import annotations

import json
import shlex
import subprocess
from pathlib import Path


class ToolMissing(RuntimeError):
    pass


def _run(cmd, cwd=None, env=None):
    print("+", " ".join(shlex.quote(c) for c in cmd))
    r = subprocess.run(cmd, cwd=cwd, env=env, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"command failed ({r.returncode}): {' '.join(cmd)}")


def rfdiffusion(target_pdb, contig, hotspots, n_designs, out_prefix,
                rfd_root, python=None, diffuser_T=50, noise_scale=0.0,
                potentials=None, guide_scale=None, guide_decay="quadratic",
                design_startnum=0, deterministic=True):
    """Generate backbones. Advance design_startnum between batches to avoid overwriting files."""
    rfd = Path(rfd_root)
    script = rfd / "scripts" / "run_inference.py"
    if not script.exists():
        raise ToolMissing(f"RFdiffusion not found at {script}")

    cmd = [python or "python", str(script),
           f"inference.output_prefix={out_prefix}",
           f"inference.input_pdb={target_pdb}",
           f"contigmap.contigs={contig}",
           f"ppi.hotspot_res={hotspots}",
           f"inference.num_designs={int(n_designs)}",
           f"inference.design_startnum={int(design_startnum)}",
           f"diffuser.T={int(diffuser_T)}",
           f"denoiser.noise_scale_ca={noise_scale}",
           f"denoiser.noise_scale_frame={noise_scale}",
           f"inference.deterministic={bool(deterministic)}"]

    if potentials:
        cmd.append("potentials.guiding_potentials=[" +
                   ",".join(f'"{p}"' for p in potentials) + "]")
        if guide_scale is not None:
            cmd.append(f"potentials.guide_scale={guide_scale}")
        cmd.append(f"potentials.guide_decay={guide_decay}")

    _run(cmd, cwd=rfd)
    return sorted(Path(out_prefix).parent.glob(Path(out_prefix).name + "_*.pdb"))


def proteinmpnn(backbone_pdb, binder_chain, n_seqs, out_dir,
                temperature=0.1, exclude_aa="C", mpnn_root=None, python=None,
                soluble=False):
    """Design sequences for the specified binder chain while keeping the target fixed."""
    if mpnn_root is None:
        raise ToolMissing("set generation.proteinmpnn_root in the config")
    root = Path(mpnn_root)
    script = root / "protein_mpnn_run.py"
    if not script.exists():
        raise ToolMissing(f"ProteinMPNN not found at {script}")

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cmd = [python or "python", str(script),
           "--pdb_path", str(backbone_pdb),
           "--pdb_path_chains", binder_chain,
           "--out_folder", str(out),
           "--num_seq_per_target", str(int(n_seqs)),
           "--sampling_temp", str(temperature),
           "--seed", "0",
           "--batch_size", "1"]
    if exclude_aa:
        cmd += ["--omit_AAs", exclude_aa]
    if soluble:
        weights = root / "soluble_model_weights"
        if not weights.is_dir():
            raise ToolMissing(
                f"generation.soluble is set but {weights} is missing; the "
                "soluble weights ship with ProteinMPNN"
            )
        cmd += ["--use_soluble_model"]
    _run(cmd)
    return out


def af2_cofold(sequence, target_pdb, out_dir, num_recycles=3,
               initial_guess_pdb=None, model="model_1_multimer_v3", runner=None):
    """Call the supplied AF2 runner and check for plddt, i_ptm, i_pae, and rmsd in its result."""
    if runner is None:
        raise ToolMissing(
            "no AF2 runner supplied. Pass runner=<callable> returning "
            "{'plddt','i_ptm','i_pae','rmsd'}; see README.md."
        )
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    res = runner(sequence=sequence, target_pdb=str(target_pdb),
                 out_dir=str(out), num_recycles=num_recycles,
                 initial_guess_pdb=str(initial_guess_pdb) if initial_guess_pdb else None,
                 model=model)
    for k in ("plddt", "i_ptm", "i_pae", "rmsd"):
        if k not in res:
            raise RuntimeError(f"AF2 runner did not return {k!r}")
    return res


def write_run_record(path, **fields):
    """Append the supplied fields to the run log as one JSON record."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a") as f:
        f.write(json.dumps(fields, default=str) + "\n")


def bioemu(sequence, out_dir, n_samples=100, python=None, extra=None):
    """Build the BioEmu command for a single sequence."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cmd = [python or "python", "-m", "bioemu.sample",
           "--sequence", str(sequence),
           "--num_samples", str(int(n_samples)),
           "--output_dir", str(out)]
    if extra:
        cmd += list(extra)
    return cmd


def md_equilibrate(complex_pdb, out_dir, n_frames=25, ps_per_frame=20.0,
                   implicit_solvent=True, python=None, script=None):
    """Build the command that saves snapshots of the bound complex."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    s = Path(script) if script else Path(__file__).resolve().parents[1] / "steps" / "md_equil.py"
    if not s.exists():
        raise ToolMissing(f"MD script not found at {s}")
    cmd = [python or "python", str(s),
           "--pdb", str(complex_pdb),
           "--out-dir", str(out),
           "--frames", str(int(n_frames)),
           "--ps-per-frame", str(float(ps_per_frame))]
    if not implicit_solvent:
        cmd += ["--explicit-solvent"]
    return cmd
