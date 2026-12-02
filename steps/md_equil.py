#!/usr/bin/env python
"""Run a short OpenMM simulation and save snapshots of the binder and target together."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pdb", required=True, help="binder-target complex")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--frames", type=int, default=25)
    ap.add_argument("--ps-per-frame", type=float, default=20.0)
    ap.add_argument("--temperature", type=float, default=310.0, help="kelvin")
    ap.add_argument("--explicit-solvent", action="store_true")
    ap.add_argument("--minimise-only", action="store_true",
                    help="minimise and write one frame; a smoke test, not an ensemble")
    ap.add_argument("--minimise-iters", type=int, default=500,
                    help="cap on minimiser iterations. 0 = run to convergence, "
                         "which has no time bound and can sit for many minutes "
                         "on a freshly repaired structure")
    ap.add_argument("--no-fix", action="store_true",
                    help="skip PDBFixer. Only for inputs with no gaps or missing atoms")
    ap.add_argument("--keep-missing-residues", action="store_true",
                    help="cap chain breaks instead of rebuilding absent residues. "
                         "Rebuilt loops are guesses; for pKa frames capping is safer")
    args = ap.parse_args(argv)

    try:
        from openmm import LangevinMiddleIntegrator, unit
        from openmm.app import (HBonds, Modeller, PDBFile, PDBReporter,
                                Simulation, ForceField)
    except ImportError:
        print("openmm not installed. `conda install -c conda-forge openmm` "
              "or `pip install openmm`.", file=sys.stderr)
        return 2

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    if args.no_fix:
        pdb = PDBFile(str(args.pdb))
    else:
        try:
            from pdbfixer import PDBFixer
        except ImportError:
            print("pdbfixer not installed, and a crystal-structure crop will not "
                  "build without it. `pip install pdbfixer`, or pass --no-fix if "
                  "your input is a complete model.", file=sys.stderr)
            return 2
        fixer = PDBFixer(filename=str(args.pdb))
        fixer.findMissingResidues()
        if args.keep_missing_residues:
            # Leave internal gaps out of the list of residues to rebuild.
            chains = list(fixer.topology.chains())
            for key in list(fixer.missingResidues):
                chain = chains[key[0]]
                if key[1] != 0 and key[1] != len(list(chain.residues())):
                    del fixer.missingResidues[key]
        fixer.findNonstandardResidues()
        fixer.replaceNonstandardResidues()
        fixer.removeHeterogens(keepWater=False)
        fixer.findMissingAtoms()
        fixer.addMissingAtoms()
        repaired = out / "fixed.pdb"
        with open(repaired, "w") as f:
            PDBFile.writeFile(fixer.topology, fixer.positions, f)
        print(f"repaired input -> {repaired}")
        pdb = PDBFile(str(repaired))
    if args.explicit_solvent:
        ff = ForceField("amber14-all.xml", "amber14/tip3pfb.xml")
    else:
        ff = ForceField("amber14-all.xml", "implicit/gbn2.xml")

    modeller = Modeller(pdb.topology, pdb.positions)
    modeller.addHydrogens(ff, pH=7.0)
    if args.explicit_solvent:
        modeller.addSolvent(ff, padding=1.0 * unit.nanometer, ionicStrength=0.15 * unit.molar)

    system = ff.createSystem(modeller.topology, constraints=HBonds)
    integrator = LangevinMiddleIntegrator(
        args.temperature * unit.kelvin, 1.0 / unit.picosecond, 2.0 * unit.femtoseconds)
    sim = Simulation(modeller.topology, system, integrator)
    sim.context.setPositions(modeller.positions)

    t0 = time.monotonic()
    print(f"minimising (cap {args.minimise_iters or 'none'} iterations)", flush=True)
    sim.minimizeEnergy(maxIterations=args.minimise_iters or 0)
    print(f"  minimised in {time.monotonic() - t0:.1f} s", flush=True)

    if args.minimise_only:
        with open(out / "frame_000.pdb", "w") as f:
            PDBFile.writeFile(sim.topology, sim.context.getState(getPositions=True).getPositions(), f)
        print(f"wrote {out / 'frame_000.pdb'} (minimised only)")
        return 0

    steps_per_frame = int(args.ps_per_frame * 500)  # 2 fs timestep
    print(f"equilibrating {args.temperature} K, then {args.frames} frames "
          f"every {args.ps_per_frame} ps ({steps_per_frame} steps)")
    sim.context.setVelocitiesToTemperature(args.temperature * unit.kelvin)
    t0 = time.monotonic()
    sim.step(steps_per_frame)  # discard the first interval as warm-up
    print(f"  warm-up interval took {time.monotonic() - t0:.1f} s; "
          f"{args.frames} frames will take about "
          f"{(time.monotonic() - t0) * args.frames / 60:.0f} min", flush=True)

    sim.reporters.append(PDBReporter(str(out / "traj.pdb"), steps_per_frame))
    for i in range(args.frames):
        sim.step(steps_per_frame)
        state = sim.context.getState(getPositions=True)
        with open(out / f"frame_{i:03d}.pdb", "w") as f:
            PDBFile.writeFile(sim.topology, state.getPositions(), f)
    print(f"wrote {args.frames} frames to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
