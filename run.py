#!/usr/bin/env python3
"""Run the protein binder design workflow for one target."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lib import adapters, geometry, power, selection, structure
from lib import config as cfgmod


def work_dir(cfg, args):
    d = Path(args.out or f"runs/{cfg['name']}")
    d.mkdir(parents=True, exist_ok=True)
    return d


def cmd_prepare(cfg, args):
    """Fetch, crop, census and verify the target. Build the contig from what is
    actually modelled, and check the hotspots are reachable by one binder."""
    out = work_dir(cfg, args)
    path, cen, (lo, hi) = structure.prepare_target(
        cfg.pdb_id, cfg.chains, out / "target", expect_hotspots=cfg.hotspots)

    print(cen.report())
    print()

    worst, pair = structure.hotspot_separation(path, cfg.hotspots)
    limit = cfg["hotspots"].get("max_separation_angstrom", 25)
    verdict = "OK" if worst <= limit else "TOO WIDE"
    print(f"hotspot spread: {worst:.1f} A  (widest pair {pair[0]}-{pair[1]})  "
          f"limit {limit} A  -> {verdict}")
    if worst > limit:
        print("  The widest pair exceeds the limit in the target config.")

    lo_b, hi_b = cfg.binder_range
    contig = structure.build_contig(cfg.chains, lo, hi, lo_b, hi_b)
    print(f"\nmodelled range : {lo}-{hi}")
    print(f"contig         : {contig}")
    print(f"hotspot string : [{','.join(cfg.hotspots)}]")

    (out / "prepared.json").write_text(json.dumps(
        {"target_pdb": str(path), "contig": contig, "range": [lo, hi],
         "hotspots": cfg.hotspots, "chains": cfg.chains}, indent=2))
    print(f"\nwrote {out / 'prepared.json'}")
    return 0 if worst <= limit else 1


def cmd_plan(cfg, args):
    """Estimate what pass rates a run of this size could detect."""
    n_bb = args.backbones
    n_seq = n_bb * args.seqs_per
    print(power.plan(n_bb, n_seq))
    print()
    ok, detail = cfgmod.git_committed(cfg.path)
    print(f"config committed: {'yes' if ok else 'NO'} — {detail}")
    if not ok:
        print("  Commit the config before generating, or 'pre-specified' is unverifiable.")
    return 0


def cmd_generate(cfg, args):
    out = work_dir(cfg, args)
    prep = json.loads((out / "prepared.json").read_text())
    g = cfg["generation"]

    ok, detail = cfgmod.git_committed(cfg.path)
    if not ok:
        print(f"WARNING: {detail}")
        print("  Thresholds and readout are only pre-specified if the commit predates the run.")

    paths = adapters.rfdiffusion(
        target_pdb=prep["target_pdb"], contig=prep["contig"],
        hotspots="[" + ",".join(prep["hotspots"]) + "]",
        n_designs=args.n, out_prefix=str(out / "backbones" / "design"),
        rfd_root=g["rfdiffusion_root"], diffuser_T=g["diffuser_T"],
        noise_scale=g["noise_scale"], potentials=g.get("potentials") or None,
        guide_scale=g.get("guide_scale"), guide_decay=g.get("guide_decay", "quadratic"),
        design_startnum=args.start, deterministic=g["deterministic"])

    adapters.write_run_record(out / "runlog.jsonl", stage="generate", n=args.n,
                              start=args.start, config=str(cfg.path),
                              potentials=g.get("potentials"), produced=len(paths))
    print(f"{len(paths)} backbones -> {out / 'backbones'}")
    return 0


def cmd_design(cfg, args):
    out = work_dir(cfg, args)
    g = cfg["generation"]
    lo, hi = cfg.binder_range
    made = 0
    for bb in sorted((out / "backbones").glob("*.pdb")):
        chains = geometry.ca_by_chain(bb)
        b = geometry.find_binder_chain(chains, lo, hi)
        if b is None:
            print(f"  SKIP {bb.name}: binder chain ambiguous "
                  f"({ {c: len(v) for c, v in chains.items()} })")
            continue
        adapters.proteinmpnn(bb, b, g["seqs_per_backbone"], out / "sequences",
                             temperature=g["mpnn_temperature"],
                             exclude_aa=g.get("exclude_aa", "C"),
                             mpnn_root=g["proteinmpnn_root"],
                             soluble=bool(g.get("soluble", False)))
        made += 1
    adapters.write_run_record(out / "runlog.jsonl", stage="design", backbones=made,
                              temperature=g["mpnn_temperature"],
                              soluble=bool(g.get("soluble", False)))
    print(f"designed sequences for {made} backbones")
    return 0


def cmd_score(cfg, args):
    raise SystemExit(
        "score needs an AF2 runner for your install.\n"
        "Supply one and call adapters.af2_cofold(..., runner=<callable>); see\n"
        "lib/adapters.py for the runner interface."
    )


def cmd_analyze(cfg, args):
    """Summarize backbone shape and sequence composition."""
    out = work_dir(cfg, args)
    lo, hi = cfg.binder_range
    src = Path(args.backbones) if args.backbones else out / "backbones"

    rows = []
    for p in sorted(src.glob("*.pdb")):
        m = geometry.analyze_backbone(str(p), lo, hi)
        if m is None:
            print(f"  SKIP {p.name}: binder chain ambiguous")
            continue
        rows.append(m)

    if not rows:
        print(f"no backbones analysed under {src}")
        return 1

    hdr = ["design", "binder_chain", "n", "rg", "rg_ratio", "ete_ratio",
           "helix_frac", "segments", "target_contacts"]
    print(" | ".join(h.rjust(12) for h in hdr))
    for m in rows:
        d = m.as_dict()
        print(" | ".join(str(d[h]).rjust(12) for h in hdr))

    r = cfg.get("readout", {}) or {}
    print("\n" + geometry.readout(rows, r.get("baseline"), r.get("targets")))

    with open(out / "geometry.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=hdr)
        w.writeheader()
        w.writerows(m.as_dict() for m in rows)
    print(f"\nwrote {out / 'geometry.csv'}")
    return 0


def _skip(cfg, name, what):
    print(f"{name} is off in {cfg.path.name} ({name}.enabled is false or absent).")
    print(f"  {what}")
    return 0


def cmd_ensemble(cfg, args):
    """Sample structures of each unbound binder with BioEmu."""
    if not cfg.stage_enabled("ensemble"):
        return _skip(cfg, "ensemble", "Set ensemble.enabled: true to run BioEmu.")

    e = cfg["ensemble"]
    out = work_dir(cfg, args) / "ensemble"
    rows = selection.load_pooled(args.scored)
    seqs = [r[args.seq_key] for r in rows if r.get(args.seq_key)]
    if not seqs:
        print(f"no sequences under key {args.seq_key!r} in {args.scored}")
        return 1
    if args.limit:
        seqs = seqs[:args.limit]

    for i, seq in enumerate(seqs):
        cmd = adapters.bioemu(seq, out / f"design_{i:03d}",
                              n_samples=e.get("samples", 100),
                              extra=e.get("extra_args"))
        adapters.run(cmd, dry_run=args.dry_run)
    gate = e.get("gates", {}).get("fraction_folded_min")
    print(f"sampled {len(seqs)} design(s) into {out}")
    if gate is not None:
        print(f"  Configured minimum folded fraction: {gate} (evaluate after sampling)")
    adapters.write_run_record(work_dir(cfg, args) / "runlog.jsonl", stage="ensemble",
                              designs=len(seqs), samples=e.get("samples", 100))
    return 0


def cmd_md(cfg, args):
    """Save snapshots of each binder and target together."""
    if not cfg.stage_enabled("md"):
        return _skip(cfg, "md", "Nothing to do. Without it there is no bound-state "
                                "ensemble, so pKa selectivity stays unscored.")

    m = cfg["md"]
    out = work_dir(cfg, args) / "md"
    pdbs = sorted(Path(args.complexes).glob("*.pdb"))
    if not pdbs:
        print(f"no complex PDBs under {args.complexes}")
        return 1
    if args.limit:
        pdbs = pdbs[:args.limit]

    for pdb in pdbs:
        cmd = adapters.md_equilibrate(
            pdb, out / pdb.stem,
            n_frames=m.get("frames", 25),
            ps_per_frame=m.get("ps_per_frame", 20.0),
            implicit_solvent=m.get("implicit_solvent", True),
        )
        adapters.run(cmd, dry_run=args.dry_run)
    print(f"ran MD on {len(pdbs)} complex(es) into {out}")
    print("  frames are time-correlated: thin by autocorrelation before PROPKA, "
          "do not take the first N")
    adapters.write_run_record(work_dir(cfg, args) / "runlog.jsonl", stage="md",
                              complexes=len(pdbs), frames=m.get("frames", 25),
                              implicit_solvent=m.get("implicit_solvent", True))
    return 0


def cmd_select(cfg, args):
    """Pool every run, rank by the pre-specified key, take the top n regardless."""
    out = work_dir(cfg, args)
    s = cfg["selection"]

    rows = selection.load_pooled(args.scored)
    selection.apply_bar(rows, cfg.thresholds, seq_key=args.seq_key)
    pr = selection.pass_rate(rows, seq_key=args.seq_key)

    print(f"pooled {len(args.scored)} file(s)")
    print(f"  {pr}")
    print("  Pass rate includes all rows in the scored inputs.")
    eff = power.effective_n(args.backbones or pr.n_total, pr.n_total)
    if pr.n_pass == 0:
        print(f"  zero passes bounds the true rate below {power.rule_of_three(eff):.1%} "
              f"(95%, effective n = {eff})")

    sel = selection.select(rows, cfg.order, s["n_designs"], seq_key=args.seq_key,
                           max_per_backbone=s.get("max_per_backbone"),
                           backbone_key=args.backbone_key)

    sub = selection.write_submission(
        sel, out / "submission.csv", s["molecule_class"], s["name_prefix"],
        seq_key=args.seq_key, length_range=tuple(s.get("length_range", (10, 250))))
    full = selection.write_full(sel, out / "submission_full.csv", s["name_prefix"])

    n_pass_sel = sum(1 for r in sel if r["meets_prespecified_bar"])
    print(f"\nselected {len(sel)}; {n_pass_sel} of them meet the bar")
    if n_pass_sel == 0:
        print("  No selected design met the configured thresholds.")
        print("  Every row is flagged meets_prespecified_bar = False.")
    print(f"wrote {sub}\nwrote {full}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", default=None, help="work directory (default runs/<name>)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("prepare")

    p = sub.add_parser("plan")
    p.add_argument("--backbones", type=int, required=True)
    p.add_argument("--seqs-per", type=int, default=4)

    p = sub.add_parser("generate")
    p.add_argument("--n", type=int, required=True)
    p.add_argument("--start", type=int, default=0,
                   help="design_startnum; advance between batches or they overwrite")

    sub.add_parser("design")
    sub.add_parser("score")

    p = sub.add_parser("analyze")
    p.add_argument("--backbones", default=None)

    p = sub.add_parser("ensemble")
    p.add_argument("--scored", nargs="+", required=True)
    p.add_argument("--seq-key", default="seq")
    p.add_argument("--limit", type=int, default=None, help="first N designs only")
    p.add_argument("--dry-run", action="store_true")

    p = sub.add_parser("md")
    p.add_argument("--complexes", required=True, help="directory of binder-target PDBs")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--dry-run", action="store_true")

    p = sub.add_parser("select")
    p.add_argument("--scored", nargs="+", required=True)
    p.add_argument("--seq-key", default="seq")
    p.add_argument("--backbone-key", default="pdb")
    p.add_argument("--backbones", type=int, default=None,
                   help="number of backbones, for the effective-n bound")

    args = ap.parse_args(argv)
    cfg = cfgmod.load(args.config)
    return {
        "prepare": cmd_prepare, "plan": cmd_plan, "generate": cmd_generate,
        "design": cmd_design, "score": cmd_score, "analyze": cmd_analyze,
        "ensemble": cmd_ensemble, "md": cmd_md, "select": cmd_select,
    }[args.cmd](cfg, args)


if __name__ == "__main__":
    sys.exit(main())
