"""CPU tests for structure checks, geometry, ranking, and command construction."""

import math
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib import geometry as G
from lib import power as P
from lib import selection as S
from lib import structure as St
from lib import adapters as A
from lib import config as C

REPO = Path(__file__).resolve().parents[2]


def ca_line(i, chain, resi, xyz, resn="ALA"):
    return (f"ATOM  {i:>5}  CA  {resn} {chain}{resi:>4}    "
            f"{xyz[0]:>8.3f}{xyz[1]:>8.3f}{xyz[2]:>8.3f}  1.00  0.00           C")


def ideal_helix(n, origin=(0, 0, 0), direction=1, radius=2.3, rise=1.5, turn=100.0):
    """CA trace of an ideal alpha-helix: ~5.0 A i->i+3, ~6.2 A i->i+4."""
    pts = []
    for i in range(n):
        a = math.radians(turn * i)
        pts.append((origin[0] + radius * math.cos(a),
                    origin[1] + radius * math.sin(a),
                    origin[2] + direction * rise * i))
    return pts


def write_pdb(path, chains):
    """chains: {chain_id: [(resi, xyz, resn), ...]}"""
    lines, n = [], 1
    for ch, residues in chains.items():
        for resi, xyz, resn in residues:
            lines.append(ca_line(n, ch, resi, xyz, resn))
            n += 1
    Path(path).write_text("\n".join(lines) + "\nEND\n")
    return Path(path)


def single_helix_complex(tmp, n_binder=60):
    binder = ideal_helix(n_binder, origin=(0, 0, 0))
    target = ideal_helix(150, origin=(25, 0, -40))
    return write_pdb(Path(tmp) / "single_helix.pdb", {
        "A": [(i + 1, p, "ALA") for i, p in enumerate(target)],
        "B": [(i + 1, p, "ALA") for i, p in enumerate(binder)],
    })


def bundle_complex(tmp, per_helix=19):
    pts = []
    for k in range(3):
        d = 1 if k % 2 == 0 else -1
        z0 = 0 if d == 1 else per_helix * 1.5
        pts += ideal_helix(per_helix, origin=(10.0 * k, 4.0 * (k % 2), z0), direction=d)
    target = ideal_helix(150, origin=(25, 0, -40))
    return write_pdb(Path(tmp) / "bundle.pdb", {
        "A": [(i + 1, p, "ALA") for i, p in enumerate(target)],
        "B": [(i + 1, p, "ALA") for i, p in enumerate(pts)],
    })


def test_ideal_helix_distances():
    """The helix_flags windows must actually accept an ideal helix."""
    p = ideal_helix(20)
    d3 = [math.dist(p[i], p[i + 3]) for i in range(len(p) - 3)]
    d4 = [math.dist(p[i], p[i + 4]) for i in range(len(p) - 4)]
    assert 4.6 < min(d3) and max(d3) < 5.8, f"i->i+3 {min(d3):.2f}-{max(d3):.2f}"
    assert 5.6 < min(d4) and max(d4) < 6.8, f"i->i+4 {min(d4):.2f}-{max(d4):.2f}"
    assert all(G.helix_flags(p)[:-4])


def test_single_helix_reads_as_one_extended_segment():
    with tempfile.TemporaryDirectory() as tmp:
        m = G.analyze_backbone(str(single_helix_complex(tmp)), 55, 85)
    assert m is not None
    assert m.segments == 1, m.segments
    assert m.ete_ratio > 0.8, m.ete_ratio          # rod
    assert m.helix_frac > 0.9, m.helix_frac
    assert m.rg_ratio > 1.8, m.rg_ratio            # far from globular


def test_bundle_reads_as_compact_and_multi_segment():
    with tempfile.TemporaryDirectory() as tmp:
        m = G.analyze_backbone(str(bundle_complex(tmp)), 55, 85)
    assert m is not None
    assert m.segments >= 3, m.segments
    assert m.ete_ratio < 0.5, m.ete_ratio          # folded back on itself
    assert m.rg_ratio < 1.3, m.rg_ratio


def test_helix_fraction_does_not_separate_them():
    with tempfile.TemporaryDirectory() as tmp:
        h = G.analyze_backbone(str(single_helix_complex(tmp)), 55, 85)
        b = G.analyze_backbone(str(bundle_complex(tmp)), 55, 85)
    assert abs(h.helix_frac - b.helix_frac) < 0.25, (h.helix_frac, b.helix_frac)
    assert h.ete_ratio - b.ete_ratio > 0.4, (h.ete_ratio, b.ete_ratio)


def test_binder_found_by_length_not_chain_letter():
    """RFdiffusion relabels output chains; selecting by letter fails silently."""
    with tempfile.TemporaryDirectory() as tmp:
        binder = ideal_helix(60)
        target = ideal_helix(150, origin=(25, 0, -40))
        # binder deliberately written as chain A, target as chain B
        p = write_pdb(Path(tmp) / "swapped.pdb", {
            "A": [(i + 1, q, "ALA") for i, q in enumerate(binder)],
            "B": [(i + 1, q, "ALA") for i, q in enumerate(target)],
        })
        m = G.analyze_backbone(str(p), 55, 85)
    assert m.binder_chain == "A" and m.n == 60


def test_ambiguous_binder_returns_none():
    """Two chains in the window must stop the pipeline, not be guessed at."""
    with tempfile.TemporaryDirectory() as tmp:
        p = write_pdb(Path(tmp) / "ambig.pdb", {
            "A": [(i + 1, q, "ALA") for i, q in enumerate(ideal_helix(60))],
            "B": [(i + 1, q, "ALA") for i, q in enumerate(ideal_helix(70))],
        })
        assert G.analyze_backbone(str(p), 55, 85) is None


def test_entropy_and_top2_catch_both_degeneracy_tails():
    poly_ala = "A" * 50 + "QRTWLKDE"
    poly_chg = "SEEERREAERREEERRREREEEEERRKRAKEEAEEEEKKREEEEREEREKRERELEKKRKEL"
    natural = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKR"
    for s in (poly_ala, poly_chg):
        assert G.shannon_entropy(s) < 3.0
        assert G.top2_fraction(s) > 0.45
    assert G.shannon_entropy(natural) > 3.5
    assert G.top2_fraction(natural) < 0.30


def test_census_flags_overlaid_copies_and_identity_conflicts():
    """Detect duplicate coordinates and conflicting residue identities."""
    with tempfile.TemporaryDirectory() as tmp:
        h = ideal_helix(10)
        res_a = [(i + 1, p, "ALA") for i, p in enumerate(h)]
        contaminated = write_pdb(Path(tmp) / "bad.pdb", {
            "A": res_a + res_a,                                    # overlaid copy
            "B": [(i + 1, p, "LEU" if i == 4 else "ALA")           # conflict at 5
                  for i, p in enumerate(h)],
        })
        c = St.census(contaminated)
    probs = " ".join(c.problems)
    assert "overlaid" in probs or "duplicated" in probs, c.report()
    assert "share coordinates" in probs, c.report()
    assert any("residue 5" in p for p in c.problems), c.report()


def test_census_passes_a_clean_file_and_finds_gaps():
    with tempfile.TemporaryDirectory() as tmp:
        h = ideal_helix(20)
        clean = write_pdb(Path(tmp) / "clean.pdb",
                          {"A": [(i + 6, p, "ALA") for i, p in enumerate(h)]})
        c = St.census(clean)
        assert not c.problems, c.report()
        assert (c.chains["A"].first, c.chains["A"].last) == (6, 25)

        gapped = write_pdb(Path(tmp) / "gapped.pdb",
                           {"A": [(i + 6, p, "ALA") for i, p in enumerate(h) if i != 10]})
        assert any("gap" in p for p in St.census(gapped).problems)


def test_contig_is_built_from_measured_range():
    assert St.build_contig(["A", "C"], 6, 157, 55, 85) == "[A6-157/0 C6-157/0 55-85]"
    assert St.build_contig(["A"], 1, 150, 60, 90) == "[A1-150/0 60-90]"


def test_hotspot_separation():
    with tempfile.TemporaryDirectory() as tmp:
        p = write_pdb(Path(tmp) / "t.pdb", {
            "A": [(33, (0.0, 0.0, 0.0), "ALA")],
            "C": [(86, (3.0, 0.0, 0.0), "SER"),
                  (87, (0.0, 13.0, 0.0), "TYR")],
        })
        worst, pair = St.hotspot_separation(str(p), ["A33", "C86", "C87"])
    # A33-C86 = 3.0, A33-C87 = 13.0, C86-C87 = sqrt(9+169) = 13.34 -> the widest
    assert abs(worst - 13.34) < 0.02, worst
    assert set(pair) == {"C86", "C87"}, pair


THRESHOLDS = {"i_pae": ("max", 10.0), "plddt": ("min", 0.80),
              "i_ptm": ("min", 0.50), "rmsd": ("max", 2.0)}
ORDER = [("i_pae", "asc"), ("i_ptm", "desc"), ("rmsd", "asc")]


def test_selection_reproduces_the_committed_submission():
    """Compare selected sequences when the original run files are available."""
    pooled = REPO / "results/all_designs_pooled.csv"
    committed = REPO / "results/submission_full.csv"
    if not pooled.exists():
        return
    import csv
    rows = list(csv.DictReader(open(pooled)))
    want = [r["seq"] for r in csv.DictReader(open(committed))]
    got = [r["seq"] for r in S.select(rows, ORDER, 20)]
    assert got == want, "selection diverged from the committed submission"


def test_pass_rate_counts_all_generated_not_survivors():
    rows = [{"seq": f"S{i}", "i_pae": 30.0, "plddt": 0.5, "i_ptm": 0.1, "rmsd": 20.0}
            for i in range(10)]
    rows[0].update(i_pae=5.0, plddt=0.9, i_ptm=0.6, rmsd=1.0)
    S.apply_bar(rows, THRESHOLDS)
    pr = S.pass_rate(rows)
    assert (pr.n_total, pr.n_pass) == (10, 1) and abs(pr.rate - 0.1) < 1e-9


def test_structural_floor_returns_designs_when_nothing_passes():
    rows = [{"seq": f"S{i}", "i_pae": 20.0 + i, "plddt": 0.5, "i_ptm": 0.1, "rmsd": 9.0}
            for i in range(30)]
    S.apply_bar(rows, THRESHOLDS)
    assert S.pass_rate(rows).n_pass == 0
    sel = S.select(rows, ORDER, 20)
    assert len(sel) == 20
    assert all(r["meets_prespecified_bar"] is False for r in sel)
    assert sel[0]["seq"] == "S0"


def test_submission_rejects_an_invalid_molecule_class():
    """Reject molecule classes outside the accepted list."""
    rows = [{"seq": "ACDEFGHIKLMNPQRSTVWY" * 3}]
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "s.csv"
        try:
            S.write_submission(rows, out, "minibinder", "x")
            assert False, "invalid molecule_class was accepted"
        except ValueError as e:
            assert "molecule_class" in str(e)
        S.write_submission(rows, out, "single_chain", "x")
        assert out.read_text().splitlines()[0] == "name,sequence,molecule_class"


def test_submission_rejects_bad_sequences():
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "s.csv"
        for rows, why in [
            ([{"seq": "ACDEF"}], "too short"),
            ([{"seq": "ACDEFGHIKLMNPQRSTVWYX" * 3}], "non-standard residue"),
            ([{"seq": "ACDEFGHIKLMNPQRSTVWY" * 3}] * 2, "duplicates"),
        ]:
            try:
                S.write_submission(rows, out, "single_chain", "x")
                assert False, f"accepted {why}"
            except ValueError:
                pass


def test_power_arithmetic():
    assert abs(P.rule_of_three(40) - 0.075) < 1e-9
    assert abs(P.rule_of_three(160) - 0.01875) < 1e-9
    assert abs(P.p_zero(0.001, 160) - 0.852) < 0.002   # 85% chance of a false null
    assert abs(P.p_zero(0.01, 160) - 0.200) < 0.002
    assert P.n_required(0.001) == 2995
    assert P.n_required(0.01) == 299
    assert P.effective_n(40, 160) == 40                 # the backbone is the unit


def test_optional_stages_are_off_when_absent():
    cfg = C.Config(raw={"generation": {}}, path=Path("x.yaml"))
    assert cfg.stage_enabled("ensemble") is False
    assert cfg.stage_enabled("md") is False


def test_optional_stage_off_when_enabled_false():
    cfg = C.Config(raw={"generation": {}, "ensemble": {"enabled": False}},
                   path=Path("x.yaml"))
    assert cfg.stage_enabled("ensemble") is False


def test_optional_stage_on_when_enabled_true():
    cfg = C.Config(raw={"generation": {}, "md": {"enabled": True}}, path=Path("x.yaml"))
    assert cfg.stage_enabled("md") is True


def test_unknown_optional_stage_raises():
    cfg = C.Config(raw={"generation": {}}, path=Path("x.yaml"))
    try:
        cfg.stage_enabled("nope")
    except KeyError:
        return
    raise AssertionError("an unknown stage name should raise")


def test_soluble_toggle_defaults_off_and_reads_config():
    assert C.Config(raw={"generation": {}}, path=Path("x")).soluble is False
    assert C.Config(raw={"generation": {"soluble": True}}, path=Path("x")).soluble is True


def test_bioemu_command_carries_sequence_and_sample_count():
    with tempfile.TemporaryDirectory() as d:
        cmd = A.bioemu("MKVAA", Path(d) / "e", n_samples=42)
    assert "--sequence" in cmd and "MKVAA" in cmd
    assert cmd[cmd.index("--num_samples") + 1] == "42"


def test_md_command_defaults_to_implicit_solvent():
    with tempfile.TemporaryDirectory() as d:
        pdb = Path(d) / "c.pdb"; pdb.write_text("")
        cmd = A.md_equilibrate(pdb, Path(d) / "md", n_frames=7)
    assert "--explicit-solvent" not in cmd
    assert cmd[cmd.index("--frames") + 1] == "7"


def test_md_command_can_ask_for_explicit_solvent():
    with tempfile.TemporaryDirectory() as d:
        pdb = Path(d) / "c.pdb"; pdb.write_text("")
        cmd = A.md_equilibrate(pdb, Path(d) / "md", implicit_solvent=False)
    assert "--explicit-solvent" in cmd


def test_md_raises_when_its_script_is_missing():
    with tempfile.TemporaryDirectory() as d:
        pdb = Path(d) / "c.pdb"; pdb.write_text("")
        try:
            A.md_equilibrate(pdb, Path(d) / "md", script=Path(d) / "absent.py")
        except A.ToolMissing:
            return
    raise AssertionError("a missing MD script should raise ToolMissing")


if __name__ == "__main__":
    fns = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for name, fn in fns:
        try:
            fn()
            print(f"  PASS  {name}")
        except Exception as e:
            failed += 1
            print(f"  FAIL  {name}: {type(e).__name__}: {e}")
    print(f"\n{len(fns) - failed}/{len(fns)} passed")
    sys.exit(1 if failed else 0)
