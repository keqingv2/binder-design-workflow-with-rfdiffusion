# Binder design pipeline

RFdiffusion -> SolubleMPNN -> Alphafold2 -> BioEmu, MD

A Python workflow for protein binder design. RFdiffusion generates backbones, SolubleMPNN (toggleable between ProteinMPNN) designs sequences, and AlphaFold2 (AF2) scores the designs. Each target has its own config. BioEmu and molecular dynamics (MD) are optional, off by default.

The tests cover structure handling, analysis, and selection. For the pH switch tests, message me

Btw, BioEmu can't generate the multi-chain bound complex frames, use OpenMM MD

## Getting started

Install the Python dependency (PyYAML) and copy the target template:

```bash
pip install -r requirements.txt
cp config/_template.yaml config/mytarget.yaml
```

Fill in the config and commit it before the run so there's a record of which thresholds you chose. See [MODELS.md](MODELS.md) for the external tools and weights. The template uses SolubleMPNN, ProteinMPNN weights trained on soluble proteins. Set `generation.soluble` to `false` for ProteinMPNN weights.

```bash
python run.py --config config/mytarget.yaml prepare
python run.py --config config/mytarget.yaml plan --backbones 300 --seqs-per 4
python run.py --config config/mytarget.yaml generate --n 300 --start 0
python run.py --config config/mytarget.yaml design
python run.py --config config/mytarget.yaml analyze
```

`analyze` reads the generated backbones directly. For AF2 scoring, see [lib/adapters.py](lib/adapters.py). The `score` command prints integration instructions and exits. Once you have scored CSVs, pass the files for that target to `select`:

```bash
python run.py --config config/mytarget.yaml select --scored runs/mytarget/scored.csv
```

## Reading the results

- `prepare` checks the target structure, builds the contig from the residues present in the file, and reports whether the hotspots fall
  within the configured span. During analysis, the binder is identified by length. If two chains fit, the structure is skipped

- Include every generated design in the scored inputs so the denominator includes failures. Save the output of `plan` to see what a run
  of that size can tell you if nothing passes

- `select` ranks designs even when none pass. Check`meets_prespecified_bar` in `submission_full.csv` to see which selected designs actually met the thresholds

## Tests

```bash
python tests/test_pipeline.py
```
