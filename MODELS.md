# Models

Install the tools for the stages you plan to run.

| Tool | Install | Weights | Needed |
| --- | --- | --- | --- |
| ProteinMPNN / SolubleMPNN | `git clone https://github.com/dauparas/ProteinMPNN` | included in the ProteinMPNN repo | sequence design |
| RFdiffusion | `git clone https://github.com/RosettaCommons/RFdiffusion` | download separately (see below) | backbone generation |
| dl_binder_design | `git clone https://github.com/nrbennet/dl_binder_design` | separate AlphaFold2 parameters | AlphaFold2 scoring |
| BioEmu | `pip install bioemu` | downloads on first use, then cached | `ensemble.enabled` |
| OpenMM + PDBFixer | `pip install openmm pdbfixer` | force fields ship with OpenMM | `md.enabled` |
| PROPKA | `pip install propka` | none | pKa estimates |

Clone the three Git repositories into `third_party/`. RFdiffusion distributes its checkpoints separately. From the project root, run:

```bash
cd third_party/RFdiffusion && mkdir -p models && cd models
wget http://files.ipd.uw.edu/pub/RFdiffusion/6f5902ac237024bdd0c176cb93063dc4/Base_ckpt.pt
wget http://files.ipd.uw.edu/pub/RFdiffusion/e29311f6f1bf1af907f9ef9f44b8328b/Complex_base_ckpt.pt
```

`Complex_base_ckpt.pt` is the checkpoint for binder design.

For `dl_binder_design/af2_initial_guess`, follow the instructions in the `dl_binder_design` README. It links to the AlphaFold 2 parameters (about 3.5 GB) and shows where to unpack them.

Set the paths to RFdiffusion and ProteinMPNN in your target config:

```yaml
generation:
  rfdiffusion_root: third_party/RFdiffusion
  proteinmpnn_root: third_party/ProteinMPNN
```

On Kaggle or Colab, store the weights in a Kaggle dataset or on Google Drive. Point your config at that location so you can reuse the weights across sessions.

## Notes

- **Structure repair.** Cropping a structure can leave atoms missing at the new chain ends. The MD script uses PDBFixer to repair the input before the simulation. Use `--no-fix` only for complete structures. The `--keep-missing-residues` flag leaves internal gaps unbuilt.
- **Comparing free and bound structures.** BioEmu samples the binder on its own. The MD stage saves snapshots of the binder with its target. These structures can be used for separate pKa estimates with PROPKA.
