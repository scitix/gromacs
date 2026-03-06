# Solvated Protein

[← Back to Overview](../overview.md) · [Main Documentation](../../README.md)

---

## System Description

| Property | Typical value |
|---|---|
| Protein | Any single-chain protein (PDB or AlphaFold2 structure) |
| Force field | AMBER14SB (or CHARMM27, OPLS-AA) |
| Water model | TIP3P |
| Solvation | Cubic box, 0.9 nm edge distance |
| Neutralisation | Counter-ions (Na⁺ / Cl⁻) via `gmx genion` |
| Total atoms | Thousands to tens of thousands |

This is the most complex workflow, closely following the automated `pipeline.sh` script. The key additional stages compared to small-molecule systems are: force-field assignment for a protein, solvation, ion addition, and optional NVT/NPT equilibration with the classical force field.

---

## Prerequisites

- GROMACS (single-precision, CUDA, compiled with `-extforcegpu` support)
- Python environment with `parmed` (`pip install parmed`)
- `gen_zero_top3.py` (in `MolFM/gromacs_interface/tools/`)
- Force field directory (e.g., `amber14sb.ff`) — copy it into the working directory to avoid permission issues
- An MLFF Python wrapper (e.g., `e2former_wrapper.py`)
- Input protein structure (`.pdb`)

---

## Step-by-Step Workflow

### Step 0 — Prepare Working Directory

```bash
mkdir -p my_protein_run && cd my_protein_run

# Copy force field locally (avoids GROMACS path resolution issues)
cp -r /path/to/amber14sb.ff ./
```

The MDP files from this directory ([em.mdp](em.mdp), [nvt_eq.mdp](nvt_eq.mdp), [npt_eq.mdp](npt_eq.mdp), [nnff_prod.mdp](nnff_prod.mdp)) should also be placed here.

### Step 1 — Force Field Assignment

```bash
gmx pdb2gmx -f protein.pdb -o protein_processed.gro -p topol.top \
            -ff amber14sb -water tip3p -ignh
```

| Flag | Purpose |
|---|---|
| `-ff amber14sb` | AMBER14SB force field |
| `-water tip3p` | TIP3P water model |
| `-ignh` | Ignore hydrogen atoms in input PDB and regenerate them |

This creates:
- `protein_processed.gro` — processed coordinates
- `topol.top` — topology (with `#include` directives)
- `posre.itp` — position restraint file (for NVT equilibration)

### Step 2 — Box Setup & Solvation

```bash
# Create cubic box with 0.9 nm edge distance, center protein
gmx editconf -f protein_processed.gro -o box.gro -c -d 0.9

# Fill box with water
gmx solvate -cp box.gro -cs spc216.gro -o solvated.gro -p topol.top
```

### Step 3 — Add Counter-Ions (Neutralise)

```bash
# Generate temporary TPR for genion
gmx grompp -f em.mdp -c solvated.gro -p topol.top -o ions.tpr -maxwarn 1

# Replace water molecules with ions to neutralise the system
echo "SOL" | gmx genion -s ions.tpr -o solv_ions.gro -p topol.top \
                         -pname NA -nname CL -neutral
```

### Step 4 — Energy Minimisation (Classical)

```bash
gmx grompp -f em.mdp -c solv_ions.gro -p topol.top -o em.tpr
gmx mdrun -deffnm em -nt 4
```

### Step 5 — NVT Equilibration (Optional)

Position-restrained NVT heating to target temperature:

```bash
gmx grompp -f nvt_eq.mdp -c em.gro -r em.gro -p topol.top -o nvt.tpr
gmx mdrun -deffnm nvt -nt 4
```

Uses [nvt_eq.mdp](nvt_eq.mdp) with `define = -DPOSRES` for heavy-atom restraints.

> **Note:** This step is **optional** for MLFF production. The classical NVT/NPT equilibration produces a more physically reasonable starting configuration, but it is not strictly required. In `pipeline.sh`, these steps are commented out.

### Step 6 — NPT Equilibration (Optional)

Density equilibration under constant pressure:

```bash
gmx grompp -f npt_eq.mdp -c nvt.gro -r nvt.gro -t nvt.cpt -p topol.top \
           -o npt.tpr -maxwarn 1
gmx mdrun -deffnm npt -nt 4

# Check final density
echo "Density" | gmx energy -f npt.edr -o density.xvg
tail -n 1 density.xvg | awk '{print "Final Density: " $2 " kg/m^3"}'
```

Uses [npt_eq.mdp](npt_eq.mdp) with C-rescale barostat.

### Step 7 — Flatten & Zero Topology

```bash
# Choose the last equilibrated structure as starting point
# (em.gro if skipping NVT/NPT, npt.gro if fully equilibrated)
LAST_GRO=em.gro

# Flatten all #include directives
gmx grompp -f nnff_prod.mdp -c $LAST_GRO -p topol.top \
           -pp processed.top -o temp.tpr
rm temp.tpr

# Zero all classical parameters
python gen_zero_top3.py -i processed.top -o zero_topol.top
```

### Step 8 — Generate MLFF Production TPR

```bash
gmx grompp -f nnff_prod.mdp -c $LAST_GRO -p zero_topol.top -o nnff_run.tpr
```

### Step 9 — Run MLFF Simulation

```bash
# Convert .gro → .pdb (REQUIRED: ASE cannot parse atom types from .gro)
gmx editconf -f $LAST_GRO -o system.pdb

# Use a random port to avoid conflicts in batch environments
RANDOM_PORT=$((1000 + RANDOM % 11001))
echo "Using port: $RANDOM_PORT"

python e2former_wrapper.py \
    --tpr nnff_run.tpr \
    --geom system.pdb \
    --port $RANDOM_PORT \
    --device-id 0
```

> **⚠ Always use `.pdb` for `--geom`.** ASE cannot reliably determine atomic numbers from `.gro` files. The wrapper's `check_atomic_numbers()` compares GROMACS topology atom types against ASE-parsed types and will abort on mismatch.

---

## Automated Pipeline

The full workflow above is automated in `pipeline.sh`:

```bash
bash pipeline.sh ./my_protein_run ./data/protein.pdb
```

This script:
1. Creates the working directory
2. Writes all MDP files inline
3. Runs Steps 1–4 and 7–9 automatically
4. NVT/NPT (Steps 5–6) are commented out but available
5. Generates a random port and launches the wrapper

---

## Post-Processing

### Trajectory Visualisation

```bash
# Use classical TPR for correct PBC handling
echo 0 | gmx trjconv -f traj.trr -s em.tpr -o output.pdb -pbc mol

# Remove translation and rotation (for structural comparison / RMSD)
echo 0 | gmx trjconv -f traj.trr -s em.tpr -o fitted.pdb -fit rot+trans
```

> **Why `em.tpr` (classical)?** The zero topology has all bond parameters zeroed. GROMACS needs bond connectivity to determine which atoms form molecules for `-pbc mol`. Using the classical TPR preserves this information and avoids stretched-bond artefacts in the visualisation. (This may be solved by using parmed to generate a zero topol instead of hand-written one.)

### Energy

```bash
# MLFF energy
echo "COM Pull En." | gmx energy -f ener.edr -o external_energy.xvg

# General energy
gmx energy -f ener.edr -o potential.xvg
```

### Structure Analysis

```bash
# Convert .gro → .pdb
gmx editconf -f em.gro -o em.pdb
```

### TM-score Analysis

For protein simulations, **TM-score** quantifies how well the simulated structure preserves the native fold. The helper script `tmscore_calc.py` (in `MolFM/gromacs_interface/tools/`) automates the full workflow: splitting a multi-frame PDB trajectory, computing TM-score and GDT-TS against a reference structure in parallel, and producing a publication-quality time-series plot.

#### Prerequisites

- **TMscore executable** — a compiled binary of the [Zhang lab TM-score program](https://zhanggroup.org/TM-score/). Pre-built at `MolFM/gromacs_interface/tools/TMscore`.
- **Reference PDB** — the experimental or canonical native structure to compare against.
- **Initial PDB** — the starting structure before simulation (e.g., AlphaFold2 prediction), used as a baseline in the plot.
- **Fitted trajectory PDB** — a multi-frame PDB with translation/rotation removed (produced by `gmx trjconv -fit rot+trans`).
- Python packages: `matplotlib`

#### Step 1 — Prepare the Fitted Trajectory

```bash
# Remove overall translation and rotation, output multi-frame PDB
echo 0 | gmx trjconv -f traj.trr -s em.tpr -o fitted.pdb -fit rot+trans
```

> Use the **classical** TPR (`em.tpr`) for `-fit rot+trans` so GROMACS can determine molecular connectivity.

#### Step 2 — Run TM-score Analysis

```bash
python tmscore_calc.py \
    --tmscore /path/to/TMscore \
    --multiframe fitted.pdb \
    --reference native.pdb \
    --initial initial_prediction.pdb \
    --csv structure_scores_detailed.csv \
    --plot structure_scores_detailed_plot.pdf \
    --max-workers 64
```

| Flag | Default | Description |
|---|---|---|
| `--tmscore` | `tools/TMscore` | Path to TMscore executable |
| `--multiframe` | `fitted.pdb` | Multi-frame trajectory PDB |
| `--reference` | `tools/T1123-D1.pdb` | Native structure for comparison |
| `--initial` | `tools/T1123TS270_1-D1_AF2_pqr.pdb` | Initial structure (baseline) |
| `--temp-dir` | `split_frames_temp/` | Temporary directory for split frames |
| `--csv` | `structure_scores_detailed.csv` | Output CSV |
| `--plot` | `structure_scores_detailed_plot.pdf` | Output plot (PDF + PNG) |
| `--max-workers` | `64` | Parallel workers for frame processing |

#### Output

1. **CSV file** (`structure_scores_detailed.csv`):
   ```
   # Initial Scores: TM=0.xxxx, TS=0.xxxx, d<1=0.xxxx, d<2=0.xxxx
   Frame,Time(ps),TM-score,GDT-TS,GDT-HA,TS_d<1,TS_d<2
   0,0.0,0.8523,0.7231,0.5412,0.3210,0.5890
   ...
   ```

2. **Plot** (`structure_scores_detailed_plot.pdf` + `.png`):
   - TM-score and GDT-TS time series
   - Dashed horizontal lines for the initial structure's baseline scores
   - Publication-quality styling (large fonts, 600 dpi)

#### Interpretation

| Metric | Range | Meaning |
|---|---|---|
| **TM-score** | 0–1 | structure similarity of the simulated protein with the native structure, the higher the better |
| **GDT-TS** | 0–1 | Global distance test; higher = more Cα atoms within distance cutoffs |
| **GDT-HA** | 0–1 | High-accuracy variant of GDT (stricter distance cutoffs) |
| **d<1, d<2** | 0–1 | Fraction of Cα atoms within 1 Å, 2 Å of native positions |

A stable or increasing TM-score over the simulation indicates the MLFF maintains or improves the protein fold. A decreasing TM-score suggests the structure is drifting from the native conformation.

---

## MDP Files in This Directory

| File | Purpose | Key Parameters |
|---|---|---|
| [em.mdp](em.mdp) | Energy minimisation (classical) | `integrator=steep`, `emtol=1000`, PME |
| [nvt_eq.mdp](nvt_eq.mdp) | NVT equilibration (classical, optional) | `dt=0.002`, 100 ps, position restraints, V-rescale |
| [npt_eq.mdp](npt_eq.mdp) | NPT equilibration (classical, optional) | `dt=0.002`, 100 ps, C-rescale barostat |
| [nnff_prod.mdp](nnff_prod.mdp) | MLFF production run | `dt=0.002`, `constraints=h-bonds`, LINCS, Cut-off |

> **Note:** The protein NNFF MDP uses `dt = 0.002` with `constraints = h-bonds` (LINCS), unlike the water/NaCl systems which use `dt = 0.0005` with no constraints. This is because `gen_zero_top3.py` preserves SETTLE constraints for water and LINCS for H-bonds, allowing larger timesteps.

---

## Reference

This tutorial is based on:
- `pipeline.sh` in `MolFM/gromacs_interface/tools/`
- `test_af2gen1_multi_*` test systems in `MolFM/gromacs_interface/`
- AMBER14SB force field with TIP3P water

---

[← Back to Overview](../overview.md) · [Previous: NaCl Solution](../nacl-solution/)
