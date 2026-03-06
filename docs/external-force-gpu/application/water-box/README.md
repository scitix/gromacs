# Pure Water Box (216 H₂O)

[← Back to Overview](../overview.md) · [Main Documentation](../../README.md)

---

## System Description

| Property | Value |
|---|---|
| Molecules | 216 × H₂O (SPC/E or TIP3P) |
| Atoms | 648 |
| Box | ~1.86 × 1.86 × 1.86 nm |
| Source | GROMACS built-in `spc216.gro` |

This is the simplest test system. The starting coordinates come from the GROMACS-bundled `spc216.gro` (equilibrated SPC water box).

---

## Prerequisites

- GROMACS (single-precision, CUDA, compiled with `-extforcegpu` support)
- Python environment with `parmed` (`pip install parmed`)
- `gen_zero_top3.py` (in `MolFM/gromacs_interface/tools/`)
- An MLFF Python wrapper (e.g., `e2former_wrapper.py`, `mace_wrapper.py`)

---

## Step-by-Step Workflow

### Step 1 — Obtain Starting Coordinates

```bash
# spc216.gro is bundled with GROMACS; find it:
ls $(gmx --version 2>&1 | grep "Data prefix" | awk '{print $NF}')/share/gromacs/top/spc216.gro

# Or simply reference it in gmx solvate:
cp /path/to/gromacs/share/gromacs/top/spc216.gro conf.gro
```

### Step 2 — Assign Force Field & Create Topology

```bash
gmx pdb2gmx -f conf.gro -o processed.gro -p topol.top \
            -ff oplsaa -water spce
```

> **Alternative force field choices:** `amber14sb` with `-water tip3p`, or `charmm27` with `-water tip3p`. The choice only affects energy minimisation and atom-type assignment — MLFF production forces come entirely from the neural network.

### Step 3 — Energy Minimisation (Classical)

```bash
gmx grompp -f em.mdp -c processed.gro -p topol.top -o em.tpr
gmx mdrun -deffnm em -nt 4
```

This uses the provided [em.mdp](em.mdp). Check convergence:

```bash
gmx energy -f em.edr -o potential.xvg
# Select "Potential" when prompted
```

### Step 4 — Flatten & Zero Topology

```bash
# Flatten all #include directives into one file
gmx grompp -f em.mdp -c em.gro -p topol.top \
           -pp processed.top -o temp.tpr
rm temp.tpr

# Zero all classical parameters
python gen_zero_top3.py -i processed.top -o zero_topol.top
```

> **What gen_zero_top3.py does:** Zeroes bond/angle force constants, removes dihedrals, zeroes all charges and LJ ε, but **preserves SETTLE** (rigid water O–H–H geometry).

### Step 5 — Generate MLFF Production TPR

```bash
gmx grompp -f nnff_prod.mdp -c em.gro -p zero_topol.top -o nnff_run.tpr
```

This uses the provided [nnff_prod.mdp](nnff_prod.mdp).

### Step 6 — Convert Geometry for Python Wrapper

```bash
gmx editconf -f em.gro -o em.pdb
```

> **⚠ Always use `.pdb`, not `.gro`.** ASE cannot reliably determine atomic numbers from `.gro` files (it parses atom *names* heuristically and often gets them wrong). The Python wrapper runs `check_atomic_numbers()` at startup and will abort on a mismatch. PDB files contain an explicit element column that ASE reads correctly.

### Step 7 — Run MLFF Simulation

```bash
# E2Former example
python e2former_wrapper.py \
    --tpr nnff_run.tpr \
    --geom em.pdb \
    --port 9632 \
    --device-id 0

# MACE example
python mace_wrapper.py \
    --gmx-path /path/to/gmx \
    --work-dir $(pwd) \
    --tpr nnff_run.tpr \
    --geom em.pdb \
    --port 5102 \
    --device-id 0
```

---

## Validation — O–O Radial Distribution Function

The O–O RDF is the standard structural validation for liquid water:

```bash
# Compute O–O RDF
gmx rdf -f traj.trr -s nnff_run.tpr -ref 'name OW' -sel 'name OW' -o rdf_OO.xvg

# Plot (using helper script)
python plot_gmxrdf.py rdf_OO.xvg
```

Expected: first peak at ~2.8 Å, first minimum at ~3.3 Å, second peak at ~4.5 Å.

---

## Post-Processing

```bash
# Visualise trajectory (use classical TPR for correct PBC handling!)
echo 0 | gmx trjconv -f traj.trr -s em.tpr -o output.pdb -pbc mol

# Extract external (MLFF) energy
echo "COM Pull En." | gmx energy -f ener.edr -o external_energy.xvg
```

> **Important:** Use `em.tpr` (classical topology) for `trjconv`, not `nnff_run.tpr`. The classical topology retains bond connectivity needed for `-pbc mol` to correctly wrap molecules.

---

## MDP Files in This Directory

| File | Purpose | Key Parameters |
|---|---|---|
| [em.mdp](em.mdp) | Energy minimisation (classical FF) | `integrator=steep`, `emtol=1000`, PME |
| [classical.mdp](classical.mdp) | Classical MD equilibration (optional) | `dt=0.001`, NVT, V-rescale, PME |
| [nnff_prod.mdp](nnff_prod.mdp) | MLFF production run | `dt=0.0005`, NVT, `constraints=none`, Cut-off |

---

## Reference

This tutorial is based on the `water216_test5` test system in `MolFM/gromacs_interface/water216_test5/`.

---

[← Back to Overview](../overview.md) · [Next: NaCl Solution →](../nacl-solution/)
