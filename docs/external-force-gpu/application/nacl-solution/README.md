# NaCl Aqueous Solution (1:83 ratio)

[← Back to Overview](../overview.md) · [Main Documentation](../../README.md)

---

## System Description

| Property | Value |
|---|---|
| Water molecules | 500 × H₂O |
| Sodium ions | 6 × Na⁺ |
| Chloride ions | 6 × Cl⁻ |
| Total atoms | 1512 |
| NaCl : H₂O ratio | 1 : 83 (~0.67 mol/L) |
| Box | ~2.47 × 2.47 × 2.47 nm |

This system demonstrates ion handling: additional care is needed for atom-type verification (Na = 11, Cl = 17) and topology construction with multiple molecule types.

---

## Prerequisites

Same as [water-box](../water-box/), plus:
- A method to place ions: `gmx genion` (recommended) or [packmol](http://m3g.iqm.unicamp.br/packmol/)

---

## Step-by-Step Workflow

### Step 1 — Build Water Box

```bash
# Create a cubic water box (~2.5 nm edge)
gmx solvate -cs spc216.gro -box 2.5 2.5 2.5 -o water_box.gro -p topol.top
```

Or start from a pre-existing water box and assign a force field:

```bash
gmx pdb2gmx -f water_box.gro -o processed.gro -p topol.top \
            -ff oplsaa -water spce
```

### Step 2 — Add Ions

```bash
# Generate a temporary TPR for genion
gmx grompp -f em.mdp -c processed.gro -p topol.top -o ions.tpr -maxwarn 1

# Replace water molecules with Na⁺ and Cl⁻
# -np 6 : add 6 Na⁺,  -nn 6 : add 6 Cl⁻
echo "SOL" | gmx genion -s ions.tpr -o solv_ions.gro -p topol.top \
                         -pname NA -nname CL -np 6 -nn 6
```

> **Neutral system:** For a neutral system (equal cations and anions), you can also use `-neutral` instead of specifying `-np`/`-nn`, but here we explicitly set the count for the desired concentration.

### Step 3 — Energy Minimisation (Classical)

```bash
gmx grompp -f em.mdp -c solv_ions.gro -p topol.top -o em.tpr
gmx mdrun -deffnm em -nt 4
```

Uses the provided [em.mdp](em.mdp).

### Step 4 — Flatten & Zero Topology

```bash
# Flatten
gmx grompp -f em.mdp -c em.gro -p topol.top \
           -pp processed.top -o temp.tpr
rm temp.tpr

# Zero
python gen_zero_top3.py -i processed.top -o zero_topol.top
```

### Step 5 — Generate MLFF Production TPR

```bash
gmx grompp -f nnff_prod.mdp -c em.gro -p zero_topol.top -o nnff_run.tpr
```

Uses the provided [nnff_prod.mdp](nnff_prod.mdp).

### Step 6 — Run MLFF Simulation

```bash
# Convert .gro → .pdb (REQUIRED: ASE cannot parse atom types from .gro)
gmx editconf -f em.gro -o em.pdb

# E2Former example
python e2former_wrapper.py \
    --tpr nnff_run.tpr \
    --geom em.pdb \
    --gmx-path /path/to/gmx \
    --port 234 \
    --device-id 0
```

> **⚠ Always use `.pdb` for `--geom`.** ASE reads `.gro` atom names heuristically and frequently misidentifies ion types (e.g., "CL" → carbon instead of chlorine, "NA" → sodium vs nitrogen ambiguity). PDB files have an explicit element column. The wrapper's `check_atomic_numbers()` will abort if types don't match.

---

## Atom Type Verification

For ionic solutions, it's especially important that atomic numbers match between the topology and the geometry file:

| Atom | Expected atomic number |
|---|---|
| OW (water oxygen) | 8 |
| HW (water hydrogen) | 1 |
| NA (sodium) | 11 |
| CL (chloride) | 17 |

The Python wrapper runs `check_atomic_numbers()` at startup and will abort if there's a mismatch. Common pitfalls:

- **`.gro` files are unreliable for atom types.** ASE parses `.gro` atom names heuristically: "CL" is read as carbon (C) + possible suffix, "NA" is ambiguous between sodium and nitrogen. **Always convert to `.pdb`** (`gmx editconf -f em.gro -o em.pdb`) and pass the `.pdb` to `--geom`.

- **GROMACS atom types vs atomic numbers:** Some force fields use atom type names like `opls_XXX` that may not cleanly map to atomic numbers. Verify with:
  ```bash
  gmx dump -s nnff_run.tpr 2>/dev/null | grep "atomnumber" | sort | uniq -c
  ```

- **Ion ordering:** `gmx genion` places ions at the end of the coordinate file. Ensure your geometry file reflects this order.

---

## Validation — Multi-Pair RDF Analysis

Ionic solutions require multiple RDF pairs to validate the structure:

```bash
# Water–water (bulk structure)
gmx rdf -f traj.trr -s nnff_run.tpr -ref 'name OW' -sel 'name OW' -o rdf_OW_OW.xvg

# Ion–water solvation shells
gmx rdf -f traj.trr -s nnff_run.tpr -ref 'name NA' -sel 'name OW' -o rdf_NA_OW.xvg
gmx rdf -f traj.trr -s nnff_run.tpr -ref 'name CL' -sel 'name OW' -o rdf_CL_OW.xvg

# Ion–ion correlations
gmx rdf -f traj.trr -s nnff_run.tpr -ref 'name NA' -sel 'name CL' -o rdf_NA_CL.xvg
gmx rdf -f traj.trr -s nnff_run.tpr -ref 'name NA' -sel 'name NA' -o rdf_NA_NA.xvg
gmx rdf -f traj.trr -s nnff_run.tpr -ref 'name CL' -sel 'name CL' -o rdf_CL_CL.xvg
```

---

## Post-Processing

```bash
# Visualise (use classical TPR for correct PBC!)
echo 0 | gmx trjconv -f traj.trr -s em.tpr -o output.pdb -pbc mol

# Extract MLFF energy
echo "COM Pull En." | gmx energy -f ener.edr -o external_energy.xvg
```

---

## MDP Files in This Directory

| File | Purpose | Key Parameters |
|---|---|---|
| [em.mdp](em.mdp) | Energy minimisation (classical FF) | `integrator=steep`, `emtol=1000`, PME |
| [classical.mdp](classical.mdp) | Classical MD equilibration (optional) | `dt=0.001`, NVT, V-rescale, PME |
| [nnff_prod.mdp](nnff_prod.mdp) | MLFF production run | `dt=0.0005`, NVT, `constraints=none`, Cut-off |

---

## Reference

This tutorial is based on the `nacl1to83` test systems in `MolFM/gromacs_interface/nacl1to83*/`.

---

[← Back to Overview](../overview.md) · [Previous: Water Box](../water-box/) · [Next: Protein →](../protein/)
