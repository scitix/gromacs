# Application Workflow Overview

[← Back to Main Documentation](../README.md)

---

This guide describes the **universal pipeline** for running GROMACS with an external ML force field (MLFF) via the GPU communication interface, and common **post-processing** recipes. For system-specific step-by-step tutorials, see:

| System | Guide | Atoms | Complexity |
|---|---|---|---|
| Pure water box | [water-box/](water-box/) | 648 (216 H₂O) | ★☆☆ Simplest |
| NaCl aqueous solution | [nacl-solution/](nacl-solution/) | 1512 (500 H₂O + 6 NaCl) | ★★☆ Ions |
| Solvated protein | [protein/](protein/) | ~27 000+ | ★★★ Full pipeline |

---

## Universal Pipeline

Every MLFF simulation follows **five stages**:

```
┌─────────────────────────────────────────────────────────────────────┐
│  Stage 1          Stage 2           Stage 3       Stage 4   Stage 5│
│                                                                     │
│  Structure  ──►  Classical   ──►  Energy    ──►  Zero   ──► MLFF   │
│  Preparation     Topology        Minimisation    Topology   Production│
│                  (flatten)                       (gen_zero_top3)     │
└─────────────────────────────────────────────────────────────────────┘
```

### Stage 1 — Structure Preparation

Obtain or build an initial coordinate file (`.gro` or `.pdb`):

| System type | Typical approach |
|---|---|
| Pure water | GROMACS built-in `spc216.gro` or `gmx solvate` |
| Ionic solution | `gmx solvate` + `gmx genion`, or [packmol](http://m3g.iqm.unicamp.br/packmol/) |
| Protein | PDB Bank / AlphaFold2-generated structure |

### Stage 2 — Classical Topology (Flattened)

Assign a classical force field to generate topology, then **flatten all `#include` directives** into a single self-contained `.top` file. This is critical because `gen_zero_top3.py` (ParmEd-based) cannot resolve GROMACS `#include` paths.

```bash
# 1. Assign force field (generates topol.top with #include directives)
gmx pdb2gmx -f input.pdb -o processed.gro -p topol.top \
            -ff <forcefield> -water <watermodel> -ignh

# 2. Flatten #include → single file
#    (the -pp flag writes a pre-processed topology; -o is discarded)
gmx grompp -f em.mdp -c processed.gro -p topol.top \
           -pp processed.top -o temp.tpr
rm temp.tpr
```

> **Important:** Always flatten before zeroing. The `topol.top` produced by `pdb2gmx` contains `#include "./amber14sb.ff/forcefield.itp"` etc. — ParmEd cannot parse these.

### Stage 3 — Energy Minimisation (Classical Force Field)

Run steepest-descent energy minimisation with the **classical** (non-zeroed) topology to relieve steric clashes:

```bash
gmx grompp -f em.mdp -c processed.gro -p topol.top -o em.tpr
gmx mdrun -deffnm em -nt 4
```

The resulting `em.gro` is the starting configuration for the MLFF simulation.

> For proteins, optional NVT/NPT equilibration with the classical force field may be performed between EM and zeroing. See [protein/](protein/).

### Stage 4 — Zero Topology

Zero all classical force-field parameters so that GROMACS internal forces are nil:

```bash
pip install parmed   # one-time dependency

python gen_zero_top3.py -i processed.top -o zero_topol.top
```

| Parameter | Action |
|---|---|
| Bond force constants | `k` → 0 (equilibrium length preserved) |
| Angle force constants | `k` → 0 (equilibrium angle preserved) |
| Dihedrals / RB torsions | Completely removed |
| Charges | All → 0 |
| LJ ε (van der Waals) | All → 0 |
| SETTLE (rigid water) | **Preserved** |

### Stage 5 — MLFF Production

```bash
# Generate production TPR with zero topology
gmx grompp -f nnff_prod.mdp -c em.gro -p zero_topol.top -o nnff_run.tpr

# Convert .gro → .pdb (ASE cannot reliably read atom types from .gro)
gmx editconf -f em.gro -o em.pdb

# Launch via Python wrapper (GROMACS starts as subprocess)
python wrapper.py --tpr nnff_run.tpr --geom em.pdb --port <port> --device-id 0
```

The Python wrapper internally runs:
```bash
gmx mdrun -s nnff_run.tpr -ntmpi 1 -ntomp 1 -gpu_id 0 -update gpu \
          -extforcegpu -extport <port> -v
```

---

## MDP Parameter Choices

The NNFF production MDP differs from a classical MD setup in several key ways:

| Parameter | NNFF value | Reason |
|---|---|---|
| `coulombtype` | `Cut-off` | All charges are zeroed; PME is unnecessary overhead |
| `rcoulomb`, `rvdw` | system-dependent | Only affects neighbour-list build, not forces (all LJ/Coulomb = 0) |
| `pcoupl` | `no` (mandatory) | Pressure coupling meaningless with zero internal forces |
| `tcoupl` | `V-rescale` | Thermostat still needed for NVT ensemble |
| `constraints` | system-dependent | See below |

### Timestep and Constraints

| System | `dt` | `constraints` | Rationale |
|---|---|---|---|
| Water (no SETTLE) | 0.0005 ps | `none` | Fully flexible water, small timestep required |
| Protein | 0.002 ps | `h-bonds` + LINCS | Standard for biomolecular systems with H-bond constraints |

> **Note:** If `gen_zero_top3.py` is used, SETTLE is **preserved** by default. The original `water216` test system used a hand-written topology (`sol_nil.itp`) with no constraints at all, requiring `dt = 0.0005`. For new simulations, the `gen_zero_top3.py` approach (SETTLE preserved) with a larger timestep is recommended.

---

## Post-Processing & Analysis

### Trajectory Visualisation

Use `gmx trjconv` with the **classical** `.tpr` (not the zero-topology one) for proper PBC handling and molecule wrapping:

```bash
# Make molecules whole (prevents bond "stretching" across box boundaries)
echo 0 | gmx trjconv -f traj.trr -s classical.tpr -o output.pdb -pbc mol

# Remove translation and rotation (for structural comparison)
echo 0 | gmx trjconv -f traj.trr -s classical.tpr -o fitted.pdb -fit rot+trans
```

> **Why the classical TPR?** The zero topology has all bond/angle parameters zeroed, so GROMACS cannot determine molecular connectivity for PBC reconstruction. Using the classical TPR preserves bond information, producing clean visualisations without "拉丝" (stretched bonds across periodic boundaries).

### Radial Distribution Function (RDF)

```bash
# O–O RDF for water structure validation
gmx rdf -f traj.trr -s test.tpr -ref 'name OW' -sel 'name OW' -o rdf_OO.xvg

# Multiple RDF pairs for ionic solutions
gmx rdf -f traj.trr -s test.tpr -ref 'name NA' -sel 'name OW' -o rdf_NA_OW.xvg
gmx rdf -f traj.trr -s test.tpr -ref 'name NA' -sel 'name CL' -o rdf_NA_CL.xvg
```

### Energy Extraction

The external MLFF energy is stored in the `F_COM_PULL` slot:

```bash
echo "COM Pull En." | gmx energy -f ener.edr -o external_energy.xvg
```

For general energy analysis:

```bash
gmx energy -f ener.edr -o potential.xvg
```

### Format Conversion

```bash
# .gro → .pdb (for visualisation tools that prefer PDB)
gmx editconf -f em.gro -o em.pdb
```

### Plotting RDF (Python)

A helper script `plot_gmxrdf.py` is available in `MolFM/gromacs_interface/tools/`:

```bash
python plot_gmxrdf.py rdf_OO.xvg
```

---

## Tips & Common Pitfalls

1. **Always flatten before zeroing.** `gen_zero_top3.py` uses ParmEd, which cannot resolve GROMACS `#include` directives.

2. **Keep the classical TPR.** You need it for `trjconv -pbc mol` and `trjconv -fit rot+trans`. Without it, trajectory visualisation will show broken molecules.

3. **Always pass `.pdb` (not `.gro`) to `--geom`.** ASE cannot reliably determine atomic numbers from `.gro` files — it often misidentifies atom types (e.g., reading "CL" as carbon instead of chlorine). The Python wrapper runs `check_atomic_numbers()` at startup and will abort on a mismatch. Always convert first:
   ```bash
   gmx editconf -f em.gro -o em.pdb
   python wrapper.py --tpr nnff_run.tpr --geom em.pdb ...
   ```

4. **Match `--geom` and `.tpr` atom ordering.** The Python wrapper checks atomic numbers from the geometry file against those in the topology. If they mismatch (e.g., different atom ordering), the simulation will abort.

5. **Use a random port for batch jobs.** When running multiple simulations on the same node, avoid port collisions:
   ```bash
   RANDOM_PORT=$((1000 + RANDOM % 11001))
   python wrapper.py --tpr nnff_run.tpr --geom em.gro --port $RANDOM_PORT
   ```

6. **Force field choice for Stage 2 doesn't affect MLFF results.** The classical force field is only used for: (a) atom type assignment (atomic numbers), (b) initial energy minimisation, and (c) connectivity information for `trjconv`. The actual production forces come entirely from the ML model.

7. **Coordinate file for `--geom`.** Convert the energy-minimised `.gro` to `.pdb` and use the `.pdb`:
   ```bash
   gmx editconf -f em.gro -o em.pdb
   ```
   This ensures atom ordering matches the processed topology, and ASE can correctly identify atomic numbers from the PDB element column.

---

## System-Specific Guides

| System | Directory | Description |
|---|---|---|
| [Pure Water Box](water-box/) | `application/water-box/` | 216 SPC water molecules. Simplest tutorial. |
| [NaCl Aqueous Solution](nacl-solution/) | `application/nacl-solution/` | 500 H₂O + 6 NaCl. Ion handling and multi-pair RDF. |
| [Solvated Protein](protein/) | `application/protein/` | Full pipeline from PDB to MLFF, based on `pipeline.sh`. |

---

[← Back to Main Documentation](../README.md)
