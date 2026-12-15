# Simulator

GPU explicit tau-leaping (ETL) for gene regulatory systems generated with
[dyngen](https://github.com/dynverse/dyngen). The simulator tracks pre-mRNA,
spliced mRNA and protein with six reactions per gene. CUDA integrates independent
trajectories in double precision, using cuRAND Philox streams and simultaneous
stoichiometric updates. A single-target knockout sets its transcription rate to
zero; existing RNA and protein decay through the original reactions.

## Installation

Python 3.10+, an NVIDIA GPU, and a CUDA 12 toolkit including NVRTC and cuRAND
headers are required for GPU execution. Install the package in your environment:

```bash
python -m pip install '.[cuda12]'
```

Native model construction additionally requires R, a working C++ compiler,
**dyngen 1.1.1**, **GillespieSSA2 0.3.0**, jsonlite, digest and Rcpp. The original
implementation used R 4.3.3. Install these packages in an appropriate R library;
the exporter checks the two simulation package versions because it uses their
internal reaction representation. dyngen may download its network resources on
first use. Set `network_cache` in the JSON configuration to an existing cache if
needed. The example selects the `regulatorycircuits_06_endothelial_cells`
network explicitly through `realnet`; omitting this option uses dyngen's random
network selection. The project does not install or modify R libraries automatically.

## Generate a dataset

```bash
dyngen-simulator prepare --config examples/linear.json --output models/linear

# Start with CONTROL, then run all TF knockouts when ready.
CUDA_VISIBLE_DEVICES=0 dyngen-simulator simulate \
  --model models/linear --output outputs/linear-control --conditions CONTROL

CUDA_VISIBLE_DEVICES=0 dyngen-simulator simulate \
  --model models/linear --output outputs/linear-all --conditions all
```

Use a device assigned to your job. The standalone package uses the first visible
GPU and does not allocate cluster resources. Output directories must be new.
`--batch-conditions` defaults to 4; reduce it to lower memory use.
`--wall-seconds` defaults to 14,400 and is checked between integration chunks.
Compilation and file writes are outside that time check. To pass nonstandard
CUDA header locations, repeat `--cuda-include /path/to/include`.

Configuration supports `linear`, `converging`, `cycle`, `trifurcating`,
`bifurcating`, `bifurcating_converging`, `bifurcating_loop`, and `branching`.
For `branching`, set `branches` to 2, 4, 5 or 6. The exporter creates 64 initial
ancestors, 20 housekeeping genes, and the configured number of TFs and total
genes (at most 1,024; at least `tfs + 120`). Census times must start at zero and
increase by integer multiples of `tau`; `--times` can override them at simulation
time. Branch membership follows the native dynamics and is not forced.

The `prepare` command exports reactions, rate and stoichiometry oracles, gene
roles and condition metadata. The `simulate` command checks rates against the
native oracle, performs native masked burn-in, and starts every condition from
the same burned molecular states. Burn and condition streams use separate
identities. Within a model, a condition's random stream does not depend on its
batch position or the selected subset. Streams are independent of R's RNG;
matching seeds do not reproduce native R trajectories cell by cell.

## Outputs and Python API

Each `CONTROL.npz` / `KO*.npz` contains:

| Array | Meaning |
| --- | --- |
| `states` | Float64 molecule counts, shaped `(time, 64, 3 * genes)` |
| `flags` | Segment flags, shaped `(time - 1, 64)` |
| `times`, `genes` | Census times and gene identifiers |
| `molecules` | Zero-based `(gene, 3)` pre-mRNA, mRNA and protein indices |
| `trajectory_ids`, `target_index` | Philox trajectory identities and target gene index (`-1` for CONTROL) |

Flag bit 1 records negative-state clipping. Bits 2 and 4 indicate invalid
propensities or counts and abort simulation. `initial.npz` stores the burned
states and burn flags. `manifest.json` records status, input/code/output hashes,
completed conditions and environment versions. Failed runs retain their receipt
and any already completed files. A failed or interrupted run is not a completed
dataset; there is no automatic resume.

```python
import numpy as np
from dyngen_simulator import ETL, load_model

meta, arrays = load_model("models/linear")
engine = ETL(meta, arrays)
# arrays['initial'] is the pre-burn state; use initial.npz for a burned start.
burned = np.load("outputs/linear-control/initial.npz")["states"]
states, flags = engine.simulate(burned, np.full(64, -1), [0, 1, 3], seed=0)
```

## Validation

```bash
python -m pip install '.[test]'
python -m pytest -q
python -m build
```

CPU tests check simultaneous reaction updates, molecule permutations, clipping,
burn masks and clock rejection. They do not exercise CUDA. The CUDA core was
previously run on complete four-topology datasets. Earlier paired CPU/GPU
comparisons passed engineering tolerances for linear, cycle and converging
systems; trifurcating did not meet the mean-discrepancy criterion. These results
do not establish exact distributional equivalence or validate every topology.
The standalone command wrapper requires its own end-to-end GPU validation.

Standalone packaging checks on 2026-12-15: 12 CPU tests passed; the wheel built,
installed and exposed the command; native R model export completed for the
500-gene linear example with 64 ancestors. Its arrays loaded successfully and
CPU state updates matched the compiled native stoichiometry for both normal
integration and the burn mask. No new GPU simulation was run for this upload.

The core Python integrator and CUDA kernel are copied unchanged from the
existing simulator. `SOURCE_SHA256.json` records their source hashes; the R
exporter and command wrapper adapt the implementation to an independent package.
See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for upstream attribution.
