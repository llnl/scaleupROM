# Elastic lattice paper workflow

This reproduces the results of *Accelerated Modeling of Elastic Lattice Structures using Discontinuous Galerkin DD-ROM*: four cases, the Case 2 design load cases, and the result figures. Each case script generates its configurations, samples the training snapshots, trains the basis, and runs the sweeps shown in the paper. Run them from the configured build example:

```bash
cd build/examples/linelast
./paper/case1.sh       # 2D lattice
./paper/case2.sh       # 2D frame tower
./paper/loadcases.sh   # Case 2 under design load cases, after case2.sh
./paper/case3.sh       # 3D octet truss
./paper/case4.sh       # hyperelastic octet truss cube
python3 paper/figures.py figures
```

Every point of a sweep builds the ROM, then solves and compares it with the FOM five times for the timings (set `RUNS` to change this). The logs are under `results/<sweep>/`, and a script that is stopped picks up at the first point without logs. `figures.py` reads them, writes the figures, and prints the basis size and speedup at 1% error for each basis sweep. The training samples are random, so the errors differ slightly from the paper's.

The paper's timings are from an M1 Max with 64 GB of memory. The FOM of the 6 x 30 tower, in Case 2 and the load cases, needs about 47 GB. `SCALEUPROM_MAIN` and `SCALEUPROM_UTILS` override the paths to `main` and `utils/python` if the build is not in the source tree.
