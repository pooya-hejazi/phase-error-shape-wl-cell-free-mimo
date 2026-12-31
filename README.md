# Minimax Widely Linear Estimation and Two-Step Interference Whitening With Pilot Reuse

This TSP-only replication package is version `tsp-stage19-v1`. It includes the locked measurements for the two principal comparisons, the earlier controls, post-hoc diagnostics and all ten figure generators. The [original public inputs](https://github.com/pooya-hejazi/phase-error-shape-wl-cell-free-mimo/tree/5e746a137ec1cbbb0bdb6e85e9bc8c55883323dd/tsp) predate the added controls. The revised version is distributed locally. No archive DOI is assigned here.

## Reproduce the paper

Use 64-bit Python 3.12 in a clean virtual environment. From this directory run

```sh
python -m pip install -r requirements-tsp.txt
python -B -X utf8 verify.py
```

The verifier checks SHA-256 digests, calibration examples, all 48 locked network traces, both earlier 80-layout summaries, the 112-layout reactive and spatial comparisons, the 32-layout fresh comparison, the new budget and link replays, the per-user and compiled-kernel summaries and the ten figures. The final message begins with `PASS`. Allow several minutes. Assertions must stay enabled. After installation, the verifier uses only local data. Run `python -B figures/build.py` for figures alone. The generated vector PDFs go into `generated/`. Fonts come from ReportLab. The archived plotting sources in locked directories are retained for integrity. The current figure entry point is `figures/build.py`.

For a deeper run, `python -B -X utf8 verify.py --full` also regenerates 192 paired detector trials, the user scores and cross-AP comparison, CL/WL fits and rank comparisons. This is CPU intensive. Four workers process radio paths. The original measurements are never replaced. Network timing capture is Windows-specific and is unnecessary for either verification mode. The launchers restore the recorded logical directory name `aux` from `probes` only inside temporary directories. Preserve line endings for hash-locked files.

To time the compiled alternative on a new processor, use `python -B analysis/compiled.py --bench local-timing.npz` with a new filename. This separate experiment checks outputs against NumPy outside the timed regions. It includes one thread, one warm-up per layout and rotated kernel order. The published local timing sample is in `evidence/compiled.npz`. A new measurement will differ, and does not replace any input in a scheduled comparison.

## What to compare

Read [RESULTS_MAP_TSP.md](RESULTS_MAP_TSP.md) for the numerical checks, populations and tables. [Stage 18](stage18/README.md) contains one copy of the archived rank-one records in `stage18/sealed17`. Some historical documents retain earlier titles and numbering. The package root has the only installation requirements. The [CI definition](.github/workflows/replay.yml) describes a Windows, Linux and macOS replay after checkout. The workflow file itself is not evidence that these jobs ran.

## Scope of redistribution

The [MIT license](LICENSE) covers the original project software as described in [RIGHTS.md](RIGHTS.md). Data, fonts, the manuscript and other third-party works are outside this grant. Only aggregate cellular-access results and source pointers are included. The project includes no private credentials or third-party article PDFs.
