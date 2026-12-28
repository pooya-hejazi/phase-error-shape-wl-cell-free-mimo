# Adaptive Widely Linear Channel Prediction Across Blocks With Pilot Reuse and Phase Errors

## Reproduce the reported comparisons

Run the following commands in this directory (`tsp/stage18`) with Python 3.12 and assertions enabled. Keep the original file contents and line endings intact. We used Python 3.12.14 and NumPy 2.3.5.

```sh
python -m pip install numpy==2.3.5
python -B portable.py
```

With NumPy installed, replay needs no network, hardware access or additional package. It runs with one numerical library thread. Use a writable temporary directory. The script checks the sealed primary experiment, tests the predictors against direct solves, recomputes paired statistics from the two diagnostic CSV files, reads the saved kernel timing sample and replays the separate 32-layout experiment twice, including a scalar implementation of the scheduling and score calculation. It stops on the first failed check. It never acquires new timings.

| Paper location | Evidence and scope |
| --- | --- |
| Sections X and XI-C, Table II, Fig. 9 | `sealed17/` contains the exact earlier experiment, its protocols, original code and 112 sets of observations. Its historical reference to Section XI-J corresponds to Section XI-C here. Only the 96 disturbed layouts enter the two adjusted comparisons. The other 16 are controls. |
| Section XI-D, supplementary Tables III and IV | `code/ablation18.py` refits desired and interfering CL and WL predictors. The recorded delivery and update indicators stay fixed within each receiver. The 0.18899 bit/s/Hz difference is a post-hoc sum-score contrast. |
| Section XI-E, supplementary Table V | `code/ranks18.py` changes the number and age of forecasts on the same recorded opportunities. The ordering has no timing implication. `code/cost18.py` summarizes a separate sample of kernel times stored in `results/kernels18.npz`. |
| Supplementary Table VI | `holdout18.md`, `audit/design18.json` and `audit/capture18.json` document the locally fixed plan and input hashes. `code/holdout18.py verify` and `audit/verify_holdout.py` use the 32 fresh layouts in `holdout/`. Only rank three versus rank one on separate uploads is primary here. The interval includes zero. |

The score is summed over 40 users and accounts for 10 pilot symbols in 200, setup and missed deadlines. TCP timings were obtained on one host. The intersite forwarding term is modeled. Two uploads were recorded consecutively on a shared connection. The analysis treats chronological batch means as approximately independent. The comparisons use neither a common pool of layouts across experiments nor optional stopping.

## Recompute the offline diagnostics from the channel generator

The short replay above verifies the saved diagnostic rows. Recreating them from every pilot history takes considerably longer. Use these commands for full reconstruction. The last argument selects the number of workers, between 1 and 16. Two is a conservative starting point.

```sh
python -B code/reconstruct.py 2
python -B code/ablation18.py 2
python -B code/ranks18.py 2
python -B audit/paired18.py
```

The first command checks all three original score series before any CL or rank comparison. The next two compare the newly simulated rows and summaries with the supplied CSV and JSON files in `results/`. Keep the saved files present. The protocol is in `protocol18.md`. A timing capture is machine-specific. Replaying a recording and measuring a new machine answer different questions.

## Code and data

The directory is self-contained. The 494 files under `sealed17/` match [the archived rank-one experiment](../stage17/) byte for byte. They are kept next to the diagnostics so the original input hashes and relative paths can be checked in a standalone copy. The two local lock files describe the later 32-layout test. The complete results are in [results](results/).

For Section XI-B, use the separate [timed error correction study](../stage16/). Its measurements are excluded from both the rank-one and rank-three tests. To regenerate Fig. 9 on Windows with ReportLab and Times New Roman installed, run `python -B audit/contrasts18.py`. The manuscript, its artwork and the submission files are distributed separately.
