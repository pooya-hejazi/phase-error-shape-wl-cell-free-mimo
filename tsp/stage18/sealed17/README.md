# Study 17. Predicting a dominant interferer for the next uplink block

This directory reproduces the comparison in Section XI-J of *Adaptive Widely Linear Channel Prediction Across Blocks With Pilot Reuse and Phase Errors*. The new adaptive receiver prepares a spatial filter for the next block. The independent standalone question is tested on two separate pilot uploads. The previous experiment about phase-triggered changes to current weights is documented in the companion Stage 16 directory.

## Reproduce the locked comparison

In a fresh Python 3.12 environment install NumPy 2.3.5. Run the following in this directory with Python assertions enabled. Keep OpenBLAS at one thread per worker. No connection to a radio, external data source or GPU is required to replay the records.

```bash
python -m pip install numpy==2.3.5
python -B portable.py
```

Git for Windows reserves the directory name AUX. The launcher maps the collected data/probes directory back to its original logical name in a temporary directory, verifies the original seals and leaves the checkout unchanged. It runs four checks. The first check reconstructs the two-step predictor from full layouts on an excluded fixture, compares inverse updates against direct solves, checks the original weights and tests signal normalization. The second uses synthetic schedules with interruptions and missed deadlines. The third checks all locked input hashes and replays the 112 layouts. The last reconstructs timing from raw records using a separate implementation of the calendar, queue, matrix readiness and score aggregation.

## Interpretation

On the 96 disturbed layouts A averaged 128.37308, W averaged 125.57016 and M averaged 101.19188 bit/s/Hz. A minus W was 2.80292 (adjusted 97.5% interval 2.17131 to 3.43453), with 87 positive pairs. A minus M was 27.18120 (26.26830 to 28.09410). Both adjusted intervals exclude zero. The first comparison holds the whitening architecture fixed and better isolates the contribution of the forecast. Against W, 2.72548 came from the spatial score change on delivered targets, 0.04858 from differences in nominal delivery and 0.02886 from the two upload traces. The separate sensitivity replay with twice the extra adaptive work yielded a mean of 2.06783 over W. These results concern this particular receiver and simulation. The earlier alarm-based policy's result is unchanged.

The aggregate signed score is in bit/s/Hz across 40 users. The denominator includes all 3072 blocks and 200 symbols per block. Ten regular pilots leave 190 data symbols. The first three blocks have no prediction, and a missed deadline gives zero for the target. Negative terms on delivered targets remain in the score. Scores estimate a finite-episode decoding metric. They are not measurements of modem throughput.

- M uses the matched filter and the corrected AP-block residual in the preceding experiment. W computes the same desired-channel estimate and applies a fixed inverse residual covariance. Each receiver recomputes its combining weights for every three-pilot window. Both use the standalone fixed pilot recording in separate schedules.
- A uses the other recording and starts from W. A user selects the strongest interferer by mean power over their common serving APs. A two-step widely linear predictor uses the same pilot bins already uploaded. Outside the shared APs, the stationary mean is used. Work after the current prediction may prepare the next inverse matrix in a service gap, with one return per block and no alarm. An expired matrix is discarded. The full interference construction and timing rule appear in [the locked protocol](protocol17.md).
- Given the stored covariance S with one interferer's mean outer product removed and its common-AP blocks adjusted, the update uses U = inverse(S) and J = U − UzzᴴU/(1 + zᴴUz). With the current desired estimate h, r = Jh, q = 1/(1 + hᴴr), b = norm(r)q and the combining vector is r/norm(r). At zero r use a fixed unit vector. The covariance is a block approximation and makes no claim to exact conditioning on all pilots.
- Measured work includes the desired estimate, the selected output kernel, setup and update work. The foreground output is never held for a revision. The alternative kernel timings were recorded in rotating order offline. In a separate diagnostic W's current-block kernel cost is charged to both paths, checking that the background cannot change its foreground schedule. Stalls remain in all records.
- There are 16 time batches of six disturbed layouts plus one quiet layout. The two adjusted 97.5% Student intervals use 15 degrees of freedom and a Bonferroni correction across the two independent-upload contrasts. Each experiment is paired by layout. These two contrasts share the adaptive outcomes and the fixed upload. The study is a local timestamped design. The two intervals rely on approximately independent normal batch means. No optional stopping, cross-study pooling or inference based on treating individual blocks as independent is used.

## Data layout

| Path | Contents |
| --- | --- |
| [results/pairs.csv](results/pairs.csv) | One row per paired layout in acquisition order |
| [results/summary.json](results/summary.json) | Main and original baseline contrasts, leave-one-batch-out ranges, order splits, quiet controls |
| data/radio | Four setup demands in ns for routing, matched processing, fixed inverse and extra adaptive preparation. Five work columns for shared estimation, M, W, A and the next update. Three signed score columns for M, W and the usable updated matrix. |
| data/probes | Local return and wake probes. Only the idle wake is charged. |
| data/wire | Release and packing/receipt times in ns from 224 loopback trials, with the same 3071 scheduled releases per arm |
| audit | Source, replay and record locks, independent reconstruction and fixture tests |

In the CSV, delta is A minus W and original is A minus M. The delta equals upload plus delivery plus spatial. The upload term changes only the pilot recording for W. The delivery term changes the timing mask for W scores on A's recording. The spatial term changes the score on delivered targets. The columns ending in 8 and 16 describe declared disturbance windows. The column ending in 0 covers the other targets. The three diagnostics use per-target normalization. The doubled column multiplies the extra preparation and update demand by two, using the same clock, fallback and time limits. It does not double unrelated foreground work.

## New acquisitions

For independent timing replication on Windows, copy only code, audit and protocol17.md to an empty working directory. Exclude audit/records17.json. Create empty data, results and tmp directories. Keep the two source locks. The capture uses Windows logical processors 2, 4, 6, 8, 10 and 12 and a local TCP loopback stream. No data are transmitted off the host.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
python -B audit/test_wire15.py
python -B code/acquire17.py baseline
python -B code/acquire17.py transfers
python -B code/replay17.py
python -B audit/independent17.py
```

New acquisition will produce different timing results. Fresh acquisition uses the logical name data/aux in the measurement environment. The historical module names reflect shared utilities. Use them only within the corresponding study. The block cadence, idealized CPU grants, preemptible idle work and two-hop forwarding assumptions do not establish distributed hardware performance.
