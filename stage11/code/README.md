# Resource-Aware Selection of Widely Linear Channel Predictors From Reused Pilots

This is the experiment release for the article and its six-page supplement. Run commands at the release root containing code, audit and review. Use Python with assertions and retain all input bytes and line endings. Tested with CPython 3.12.14, NumPy 2.3.5 and ReportLab 4.4.9 on Windows 11. The archived replay is offline. Live timing requires Windows and logical processors 2, 4, 6 and 8.

## Verify the archived results

~~~powershell
$env:OPENBLAS_NUM_THREADS = '1'
python -B audit/results11.py radio
python -B review/astra_validation11.py
~~~

The first check verifies four sets of input digests, the 48 disturbance schedules, two subsets of replay, pilot calibration, timing and future-data controls. The optional radio argument regenerates all decisions and scores for layout 80000. The second check recomputes 96 fixed controls directly from the raw records, checks 4472 stream rows and 135 group summaries, recomputes paired limits and counts joint extreme events without using the replay functions.

## Reproduce the paper in a separate directory

From the release root, the following commands create a fresh sibling working directory. Run only on a fresh target. The original measurements and reference summaries stay in place.

~~~powershell
$ErrorActionPreference='Stop'
$env:OPENBLAS_NUM_THREADS = '1'
New-Item -ItemType Directory -Path ../trial
Copy-Item -LiteralPath audit,review -Destination ../trial -Recurse
New-Item -ItemType Directory -Path ../trial/code,../trial/paper
Get-ChildItem -LiteralPath code | Where-Object Name -ne 'streams11.csv' | Copy-Item -Destination ../trial/code -Recurse
Set-Location -LiteralPath ../trial
python -B code/network11.py
python -B code/statistics11.py
python -B code/exploratory11.py
python -B code/check_theory.py
python -B code/systems.py
python -B code/interior.py
python -B code/plots.py
python -B code/display11.py
python -B code/figures11.py
python -B audit/results11.py
python -B review/astra_validation11.py
~~~

The streams writer deliberately refuses to overwrite an existing stream archive. The other writers refresh derived tables and figures in the working copy. Figures 1 and 4 use systems.py, Fig. 2 uses interior.py, Figs. 3, 5–8 and 13 use plots.py, Figs. 9–10 use display11.py and Figs. 11–12 use figures11.py. The release includes the two sets of 99 null episode maxima. The original generators are stream.py and alarms6.py. Run them in a separate copy since alarms6.py writes the threshold file used in the checksums.

## Reading the results

- Read plan11.md, traffic11.md and protocol11.md in that order. The four lock files describe the radio code, serial timing code, simultaneous traffic code and final replay inputs. They document internal sequencing, without an external registration.
- Table I uses means11.csv, case loaded and quiet 0. The keys fixed and fixed_loaded identify a fixed receiver with pilot traffic alone and with the paired concurrent exposure. The keys reserve and run denote adaptive selection with and without early stopping. The other rows shown use open, blind, cpu_only, all and prio_c32. The 28 original policies plus the exposed fixed control are reported for the main case. Seven alternative settings each retain eleven receivers on 40 changed layouts. Seeds 80000–80039 change and 80040–80047 remain quiet.
- Each net value is the signed aggregate decoder score after pilot overhead and deadline losses in bit/s/Hz. Gain is relative to fixed, matched_gain is relative to fixed_loaded, and gain equals revision plus displacement. Zero counts missed nominal deliveries, timely counts useful-in-time revisions irrespective of their score sign. Requests, sent and expired count decisions, launches and missed revisions. Timings in the stream table are in ms. The time series in traces11, timing11 and queues11 retain the original ns measurements. host11.json maps score and timing columns. No wireless payload traces or customer traffic were collected.
- paired11.csv gives the seven planned differences, reserve minus each comparator, with adjusted bootstrap intervals. exploratory11.csv was added after the ranking and reports pointwise intervals for run. Tables II and III use means11.csv and access11.csv. endpoints11.csv, latency11.csv and dependence11.csv summarize 48 paired endpoint trials. The 99th percentile intervals address the average of within-trial quantiles.
- The loaded, clear, peak and small cases use an extrapolated 10 Gb/s two-hop path. Mixed uses the earlier variable 1 Gb/s model. Local omits forwarding. Idle_wake uses idle wakeups even during preparation. Independent substitutes the pilot-only trace, keeping the other flow. Real endpoint delivery, external latency observations and simulated forwarding are distinct.

## External inputs

[Juniper Networks, Low Latency QoS Design for 5G Solution, Fig. 31 and Tables 34–35](https://www.juniper.net/documentation/us/en/software/jvd/jvd-5g-fh-cos-llq-02-04/jvd-5g-fh-cos-llq-02-04.pdf#page=104) is the source of the six numeric records in transport11.csv. These are aggregate measurements in microseconds from a router path, with emulated radio endpoints. The replay assumes one included serialization and extrapolates beyond the measured frame sizes with a symmetric return.

[WiMuNet experiment 3](https://github.com/wimunet/empirical_analysis_5G_tdd_patterns_for_industry_4_0/tree/6534c24b6cb3d9fe5a18a84d026cba8ba5e79eb1) accompanies [Adamuz-Hinojosa et al., EuCNC/6G Summit 2025](https://doi.org/10.1109/EuCNC/6GSummit63408.2025.11037107). The raw files are third-party access-link measurements. Run python -B code/access11.py in a working copy with internet access to retrieve and verify the two public files, or give the directory containing the two downloaded files renamed l1.npz and l4.npz as the final argument. access11.csv contains the derived results. These observations are excluded from the wired path model.

## Collect a new campaign

Prepare an empty working directory with just the code sources including live, the three protocol Markdown files, limits6.json and transport11.csv. Exclude all lock files, radio and timing folders, and prior results. Use the same single-thread setting. Run continuous11.py freeze, continuous11.py, setup11.py freeze, setup11.py, concurrent11.py freeze, concurrent11.py, network11.py freeze, network11.py, statistics11.py and exploratory11.py in order with python -B code/ before each entry. The first step also accepts smoke instead of freeze for a scratch layout. The measurement programs bind only to loopback. Keep the computer otherwise idle during collection. Repeated campaigns will give new timings and rates. Files ending in 6, 7, 9 and 10 supply earlier kernels and policy definitions. Their historical standalone experiments are outside this release.
