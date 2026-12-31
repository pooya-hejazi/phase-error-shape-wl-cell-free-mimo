# Stage 16. Timed residual covariance and phase-triggered revision

This study applies the AP-block residual correction to the matched-filter decoder. It retains a separate upload for standalone fixed reception. The spatial detector in [Stage 17](../stage18/sealed17/) addresses a different question.

Use Python 3.12 with NumPy 2.3.5 in this directory.

```bash
python -B portable.py
```

The launcher recreates the sealed data/aux path from data/probes in temporary storage because Git for Windows reserves AUX. The replay checks the raw files against the two code locks and the data seal, rebuilds block decisions in temporary storage, replays all 112 pairs, runs an independent implementation and compares the reported estimates. Reserve 100 MB for temporary results. No hardware connection is needed for replay. Windows timing capture uses the original module names ending in 15. Use a fresh directory for new measurements.

See [protocol16.md](protocol16.md), [paired data](results/pairs.csv), [confidence intervals](results/summary.json) and [processing time](results/cost16.json). The first timing-table script in the lock indexed the monitoring column for choice zero and stopped at its consistency assertion. The checked version selects durations for sent revisions only. It also checks that nonzero choices match sends and that setup completed. This reporting correction left data, receiver decisions and score analysis unchanged.

Across 96 disturbed layouts the difference against standalone fixed reception was 0.13306 bit/s/Hz (adjusted 97.5% interval −0.28946 to 0.55557). With pilot arrivals matched, the mean gain was 0.06162 (0.05465 to 0.06858). Only the first estimate tests the standalone question. Sixteen quiet layouts were reserved for diagnostics.
