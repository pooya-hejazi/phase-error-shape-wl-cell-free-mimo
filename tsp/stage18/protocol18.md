# Supplementary diagnostics for the 40-user experiment

This is a post-hoc study of the existing 112 layouts. The primary comparisons, masks, timings and inference in the frozen study retain their original definitions. The diagnostics cannot change either primary decision. No tuning or new capture uses these outcomes. Measurements of one implementation cannot establish the latency of a different kernel.

## Reconstruction and checks

Use the original NumPy 2.3.5 radio generator in blocks of 32 with its unchanged-layout override. Match all three unmasked WL scores at each of 3069 target times per layout before interpreting any difference. Preserve signed summands, startup, late zeros and the 190/(200 times 3072) multiplier. Restore the original order, serving sets and the two distinct upload traces. The terminal input of a forecast for block t at lag one is pilot t-1. The input at lag two ends at t-2. No two-step forecast serves the first target. For every new algorithm keep the old delivery and matrix-use decisions fixed, including startup and expiry. These scores describe equal opportunity sets and do not estimate the timing cost of the new methods.

## Predictor comparison

Fit the ordinary complex regression and the augmented regression independently. Use the same moments, intercept convention, available measurements and support, with each fitted map's own unconditional error blocks. Compare matched filtering on its recorded mask and fixed whitening on its own mask. For adaptive whitening compare all four combinations of CL and WL, with the first letter always denoting the desired forecast. Fall back to the fixed whitener of that desired predictor. Report both conditional effects and their interaction. Separately compare each spatial policy against fixed whitening on the adaptive mask. The end-to-end difference between the two recorded uploads is not a conjugate-branch effect.

For each layout normalize squared prediction errors by total target channel energy on the evaluated entries. Use ratios of sums, then average the ratios across layouts. Give both the risk under the assumed stationary law and the realized NMSE. Evaluate lag one on all served desired entries. Evaluate lag two on shared entries of selected target-interferer pairs with an available three-pilot window. Count a link once per target selecting it. Exclude empty overlaps from the NMSE denominator and retain such targets in the score with fixed whitening.

## Spatial alternatives

Use the adaptive delivery mask and the same completed-update mask for all spatial alternatives. The fixed control has rank zero. Compare lag two at ranks one, two, three and all eligible interferers, and lag one at rank one and all eligible interferers. Rank is capped by the number with common serving APs. Order by decreasing summed shared power and then by user index. Remove each selected full mean outer product, replace centered blocks on shared APs only, and restore one forecast outer product per interferer. Compare with direct positive-definite solves. This block approximation omits cross-AP conditional error terms. More interferers need not yield higher scores. Report absolute differences. No full LMMSE equivalence is assumed.

## Separate cost measurements

Measure kernels on one Windows host in the original disturbed layout order with one BLAS thread, after the parallel replay has exited. Use a warm-up at target 3 followed by 56 histories per layout. These histories precede any disturbance. Time the common pilot gather and prediction, then cyclically rotate seven kernels. Each kernel occupies each position eight times per layout. Use the fixed output, one-step Woodbury output at rank one and all overlaps, and lag-two forecast plus matrix preparation at ranks one, two, three and all overlaps. Higher ranks use generic solves, with zero padding up to the largest eligible count in the layout when all are selected. Rank one in the background uses the specialized archived update. Joint foreground times add the two measured durations for each window before taking quantiles. Report the means of layout medians and layout 95th percentiles. Exclude queues, setup, forwarding and return time from these kernel summaries. No rank alternative receives an end-to-end deadline claim. The timing sample does not select a model or change any delivery mask.

## Summaries

Keep the 96 disturbed layouts in their original 16 chronological batches of six pairs. For each reported diagnostic difference compute the standard error as the sample deviation of batch means divided by four. Use a descriptive two-sided 95% Student interval with 15 degrees of freedom. No diagnostic is part of the two adjusted 97.5% confirmation intervals. Report the 16 quiet controls separately. No blocks, users or layouts can be dropped because of their scores. A change of preferred design would require new evidence on untouched layouts before a superiority claim.
