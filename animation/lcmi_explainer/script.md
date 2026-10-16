# LCMI explainer — narration script

Read at about 150 words per minute; each beat in the video is at least that long.
Timestamps in [brackets] are positions in the joined video when it has been built (../build_videos.py), otherwise positions within each scene, or estimated durations.

## 1 · The benchmark  (`X1Setup`, ≈ 52 s of narration)

**[00:00:12]** This video walks through Local Conditional Mutual Information, or LCMI: an information-theoretic way to map spatially varying effects, built to scale to millions of observations.

**[00:00:26]** We use one synthetic benchmark throughout: ten thousand locations on a one-hundred by one-hundred grid, with three covariates drawn independently from a standard normal distribution.

**[00:00:37]** Each covariate acts on y with a strength that varies over space: a smooth gradient for X1, a central hotspot for X2, and a checkerboard for X3.

**[00:00:48]** And each acts through a different shape: linear for X1, a sine wave for X2, and a parabola for X3, plus noise with a standard deviation of one half.

**[00:01:00]** The question is: where, and how strongly, does each variable matter, without assuming the shape in advance?

## 2 · MI → CMI → LCMI  (`X2Theory`, ≈ 60 s of narration)

**[00:01:12]** Start with mutual information. Picture the uncertainty in Y and in X as two circles. Their overlap, the mutual information, is how much knowing X reduces our uncertainty about Y.

**[00:01:24]** It is zero only when the two are independent, and it assumes no functional form. Here, the parabola has almost no correlation with y, yet clearly positive mutual information.

**[00:01:37]** But covariates overlap. To isolate one variable, we condition on all the others, called Z. Conditional mutual information keeps only what X adds beyond Z.

**[00:01:49]** LCMI makes this local. For every location i, we take its nearest neighbours, and estimate the conditional mutual information of X j and Y, given the other covariates, inside that neighbourhood.

**[00:02:02]** Repeated at every location, this gives one map per variable: a surface of local dependence. Estimating it reliably from small neighbourhoods takes two ingredients: ridge partialling, and the KSG estimator.

## 3 · Ridge partialling  (`X3Ridge`, ≈ 64 s of narration)

**[00:02:21]** Take one location inside the hotspot. Its neighbourhood holds one hundred and twenty-two points, the bandwidth selected for X2.

**[00:02:29]** First, remove the other covariates. Inside the neighbourhood, regress Y on Z, and X2 on Z, and keep the residuals. Conditioning on Z then becomes plain mutual information between the two residuals.

**[00:02:43]** With many covariates and few neighbours, Z transpose Z becomes ill-conditioned, or even singular. A small ridge penalty, lambda equal to ten to the minus four, on the slopes only, keeps every local solve stable.

**[00:02:59]** See the effect. Against raw Y, X2 is buried under the other variables: about zero point zero four nats. After partialling, the same neighbourhood gives about zero point one three, three times as much.

**[00:03:13]** Every neighbourhood has the same size, so all ten thousand local regressions are solved together as one batched tensor operation, in chunks. The cost grows with n times the bandwidth, never with n squared.

## 4 · The KSG estimator  (`X4KSG`, ≈ 55 s of narration)

**[00:03:31]** Now we need the mutual information between two continuous residuals, from about one hundred and twenty points. Histograms and kernel densities are unreliable at this size, so KSG uses nearest-neighbour distances instead.

**[00:03:45]** For each point, find its k-th nearest neighbour in the joint space, using the maximum norm. Here k is ten. That distance, epsilon, defines a small square around the point.

**[00:03:57]** Then count the points that lie within epsilon along X alone, n x, and along Y alone, n y.

**[00:04:05]** When X and Y are dependent, joint neighbours are close while the marginal strips stay comparatively crowded. The estimator compares these counts through the digamma function, averaged over all points.

**[00:04:17]** For this neighbourhood, the estimate is the number shown, in nats. It becomes one cell of the X2 surface.

## 5 · Choosing k and the bandwidth  (`X5Search`, ≈ 60 s of narration)

**[00:04:29]** Two hyperparameters remain: k for KSG, and the bandwidth. Both are chosen from the data, separately for each variable.

**[00:04:38]** For k, we compute the global KSG mutual information between the ridge residuals for k from four to twelve, and keep the k with the largest value: twelve for X1, ten for X2, and twelve for X3.

**[00:04:53]** For the bandwidth, we draw one hundred and twenty random probe locations, and for each candidate bandwidth, estimate the local mutual information at every probe.

**[00:05:03]** The score rewards dependence that is strong and stable: the mean across probes, minus zero point one five times their standard deviation. Small neighbourhoods are noisy; large ones blur the pattern.

**[00:05:16]** A coarse grid finds the best region, then four rounds of golden-section search refine it. The selected bandwidths are one hundred and twenty-two, one hundred and twenty-two, and one hundred and fifteen.

## 6 · Stage 1: local CMI surfaces  (`X6Stage1`, ≈ 37 s of narration)

**[00:05:32]** That completes Stage One. Ridge partialling and KSG, applied at all ten thousand locations, take only seconds and produce three local CMI surfaces.

**[00:05:44]** Against the true coefficients, the gradient, the hotspot and the checkerboard all emerge, with correlations of zero point seven one five, zero point eight one eight, and zero point six zero nine.

**[00:05:57]** These surfaces are measured in nats of information, not in units of y. They tell us where each variable matters, but not yet how it acts, or by how much. That is Stage Two.

## 7 · Stage 2: reconstruction with LOWESS  (`X7Stage2`, ≈ 90 s of narration)

**[00:06:13]** Stage Two reconstructs the effect, starting with its shape. Take the global partial residual of y on X2, after removing the other covariates.

**[00:06:23]** LOWESS smooths it. A window holding a quarter of the data slides along x; inside it, a tricube-weighted straight line is fitted, and its value at the centre is kept. The trace is G, the global response curve: here, a sine.

**[00:06:38]** Next, the strength. Divide each CMI surface by its mean, and multiply by the shape. H equals S over S bar, times G: the shape, turned up where information is high, and down where it is near zero.

**[00:06:53]** One global least-squares fit, with just three coefficients alpha, maps H onto y around the local mean. This baseline already reaches an R squared of zero point eight two.

**[00:07:06]** For local coefficients, LOWESS is used again, now on raw-scale partial residuals, giving features in the units of y. At each location, a weighted least-squares fit uses these features, with weights equal to a Gaussian distance kernel times each neighbour's local CMI.

**[00:07:24]** After a global scale correction and a CMI-weighted smoothing step, the coefficient surfaces match the truth, with correlations of zero point nine nine eight, zero point nine nine three, and zero point nine nine one. R squared rises to zero point nine five four.

## 8 · Accuracy and scale  (`X8Benchmark`, ≈ 58 s of narration)

**[00:07:46]** How does this compare? On the same ten thousand points, GWR and MGWR recover the linear gradient, but miss the nonlinear hotspot and checkerboard.

**[00:07:57]** GeoShapley, explaining a gradient-boosting model, predicts well, but its coefficient surfaces recover only X1. LCMI recovers all three, with correlations above zero point nine nine.

**[00:08:12]** And it is fast. LCMI fits in nine seconds. GWR takes thirty-one, GeoShapley seventy-seven, and MGWR nearly eight hundred.

**[00:08:23]** Now scale up. On a single core, LCMI's run time grows almost linearly: from four seconds at four hundred points, to about twenty-one minutes at one million.

**[00:08:34]** Extrapolating the others from ten thousand points, GeoShapley would need a couple of hours, GWR several days, and MGWR about three months, at one million observations.

**[00:08:47]** LCMI: local information, measured where it matters, and reconstructed into interpretable effects, at the scale of millions.

---
Total narration ≈ 7.9 min (excluding title cards and transitions).
