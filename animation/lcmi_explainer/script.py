"""
script.py — English narration for the LCMI explainer, one entry per on-screen beat.

Each scene wraps the animations for a beat in `with self.beat("<key>"):`. The beat
lasts at least as long as its narration takes to read at WPM words per minute,
so the rendered video can be voiced over directly. Every render also writes an
.srt subtitle file with the real timings (see xcommon.LCMIExplainer).

Numbers quoted here come from data/case1_fit.npz (precompute.py, the real lcmi.py
fit), lcmi-ijgis/results/lcmi_case1_comparison_table.csv and lcmi-ijgis/LCMI_Google_Colab_Loop_1M.ipynb.
Extrapolated run times are labelled as such on screen.

Run `python make_script.py` to regenerate script.md from this file.
"""

WPM = 150

SCENES = [
    ("X1Setup", "1 · The benchmark"),
    ("X2Theory", "2 · MI → CMI → LCMI"),
    ("X3Ridge", "3 · Ridge partialling"),
    ("X4KSG", "4 · The KSG estimator"),
    ("X5Search", "5 · Choosing k and the bandwidth"),
    ("X6Stage1", "6 · Stage 1: local CMI surfaces"),
    ("X7Stage2", "7 · Stage 2: reconstruction with LOWESS"),
    ("X8Benchmark", "8 · Accuracy and scale"),
]

NARRATION = {
    # ---------------------------------------------------------------- 1
    "setup_intro": (
        "This video walks through Local Conditional Mutual Information, or LCMI: "
        "an information-theoretic way to map spatially varying effects, built to scale to millions of observations."
    ),
    "setup_grid": (
        "We use one synthetic benchmark throughout: ten thousand locations on a one-hundred by one-hundred grid, "
        "with three covariates drawn independently from a standard normal distribution."
    ),
    "setup_beta": (
        "Each covariate acts on y with a strength that varies over space: "
        "a smooth gradient for X1, a central hotspot for X2, and a checkerboard for X3."
    ),
    "setup_shape": (
        "And each acts through a different shape: linear for X1, a sine wave for X2, and a parabola for X3, "
        "plus noise with a standard deviation of one half."
    ),
    "setup_question": (
        "The question is: where, and how strongly, does each variable matter, "
        "without assuming the shape in advance?"
    ),
    # ---------------------------------------------------------------- 2
    "mi_venn": (
        "Start with mutual information. Picture the uncertainty in Y and in X as two circles. "
        "Their overlap, the mutual information, is how much knowing X reduces our uncertainty about Y."
    ),
    "mi_forms": (
        "It is zero only when the two are independent, and it assumes no functional form. "
        "Here, the parabola has almost no correlation with y, yet clearly positive mutual information."
    ),
    "cmi": (
        "But covariates overlap. To isolate one variable, we condition on all the others, called Z. "
        "Conditional mutual information keeps only what X adds beyond Z."
    ),
    "lcmi_def": (
        "LCMI makes this local. For every location i, we take its nearest neighbours, "
        "and estimate the conditional mutual information of X j and Y, given the other covariates, inside that neighbourhood."
    ),
    "lcmi_map": (
        "Repeated at every location, this gives one map per variable: a surface of local dependence. "
        "Estimating it reliably from small neighbourhoods takes two ingredients: ridge partialling, and the KSG estimator."
    ),
    # ---------------------------------------------------------------- 3
    "ridge_hood": (
        "Take one location inside the hotspot. Its neighbourhood holds one hundred and twenty-two points, "
        "the bandwidth selected for X2."
    ),
    "ridge_partial": (
        "First, remove the other covariates. Inside the neighbourhood, regress Y on Z, and X2 on Z, and keep the residuals. "
        "Conditioning on Z then becomes plain mutual information between the two residuals."
    ),
    "ridge_penalty": (
        "With many covariates and few neighbours, Z transpose Z becomes ill-conditioned, or even singular. "
        "A small ridge penalty, lambda equal to ten to the minus four, on the slopes only, keeps every local solve stable."
    ),
    "ridge_effect": (
        "See the effect. Against raw Y, X2 is buried under the other variables: about zero point zero four nats. "
        "After partialling, the same neighbourhood gives about zero point one three, three times as much."
    ),
    "ridge_batch": (
        "Every neighbourhood has the same size, so all ten thousand local regressions are solved together "
        "as one batched tensor operation, in chunks. The cost grows with n times the bandwidth, never with n squared."
    ),
    # ---------------------------------------------------------------- 4
    "ksg_why": (
        "Now we need the mutual information between two continuous residuals, from about one hundred and twenty points. "
        "Histograms and kernel densities are unreliable at this size, so KSG uses nearest-neighbour distances instead."
    ),
    "ksg_eps": (
        "For each point, find its k-th nearest neighbour in the joint space, using the maximum norm. "
        "Here k is ten. That distance, epsilon, defines a small square around the point."
    ),
    "ksg_count": (
        "Then count the points that lie within epsilon along X alone, n x, and along Y alone, n y."
    ),
    "ksg_formula": (
        "When X and Y are dependent, joint neighbours are close while the marginal strips stay comparatively crowded. "
        "The estimator compares these counts through the digamma function, averaged over all points."
    ),
    "ksg_value": (
        "For this neighbourhood, the estimate is the number shown, in nats. "
        "It becomes one cell of the X2 surface."
    ),
    # ---------------------------------------------------------------- 5
    "search_intro": (
        "Two hyperparameters remain: k for KSG, and the bandwidth. "
        "Both are chosen from the data, separately for each variable."
    ),
    "search_k": (
        "For k, we compute the global KSG mutual information between the ridge residuals for k from four to twelve, "
        "and keep the k with the largest value: twelve for X1, ten for X2, and twelve for X3."
    ),
    "search_probes": (
        "For the bandwidth, we draw one hundred and twenty random probe locations, "
        "and for each candidate bandwidth, estimate the local mutual information at every probe."
    ),
    "search_rule": (
        "The score rewards dependence that is strong and stable: the mean across probes, "
        "minus zero point one five times their standard deviation. Small neighbourhoods are noisy; large ones blur the pattern."
    ),
    "search_golden": (
        "A coarse grid finds the best region, then four rounds of golden-section search refine it. "
        "The selected bandwidths are one hundred and twenty-two, one hundred and twenty-two, and one hundred and fifteen."
    ),
    # ---------------------------------------------------------------- 6
    "s1_run": (
        "That completes Stage One. Ridge partialling and KSG, applied at all ten thousand locations, "
        "take only seconds and produce three local CMI surfaces."
    ),
    "s1_compare": (
        "Against the true coefficients, the gradient, the hotspot and the checkerboard all emerge, "
        "with correlations of zero point seven one five, zero point eight one eight, and zero point six zero nine."
    ),
    "s1_units": (
        "These surfaces are measured in nats of information, not in units of y. "
        "They tell us where each variable matters, but not yet how it acts, or by how much. That is Stage Two."
    ),
    # ---------------------------------------------------------------- 7
    "s2_partial": (
        "Stage Two reconstructs the effect, starting with its shape. "
        "Take the global partial residual of y on X2, after removing the other covariates."
    ),
    "s2_lowess": (
        "LOWESS smooths it. A window holding a quarter of the data slides along x; inside it, "
        "a tricube-weighted straight line is fitted, and its value at the centre is kept. "
        "The trace is G, the global response curve: here, a sine."
    ),
    "s2_h": (
        "Next, the strength. Divide each CMI surface by its mean, and multiply by the shape. "
        "H equals S over S bar, times G: the shape, turned up where information is high, and down where it is near zero."
    ),
    "s2_alpha": (
        "One global least-squares fit, with just three coefficients alpha, maps H onto y around the local mean. "
        "This baseline already reaches an R squared of zero point eight two."
    ),
    "s2_wls": (
        "For local coefficients, LOWESS is used again, now on raw-scale partial residuals, giving features in the units of y. "
        "At each location, a weighted least-squares fit uses these features, "
        "with weights equal to a Gaussian distance kernel times each neighbour's local CMI."
    ),
    "s2_result": (
        "After a global scale correction and a CMI-weighted smoothing step, the coefficient surfaces match the truth, "
        "with correlations of zero point nine nine eight, zero point nine nine three, and zero point nine nine one. "
        "R squared rises to zero point nine five four."
    ),
    # ---------------------------------------------------------------- 8
    "bench_r": (
        "How does this compare? On the same ten thousand points, GWR and MGWR recover the linear gradient, "
        "but miss the nonlinear hotspot and checkerboard."
    ),
    "bench_geo": (
        "GeoShapley, explaining a gradient-boosting model, predicts well, but its coefficient surfaces recover only X1. "
        "LCMI recovers all three, with correlations above zero point nine nine."
    ),
    "bench_time": (
        "And it is fast. LCMI fits in nine seconds. GWR takes thirty-one, GeoShapley seventy-seven, "
        "and MGWR nearly eight hundred."
    ),
    "bench_scale": (
        "Now scale up. On a single core, LCMI's run time grows almost linearly: "
        "from four seconds at four hundred points, to about twenty-one minutes at one million."
    ),
    "bench_extrap": (
        "Extrapolating the others from ten thousand points, GeoShapley would need a couple of hours, "
        "GWR several days, and MGWR about three months, at one million observations."
    ),
    "bench_close": (
        "LCMI: local information, measured where it matters, and reconstructed into interpretable effects, "
        "at the scale of millions."
    ),
}


def seconds(key: str) -> float:
    return len(NARRATION[key].split()) / WPM * 60.0
