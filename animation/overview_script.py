"""
overview_script.py — English narration for the rLCMI overview (s1–s7), one entry per caption point.

Scenes call `self.say("<key>")`: the line is shown as a subtitle, its TTS clip (audio/overview/<key>.mp3,
made by tts.py) starts at that moment, and the next line waits until this one has finished.
"""

NARRATION = {
    # ---------------------------------------------------------------- s1 background
    "ov1_intro": "Many effects in geography are not the same everywhere. A global regression assumes one coefficient for the whole map.",
    "ov1_reality": "In reality, the coefficient beta changes with location, u and v: the same covariate can matter more in one place than in another.",
    "ov1_probe": "Here, a one-unit change in x is worth much less in the west than in the east.",
    "ov1_three": "And there are usually several such effects at once: a gradient, a hotspot, a north–south contrast. Each one can also act nonlinearly, through its own shape, f.",
    "ov1_scale": "Real data sets, such as parcels, house sales, mobile traces or image pixels, contain millions of locations.",
    "ov1_question": "So the question is how to detect and map these effects: nonlinear, interpretable, and fast enough for a million observations or more.",
    # ---------------------------------------------------------------- s2 GWR / MGWR
    "ov2_intro": "The classic answer is geographically weighted regression.",
    "ov2_gwr": "GWR visits each location, takes the neighbours inside a kernel window, and fits a weighted linear regression there.",
    "ov2_linear": "But the local model is still linear. Here the true response saturates, and a straight line cannot bend to follow it.",
    "ov2_move": "Moving to another location changes the slope, so the effect varies over space. The functional form, however, stays fixed.",
    "ov2_mgwr": "Multiscale GWR gives each variable its own bandwidth, capturing different spatial scales, but each effect is still linear.",
    "ov2_cost": "And the cost grows quickly: n local fits, each weighting n points, for every candidate bandwidth, with back-fitting on top for MGWR.",
    # ---------------------------------------------------------------- s3 ML + post-hoc explanation
    "ov3_ml": "Machine learning offers another route. Gradient boosting, random forests or neural networks take location as an input, and can learn nonlinear, spatially varying effects.",
    "ov3_shap": "But they are black boxes. To read the effects, GeoShapley and XGeoML compute Shapley values after training, for every location and every coalition of features.",
    "ov3_cost": "The cost scales with the number of points, times the number of coalitions, times the model calls each coalition needs.",
    "ov3_bottleneck": "So the explanation, not the model, becomes the bottleneck at millions of points.",
    "ov3_pivot": "Do we really need to explain a black box? Or can we measure local dependence directly, with information theory?",
    # ---------------------------------------------------------------- s4 MI → CMI → LCMI
    "ov4_mi": "Mutual information measures how much knowing X reduces our uncertainty about Y: the overlap of the two circles.",
    "ov4_forms": "It assumes no functional form. A U-shaped relationship has almost zero correlation, yet clearly positive mutual information.",
    "ov4_cmi": "Conditional mutual information removes what the other covariates, Z, already explain, and keeps only what X adds.",
    "ov4_lcmi": "Estimated inside the neighbourhood of every location, it becomes a map. Local CMI shows where each variable matters.",
    "ov4_steps": "rLCMI does this in two steps. Step one estimates local CMI surfaces, with ridge residuals and the KSG estimator. Step two reconstructs the effects.",
    # ---------------------------------------------------------------- s5 ridge residuals
    "ov5_hood": "Step one starts from a single location and its k nearest neighbours.",
    "ov5_partial": "To condition on Z, we partial it out of both Y and X j inside the neighbourhood, and keep the residuals.",
    "ov5_problem": "In real data there are many covariates, and neighbourhoods are small. With fewer rows than columns, Z transpose Z is singular: some of its eigenvalues are exactly zero.",
    "ov5_ridge": "A small ridge penalty on the slopes, never on the intercept, lifts every eigenvalue, so each local solve stays stable.",
    "ov5_batch": "All neighbourhoods are solved together in one batched operation. Each location only touches its k neighbours, so the cost grows with n times k, without an n by n weight matrix.",
    # ---------------------------------------------------------------- s6 KSG
    "ov6_res": "The residuals from step one A form a small cloud of points for each neighbourhood.",
    "ov6_eps": "For each point, KSG finds the k-th nearest neighbour in the joint space, using the maximum norm. That distance is epsilon.",
    "ov6_count": "Then it counts the points closer than epsilon along X alone, and along Y alone.",
    "ov6_formula": "When X and Y are dependent, joint neighbours are close while the marginal strips stay crowded. Averaging these counts through the digamma function gives the mutual information, with no bins and no density estimates.",
    "ov6_map": "The estimate becomes one cell of the map. Repeating it at every location, for every variable, gives the local CMI surfaces.",
    "ov6_output": "This is the output of step one: where each variable matters, recovered without fitting a model.",
    # ---------------------------------------------------------------- s7 reconstruction
    "ov7_g": "Step two reconstructs the effect. The global partial residual of y on X two is smoothed by LOWESS, giving the shape, G.",
    "ov7_h": "Multiplying the normalised CMI surface by this shape gives H: the same response, scaled by local strength.",
    "ov7_onoff": "It is turned up where information is high, and switched off where it is close to zero.",
    "ov7_alpha": "A single least-squares fit, with one coefficient alpha per variable, aligns the units and produces the prediction.",
    "ov7_fit": "Compared with the observed y, this simple reconstruction already explains most of the variation.",
    "ov7_wls": "Optionally, local coefficients come from weighted least squares on G, with weights equal to distance times local CMI. They track the true coefficient surfaces closely.",
    "ov7_summary": "That is rLCMI: ridge residuals and KSG for local information, then shape and strength for interpretable effects. Every step touches only k neighbours per location, so it scales to millions.",
}
