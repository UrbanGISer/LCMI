# LCMI explainer (Manim, with English narration)

An 8-scene, ~8-minute explainer devoted to LCMI itself. Every map, curve and number on screen comes
from the **real `lcmi-ijgis/lcmi.py` fit on the Case-1 synthetic data** (100 × 100 grid, n = 10 000, seed 42),
cached in `data/case1_fit.npz`.

| Scene | File | Content |
|---|---|---|
| 1 | `x1_setup.py` · `X1Setup` | Case-1 benchmark: X ~ N(0,1), β maps (gradient / hotspot / checkerboard), shapes x, sin(πx), x² |
| 2 | `x2_theory.py` · `X2Theory` | MI as overlap of uncertainty; Pearson r vs MI on the real data (X₃: r ≈ 0, MI > 0); CMI; LCMI definition |
| 3 | `x3_ridge.py` · `X3Ridge` | Focal neighbourhood (bw = 122); partialling Y and X₂ on Z; ridge λ = 10⁻⁴ on slopes; MI 0.043 → 0.126; batched solve |
| 4 | `x4_ksg.py` · `X4KSG` | KSG on the residuals: k = 10, ε box, nₓ / n_y strips, digamma formula, value → one cell of S₂ |
| 5 | `x5_search.py` · `X5Search` | Evaluation rules: k = argmax global KSG MI; bw score = mean − 0.15·sd over 120 probes; coarse grid + golden-section replay |
| 6 | `x6_stage1.py` · `X6Stage1` | Stage 1 output: S₁, S₂, S₃ vs true β (r = 0.715 / 0.818 / 0.609); units are nats |
| 7 | `x7_stage2.py` · `X7Stage2` | Stage 2: sliding tricube LOWESS → G; H = (S/S̄)⊙G; global α, R² = 0.824; CMI-weighted WLS → β̂ (r = 0.998 / 0.993 / 0.991, R² = 0.954) |
| 8 | `x8_benchmark.py` · `X8Benchmark` | r / R² table vs GeoShapley, GWR, MGWR; run time at 10⁴; measured LCMI scaling to 10⁶ (1 287 s, one core) and extrapolated competitors |

## Narration and subtitles

- `script.py` holds the English narration, one entry per beat. Scenes wrap each beat in `with self.beat("key"):`,
  so a beat always lasts at least as long as its text takes to read at 150 wpm: the video can be voiced over directly.
- Every render writes `subs/<Scene>.srt` with the real beat timings. `build_full.py` merges them into one `.srt`
  for the full video.
- Subtitles are burned in by default. For a clean voice-over version render with `LCMI_SUBS=0`.
- `python make_script.py` regenerates `script.md` (the readable script with timestamps).

## Where the numbers come from

| On screen | Source |
|---|---|
| S, G, H, α, β̂_WLS, k / bw search tables, R² | `data/case1_fit.npz` ← `precompute.py` (runs `lcmi.CMI.fit()` on Case 1) |
| r and R² for GeoShapley / GWR / MGWR, times at n = 10⁴ | `lcmi-ijgis/results/lcmi_case1_comparison_table.csv` |
| LCMI times for n = 400 … 10⁶ | `lcmi-ijgis/LCMI_Google_Colab_Loop_1M.ipynb` (Colab, `n_jobs=1`) |
| Competitors at 10⁶ | **extrapolated** from 10⁴ (GWR, MGWR ∝ n²; GeoShapley ∝ n) and labelled so on screen |

All benchmark constants live in `BENCH`, `SCALING` and `EXTRAP_1M` in `xcommon.py`; replace them if the
manuscript reports different values. The narration in `script.py` quotes the same numbers, so update both.

## Render

Activate the Manim environment first (`conda activate manim`), then from this folder:

```bash
manim -pql x7_stage2.py X7Stage2
```

All scenes at 1080p60, then join them:

```bash
python build_full.py 1080p60
```

To regenerate the cached fit (needs the full lcmi.py stack: scipy, pandas, scikit-learn, joblib, matplotlib):

```bash
python precompute.py
```
