# Render every scene (covers, overview s1–s7, explainer x1–x8), join the two narrated videos, rebuild the page.
# Usage: .\render_all.ps1 [-Quality l|m|h|k]      (run `python tts.py` first if any narration changed)
param([ValidateSet("l", "m", "h", "k")][string]$Quality = "h")

$folder = @{ l = "480p15"; m = "720p30"; h = "1080p60"; k = "2160p60" }[$Quality]
$scenes = @(
    @(".", "credits.py", "CoverOverview"), @(".", "credits.py", "CoverExplainer"), @(".", "credits.py", "BackCover"),
    @(".", "s1_background.py", "S1Background"), @(".", "s2_gwr_mgwr.py", "S2GWR"),
    @(".", "s3_ml_explain.py", "S3MLExplain"), @(".", "s4_mi_cmi.py", "S4MICMI"),
    @(".", "s5_ridge_residual.py", "S5Ridge"), @(".", "s6_ksg.py", "S6KSG"),
    @(".", "s7_reconstruction.py", "S7Reconstruction"),
    @("lcmi_explainer", "x1_setup.py", "X1Setup"), @("lcmi_explainer", "x2_theory.py", "X2Theory"),
    @("lcmi_explainer", "x3_ridge.py", "X3Ridge"), @("lcmi_explainer", "x4_ksg.py", "X4KSG"),
    @("lcmi_explainer", "x5_search.py", "X5Search"), @("lcmi_explainer", "x6_stage1.py", "X6Stage1"),
    @("lcmi_explainer", "x7_stage2.py", "X7Stage2"), @("lcmi_explainer", "x8_benchmark.py", "X8Benchmark")
)

Push-Location $PSScriptRoot
try {
    foreach ($s in $scenes) {
        Write-Host "== $($s[2]) ==" -ForegroundColor Yellow
        Push-Location $s[0]
        manim "-q$Quality" $s[1] $s[2]
        $ok = $LASTEXITCODE -eq 0
        Pop-Location
        if (-not $ok) { throw "render failed: $($s[2])" }
    }
    python build_videos.py $folder
    if ($LASTEXITCODE -ne 0) { throw "build_videos failed" }
    if ($folder -eq "1080p60") { python make_page.py }
}
finally {
    Pop-Location
}
