# Render all seven rLCMI scenes. Usage: .\render_all.ps1 [-Quality l|m|h|k]
param([ValidateSet("l", "m", "h", "k")][string]$Quality = "l")

$scenes = @(
    @("s1_background.py", "S1Background"),
    @("s2_gwr_mgwr.py", "S2GWR"),
    @("s3_ml_explain.py", "S3MLExplain"),
    @("s4_mi_cmi.py", "S4MICMI"),
    @("s5_ridge_residual.py", "S5Ridge"),
    @("s6_ksg.py", "S6KSG"),
    @("s7_reconstruction.py", "S7Reconstruction")
)

Push-Location $PSScriptRoot
try {
    foreach ($s in $scenes) {
        Write-Host "== $($s[1]) ==" -ForegroundColor Yellow
        manim "-q$Quality" $s[0] $s[1]
        if ($LASTEXITCODE -ne 0) { throw "render failed: $($s[1])" }
    }
}
finally {
    Pop-Location
}
