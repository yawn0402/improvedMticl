# Run from any directory. Forward optional flags such as --draws 2 --out results/smoke.
$ErrorActionPreference = 'Stop'
$oldPath = $env:PYTHONPATH
$oldUtf8 = $env:PYTHONUTF8
$oldMpl = $env:MPLCONFIGDIR
Push-Location -LiteralPath $PSScriptRoot
try {
    $paths = @($PSScriptRoot, "$PSScriptRoot/src")
    $deps = Join-Path (Split-Path $PSScriptRoot -Parent) '.mticl-check'
    if ((Test-Path "$deps/pytorch_lightning") -and ($env:CONDA_DEFAULT_ENV -ne 'mticl')) {
        $paths += $deps
    }
    if ($oldPath) { $paths += $oldPath }
    $env:PYTHONPATH = $paths -join [IO.Path]::PathSeparator
    $env:PYTHONUTF8 = '1'
    $env:MPLCONFIGDIR = "$PSScriptRoot/results/.mpl"
    python -B -u src/eval_prior_selection.py @args
    if ($LASTEXITCODE -ne 0) { throw "Evaluation failed ($LASTEXITCODE)" }
} finally {
    $env:PYTHONPATH = $oldPath
    $env:PYTHONUTF8 = $oldUtf8
    $env:MPLCONFIGDIR = $oldMpl
    Pop-Location
}
