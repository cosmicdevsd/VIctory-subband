# Every step of the CI workflow (.github/workflows/ci.yml, docs/ci.md), in its order, on this machine:
# run it before each commit. Stops at the first step that fails and says which.
#   scripts\ci.ps1          all of them
#   scripts\ci.ps1 -Quick   without the tests (rules, both clippy runs, documentation)
param([switch]$Quick)
$ErrorActionPreference = 'Stop'
Push-Location (Split-Path -Parent $PSScriptRoot)
try {
    $steps = @(
        @{ Name = 'Repository rules'; Run = { cargo test -p xtask --locked } },
        @{ Name = 'Clippy'; Run = { cargo clippy --workspace --all-targets --locked -- -D warnings } },
        @{ Name = 'Clippy, diagnostics build'; Run = { cargo clippy --workspace --all-targets --all-features --locked -- -D warnings } },
        @{ Name = 'Documentation'; Run = {
                $env:RUSTDOCFLAGS = '-D warnings -A rustdoc::private_intra_doc_links'
                try { cargo doc --workspace --no-deps --all-features --locked } finally { Remove-Item Env:RUSTDOCFLAGS }
            } }
    )
    if (-not $Quick) { $steps += @{ Name = 'Tests'; Run = { cargo test --workspace --locked } } }
    foreach ($step in $steps) {
        Write-Host "== $($step.Name)" -ForegroundColor Cyan
        & $step.Run
        if ($LASTEXITCODE -ne 0) { Write-Host "== FAILED: $($step.Name)" -ForegroundColor Red; exit 1 }
    }
    Write-Host '== CI passes here' -ForegroundColor Green
} finally { Pop-Location }
