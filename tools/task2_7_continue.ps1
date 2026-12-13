param(
    [Parameter(Mandatory)][string]$ArenaPython,
    [string]$ArenaCheckout = 'repos/arena',
    [int]$PollSeconds = 45
)

$ErrorActionPreference = 'Stop'
$project = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$arena = (Resolve-Path $ArenaCheckout).Path
$python = (Resolve-Path $ArenaPython).Path
Set-Location -LiteralPath $project
$result = Join-Path $project 'results/task2_7'
$native = Join-Path $project 'results/arena_baseline/crius_2000_cpu/run.json'
$warm = Join-Path $project 'data/cpu_benchmark/224x224/processed/warm_summary.json'
$control = Join-Path $result 'observer_process'
$launchRecords = Join-Path $control 'observer_launch.jsonl'
$fullOutput = Join-Path $result 'crius_2000_instrumented'
$refOutput = Join-Path $result 'crius_2000_ref'

function Invoke-ExperimentPython {
    param([string[]]$PythonArguments)
    & $python @PythonArguments
    if ($LASTEXITCODE -ne 0) { throw "Python failed ($LASTEXITCODE): $($PythonArguments -join ' ')" }
}

function Start-ArenaObservation {
    param([string]$Mode, [string]$RunOutput)
    $argsList = @('-B', '-u', 'tools/run_arena_baseline.py', 'crius', '--rounds', '2000',
        '--arena', "`"$arena`"", '--run-dir', "`"$RunOutput`"", '--observe', $Mode)
    $started = [DateTimeOffset]::UtcNow.ToString('o')
    $p = Start-Process -FilePath $python -ArgumentList $argsList -WorkingDirectory $project `
        -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $control "$Mode.launcher.stdout.log") `
        -RedirectStandardError (Join-Path $control "$Mode.launcher.stderr.log")
    @{ pid=$p.Id; mode=$Mode; start_utc=$started; working_directory=$project; interpreter=$python; arguments=$argsList } |
        ConvertTo-Json -Depth 4 -Compress | Add-Content -LiteralPath $launchRecords -Encoding UTF8
    return $p
}

if (-not (Test-Path -LiteralPath $native)) { throw 'Start the detached native run first.' }
if ((Test-Path -LiteralPath $refOutput) -or (Test-Path -LiteralPath $fullOutput) -or
    (Test-Path -LiteralPath $control)) { throw 'Observer output exists. Inspect it before starting another run.' }
New-Item -ItemType Directory -Path $control | Out-Null
$missingProcessChecks = 0
while ($true) {
    try { $state = Get-Content -Raw -Encoding UTF8 -LiteralPath $native | ConvertFrom-Json }
    catch { Start-Sleep -Seconds 2; continue }
    if ($null -ne $state.exit_code -and $state.exit_code -ne 0) { throw "Native run failed with $($state.exit_code)." }
    if ($state.exit_code -eq 0 -and (Test-Path -LiteralPath $warm)) { break }
    if ($null -eq $state.exit_code) {
        if (Get-Process -Id $state.launcher_pid -ErrorAction SilentlyContinue) { $missingProcessChecks = 0 }
        else { $missingProcessChecks += 1 }
        if ($missingProcessChecks -ge 3) { throw 'Native launcher exited without an exit code.' }
    }
    Start-Sleep -Seconds $PollSeconds
}

Invoke-ExperimentPython @('-B','tools/task2_7_validate.py','original')
$reference = Start-ArenaObservation -Mode 'reference' -RunOutput $refOutput
$observed = Start-ArenaObservation -Mode 'full' -RunOutput $fullOutput
Wait-Process -InputObject @($reference,$observed)
Invoke-ExperimentPython @('-B','tools/task2_7_validate.py','compare')
Invoke-ExperimentPython @('-B','tools/task2_7_demand.py')
$env:MPLCONFIGDIR = Join-Path $project '.matplotlib'
Invoke-ExperimentPython @('-B','tools/task2_7_figures.py')
Invoke-ExperimentPython @('-B','tools/task2_7_reports.py','all')
