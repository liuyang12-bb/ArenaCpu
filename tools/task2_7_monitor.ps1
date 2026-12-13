param(
    [string]$RunDirectory = "results/arena_baseline/crius_2000_cpu",
    [string]$Output = "results/task2_7/original_process/monitor.jsonl",
    [int]$IntervalSeconds = 60
)
$ErrorActionPreference = 'Stop'
$target = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Output)
$manifest = Join-Path $RunDirectory 'run.json'
$stdout = Join-Path $RunDirectory 'stdout.log'
$stderr = Join-Path $RunDirectory 'stderr.log'
$codec = [Text.UTF8Encoding]::new($false)
while (Test-Path -LiteralPath $manifest) {
    try { $run = Get-Content -Raw -Encoding utf8 -LiteralPath $manifest | ConvertFrom-Json }
    catch { Start-Sleep -Seconds 2; continue }
    if ($null -eq $run.simulator_pid) { Start-Sleep -Seconds 2; continue }
    $workers = @(Get-CimInstance -ClassName Win32_Process -Filter "ParentProcessId = $($run.simulator_pid)" |
        Where-Object { $_.Name -eq 'python.exe' } | Select-Object -ExpandProperty ProcessId)
    $processIds = @($run.launcher_pid, $run.simulator_pid) + $workers
    $proc = @(Get-Process -Id $processIds -ErrorAction SilentlyContinue |
        Select-Object Id,ProcessName,CPU,WorkingSet64)
    $round = @(Select-String -LiteralPath $stdout -Pattern 'Event-stream scheduling round:\s+(\d+)' |
        Select-Object -Last 1 -ExpandProperty Matches)
    $sample = [ordered]@{
        timestamp_utc = [DateTimeOffset]::UtcNow.ToString('o')
        active_processes = $proc
        simulator_process_pid = @($workers)
        last_started_round = if ($round.Count -gt 0) { [int]$round[0].Groups[1].Value } else { $null }
        stdout_bytes = (Get-Item -LiteralPath $stdout).Length
        stderr_bytes = (Get-Item -LiteralPath $stderr).Length
        exit_code = $run.exit_code
        evidence = 'measured'
    }
    [IO.File]::AppendAllText($target, ($sample | ConvertTo-Json -Compress -Depth 5) + [Environment]::NewLine, $codec)
    if ($null -ne $run.exit_code -or $proc.Count -eq 0) { break }
    Start-Sleep -Seconds $IntervalSeconds
}
