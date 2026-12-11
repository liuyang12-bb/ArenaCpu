param(
    [string]$OutputFile = "data/cpu_benchmark/long_window/system_telemetry.jsonl",
    [string]$RunLock = "data/cpu_benchmark/long_window/.running",
    [ValidateRange(10, 300)][int]$IntervalSeconds = 30
)

# One read-only query per provider per interval. Avoid settings changes or vendor drivers.
$utf8 = [System.Text.UTF8Encoding]::new($false)
$outputPath = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutputFile)
while (Test-Path -LiteralPath $RunLock) {
    $sample = [ordered]@{
        timestamp_utc = [DateTimeOffset]::UtcNow.ToString("o")
        thermal_zones = @()
        processor_information = @()
        provider_errors = @()
        evidence = "measured"
    }
    try {
        $sample.thermal_zones = @(Get-CimInstance -ClassName Win32_PerfFormattedData_Counters_ThermalZoneInformation -ErrorAction Stop |
            Select-Object Name,Temperature,HighPrecisionTemperature,PercentPassiveLimit,ThrottleReasons)
    }
    catch {
        $sample.provider_errors += $_.Exception.Message
    }
    try {
        $sample.processor_information = @(Get-CimInstance -ClassName Win32_PerfFormattedData_Counters_ProcessorInformation -ErrorAction Stop |
            Where-Object { $_.Name -match '^0,\d+$|^_Total$' } |
            Select-Object Name,ProcessorFrequency,PercentPerformanceLimit,PerformanceLimitFlags,PercentProcessorPerformance)
    }
    catch {
        $sample.provider_errors += $_.Exception.Message
    }
    $line = $sample | ConvertTo-Json -Depth 5 -Compress
    [System.IO.File]::AppendAllText($outputPath, $line + "`n", $utf8)
    Start-Sleep -Seconds $IntervalSeconds
}
