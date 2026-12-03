param(
    [string]$Python = 'C:\Users\Thinkpad\miniconda3\envs\camera\python.exe',
    [string]$OutputRoot = 'D:\20261116_mer3_white_timeseries',
    [double]$DurationMinutes = 300,
    [double]$ExposureMs = 20,
    [double]$GainDb = 0,
    [string]$BlackLevel = '',
    [string]$PowerOnUtc = '',
    [string]$ApertureLabel = 'fully open; ring F1.4 (manual, not measured)',
    [string]$FocusNote = 'unchanged; absolute ring position not recorded',
    [string]$AssemblyNote = 'not moved during this time series; earlier history not inferred',
    [switch]$PlanOnly
)
$ErrorActionPreference = 'Stop'
$scriptPath = Join-Path $PSScriptRoot 'capture_mer3_white_timeseries.py'
if (!(Test-Path -LiteralPath $Python -PathType Leaf)) { throw "Missing conda Python: $Python" }
if ($PlanOnly) {
    & $Python -B $scriptPath plan --duration-minutes $DurationMinutes
    if ($LASTEXITCODE -ne 0) { throw 'Capture plan failed' }
    exit
}
# A unique directory per stream; logs remain available after SSH disconnects.
$stamp = [DateTime]::UtcNow.ToString('yyyyMMddTHHmmss_fffffffZ')
$run = Join-Path $OutputRoot ('run_' + $stamp)
$logs = Join-Path $OutputRoot 'logs'
New-Item -ItemType Directory -Path $logs -Force | Out-Null
$stdout = Join-Path $logs ($stamp + '.stdout.log')
$stderr = Join-Path $logs ($stamp + '.stderr.log')
$arguments = @('-u', '-B', $scriptPath, 'capture', '--output', $run,
    '--duration-minutes', $DurationMinutes.ToString([cultureinfo]::InvariantCulture),
    '--exposure-ms', $ExposureMs.ToString([cultureinfo]::InvariantCulture),
    '--gain-db', $GainDb.ToString([cultureinfo]::InvariantCulture),
    '--aperture-label', $ApertureLabel, '--focus-note', $FocusNote, '--assembly-note', $AssemblyNote,
    '--stdout-log', $stdout, '--stderr-log', $stderr)
if ($BlackLevel -ne '') { $arguments += @('--black-level', $BlackLevel) }
if ($PowerOnUtc -ne '') { $arguments += @('--power-on-utc', $PowerOnUtc) }
# Win32_Process.Create accepts a Windows command line: quote strings explicitly.
# These arguments do not end with a backslash; reject embedded quotes to avoid ambiguity.
$quoted = foreach ($argument in $arguments) {
    if ([string]$argument -match '"|[\r\n]') { throw 'Quotes/newlines are not allowed in launch arguments' }
    '"' + [string]$argument + '"'
}
# Start-Process children were observed to die with the OpenSSH job on this host.
# WMI creates the child outside that job. No service/task/power-policy change.
$startup = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{ShowWindow=[uint16]0}
$commandLine = '"' + $Python + '" ' + ($quoted -join ' ')
$created = Invoke-CimMethod -ClassName Win32_Process -MethodName Create `
    -Arguments @{CommandLine=$commandLine; ProcessStartupInformation=$startup; CurrentDirectory=$PSScriptRoot}
if ($created.ReturnValue -ne 0) { throw "Win32_Process.Create failed: $($created.ReturnValue)" }
$result = [ordered]@{pid=$created.ProcessId; output=$run; stdout=$stdout; stderr=$stderr;
    status_file=(Join-Path $run 'capture_manifest.json'); stop_file=(Join-Path $run 'STOP');
    note='Dispatched only. Verify status_file, new frames and process; process creation does not prove acquisition.'}
$result | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $logs ($stamp + '.launch.json')) -Encoding UTF8
$result | ConvertTo-Json
