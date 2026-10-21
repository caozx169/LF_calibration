$ErrorActionPreference = 'Stop'
$viewerRoot = $PSScriptRoot
$viewerUrl = 'http://127.0.0.1:8765'
$viewerPython = 'C:\Users\Thinkpad\miniconda3\envs\LFDips_0326\python.exe'
$viewerStatus = $null
try { $viewerStatus = Invoke-RestMethod "$viewerUrl/api/status" -TimeoutSec 2 } catch {}
if ($viewerStatus -and $viewerStatus.app_id -ne 'circle-depth-viewer-20261020') {
    throw 'Port 8765 belongs to another application.'
}
if (-not $viewerStatus) {
    Start-Process -FilePath $viewerPython -ArgumentList @("$viewerRoot\circle_depth_viewer.py") -WorkingDirectory $viewerRoot -WindowStyle Hidden -RedirectStandardOutput "$viewerRoot\viewer.stdout.log" -RedirectStandardError "$viewerRoot\viewer.stderr.log"
    for ($viewerAttempt = 0; $viewerAttempt -lt 40; $viewerAttempt++) {
        Start-Sleep -Milliseconds 500
        try { $viewerStatus = Invoke-RestMethod "$viewerUrl/api/status" -TimeoutSec 1; break } catch {}
    }
    if (-not $viewerStatus) { throw "Viewer failed to start. See $viewerRoot\viewer.stderr.log" }
}
Start-Process $viewerUrl
