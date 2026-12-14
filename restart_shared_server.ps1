$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$updatedAccess = Get-Content -LiteralPath '.local-share\access.json' -Raw -Encoding UTF8 | ConvertFrom-Json
if ([string]::IsNullOrWhiteSpace($updatedAccess.username) -or $updatedAccess.username.Contains(':') -or $updatedAccess.password.Length -lt 16) {
    throw 'Use a nonempty username without a colon and a password of at least 16 characters. The current server was not stopped.'
}
$sharedState = Get-Content -LiteralPath '.local-share\processes.json' -Raw | ConvertFrom-Json
foreach ($kind in @('server','launcher')) {
    $recordedId = $sharedState."${kind}_pid"
    $recordedStart = $sharedState."${kind}_started"
    if (-not $recordedId -or -not $recordedStart) { continue }
    $oldProcess = Get-Process -Id $recordedId -ErrorAction SilentlyContinue
    if ($oldProcess -and [Math]::Abs(($oldProcess.StartTime.ToUniversalTime()-[DateTime]::Parse($recordedStart).ToUniversalTime()).TotalSeconds) -lt 2) {
        if ($oldProcess.ProcessName -ne 'python') { throw 'Recorded server identity changed.' }
        try {
            $oldProcess.Kill()
        } catch {
            # The launcher can exit automatically when its worker is stopped.
            # Only ignore that exact race; permission and other errors still fail.
            if (-not $oldProcess.HasExited) { throw }
        }
        $oldProcess.WaitForExit(10000) | Out-Null
    }
}
$newProcess = Start-Process -FilePath (Join-Path $PSScriptRoot 'venv\Scripts\python.exe') -ArgumentList @('-m','uvicorn','shared_demo:app','--host','127.0.0.1','--port','8010') -WorkingDirectory $PSScriptRoot -WindowStyle Hidden -RedirectStandardOutput (Join-Path $PSScriptRoot '.local-share\server.out.log') -RedirectStandardError (Join-Path $PSScriptRoot '.local-share\server.err.log') -PassThru
$sharedState | Add-Member -NotePropertyName launcher_pid -NotePropertyValue $newProcess.Id -Force
$sharedState | Add-Member -NotePropertyName launcher_started -NotePropertyValue $newProcess.StartTime.ToUniversalTime().ToString('o') -Force
$sharedState.server_pid = $newProcess.Id
$sharedState.server_started = $newProcess.StartTime.ToUniversalTime().ToString('o')
$sharedState | ConvertTo-Json | Set-Content -LiteralPath '.local-share\processes.json' -Encoding UTF8
Write-Output 'Restarting with the saved login. The tunnel link stays the same; model loading may take a minute.'
for ($attempt=0; $attempt -lt 60; $attempt++) {
    Start-Sleep -Seconds 2
    $serverLog = Get-Content -LiteralPath '.local-share\server.err.log' -Raw -ErrorAction SilentlyContinue
    if ([string]::IsNullOrEmpty($serverLog)) { continue }
    $serverMatch = [regex]::Match([string]$serverLog,'Started server process \[(\d+)\]')
    if ($serverMatch.Success) {
        $actual = Get-Process -Id ([int]$serverMatch.Groups[1].Value) -ErrorAction SilentlyContinue
        if ($actual) {
            $sharedState.server_pid=$actual.Id
            $sharedState.server_started=$actual.StartTime.ToUniversalTime().ToString('o')
            $sharedState | ConvertTo-Json | Set-Content -LiteralPath '.local-share\processes.json' -Encoding UTF8
        }
    }
    if ($serverLog -match 'Application startup complete') { Write-Output 'Shared demo ready. Open the link in a new private browser window and use your saved login.'; exit }
    if ($serverLog -match 'Application startup failed|Error loading ASGI app') { throw 'Server startup failed. Check .local-share\server.err.log.' }
}
Write-Output 'Server is still loading. Check .local-share\server.err.log before opening the link.'
