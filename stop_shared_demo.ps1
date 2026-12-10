$ErrorActionPreference = 'Stop'
$sharedStatePath = Join-Path $PSScriptRoot '.local-share\processes.json'
if (-not (Test-Path -LiteralPath $sharedStatePath)) { Write-Output 'No recorded sharing session.'; exit }
$sharedState = Get-Content -LiteralPath $sharedStatePath -Raw | ConvertFrom-Json
foreach ($kind in @('tunnel','server','launcher')) {
    $recordedId = $sharedState."${kind}_pid"
    $recordedStart = $sharedState."${kind}_started"
    if (-not $recordedId -or -not $recordedStart) { continue }
    $sharedProcess = Get-Process -Id $recordedId -ErrorAction SilentlyContinue
    if ($sharedProcess -and [Math]::Abs(($sharedProcess.StartTime.ToUniversalTime() - [DateTime]::Parse($recordedStart).ToUniversalTime()).TotalSeconds) -lt 2) {
        $expectedExecutable = if ($kind -eq 'tunnel') { 'cloudflared' } else { 'python' }
        if ($sharedProcess.ProcessName -ne $expectedExecutable) { throw 'Recorded process identity changed; refusing to stop it.' }
        try {
            $sharedProcess.Kill()
        } catch {
            # The launcher can exit automatically when its worker is stopped.
            # Only ignore that exact race; permission and other errors still fail.
            if (-not $sharedProcess.HasExited) { throw }
        }
        Write-Output "Stopped shared-demo $kind."
    }
}
