$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
# Verify the password gate before opening a public tunnel. Never expose app:app.
& (Join-Path $PSScriptRoot 'venv\Scripts\python.exe') -c "import json,requests; from pathlib import Path; s=json.loads(Path('.local-share/access.json').read_text(encoding='utf-8-sig')); a=requests.get('http://127.0.0.1:8010/health',timeout=10); assert a.status_code==401,'Password protection is not active'; b=requests.get('http://127.0.0.1:8010/health',auth=(s['username'],s['password']),timeout=15); assert b.status_code==200 and b.json().get('model_loaded'),'Start the protected server first'; print('Protected server verified.')"
if ($LASTEXITCODE -ne 0) { throw 'Protected server check failed. Run restart_shared_server.ps1 first.' }
$tunnelState = Get-Content -LiteralPath '.local-share\processes.json' -Raw | ConvertFrom-Json
$previousTunnelLog = ''
if (Test-Path -LiteralPath '.local-share\tunnel.err.log') {
    $previousTunnelLog = '' + (Get-Content -LiteralPath '.local-share\tunnel.err.log' -Raw)
}
if ($tunnelState.tunnel_pid -and $tunnelState.tunnel_started) {
    $oldTunnel = Get-Process -Id $tunnelState.tunnel_pid -ErrorAction SilentlyContinue
    if ($oldTunnel -and [Math]::Abs(($oldTunnel.StartTime.ToUniversalTime()-[DateTime]::Parse($tunnelState.tunnel_started).ToUniversalTime()).TotalSeconds) -lt 2) {
        if ($oldTunnel.ProcessName -ne 'cloudflared') { throw 'Recorded tunnel identity changed.' }
        if ($previousTunnelLog -notmatch 'Unauthorized: Tunnel not found|provisioning failed') {
            # Keep an existing session instead of destroying it to request a new URL.
            & (Join-Path $PSScriptRoot 'venv\Scripts\python.exe') -c "import re,sys,requests; from pathlib import Path; u=Path('.local-share/url.txt').read_text().strip(); assert re.fullmatch(r'https://[a-z0-9-]+\.trycloudflare\.com',u); exec('try:\n r=requests.get(u+\'/health\',timeout=8)\n sys.exit(0 if r.status_code==401 else 1)\nexcept requests.RequestException:\n sys.exit(1)')"
            if ($LASTEXITCODE -eq 0) {
                Write-Output "Existing demo URL: $((Get-Content -LiteralPath '.local-share\url.txt' -Raw).Trim())"
                Write-Output 'Tunnel is already working. No restart or new tunnel request was made.'
            } else {
                Write-Output 'An existing tunnel is still running. It may be reconnecting or waiting for DNS; no new tunnel request was made. Try its URL again shortly.'
            }
            return
        }
        try {
            $oldTunnel.Kill()
        } catch {
            # The launcher can exit automatically when its worker is stopped.
            # Only ignore that exact race; permission and other errors still fail.
            if (-not $oldTunnel.HasExited) { throw }
        }
        $oldTunnel.WaitForExit(10000) | Out-Null
    }
}
if ($previousTunnelLog -match 'provisioning failed with status 429') {
    $sinceRejection = ([DateTime]::UtcNow - (Get-Item -LiteralPath '.local-share\tunnel.err.log').LastWriteTimeUtc).TotalSeconds
    if ($sinceRejection -lt 300) {
        $waitMinutes = [Math]::Ceiling((300-$sinceRejection)/60)
        Write-Output "Cloudflare recently rejected a tunnel request. Wait about $waitMinutes minute(s), then run this script once. No request was sent."
        Write-Output 'This five-minute local cooldown does not guarantee that Cloudflare will accept the next request.'
        return
    }
}
if (Test-Path -LiteralPath '.local-share\tunnel.err.log') {
    Copy-Item -LiteralPath '.local-share\tunnel.err.log' -Destination '.local-share\tunnel.previous.err.log' -Force
}
$newTunnel = Start-Process -FilePath (Join-Path $PSScriptRoot '.local-share\cloudflared.exe') -ArgumentList @('tunnel','--url','http://127.0.0.1:8010','--no-autoupdate','--protocol','http2') -WorkingDirectory $PSScriptRoot -WindowStyle Hidden -RedirectStandardOutput (Join-Path $PSScriptRoot '.local-share\tunnel.out.log') -RedirectStandardError (Join-Path $PSScriptRoot '.local-share\tunnel.err.log') -PassThru
$tunnelState | Add-Member -NotePropertyName tunnel_pid -NotePropertyValue $newTunnel.Id -Force
$tunnelState | Add-Member -NotePropertyName tunnel_started -NotePropertyValue $newTunnel.StartTime.ToUniversalTime().ToString('o') -Force
$tunnelState | ConvertTo-Json | Set-Content -LiteralPath '.local-share\processes.json' -Encoding UTF8
for ($attempt=0; $attempt -lt 25; $attempt++) {
    Start-Sleep -Seconds 2
    $tunnelLog = Get-Content -LiteralPath '.local-share\tunnel.err.log' -Raw -ErrorAction SilentlyContinue
    if ([string]::IsNullOrEmpty($tunnelLog)) { continue }
    if ($tunnelLog -match 'provisioning failed with status 429') {
        Write-Output 'Cloudflare rejected the temporary tunnel request (HTTP 429). Your protected server still works. Wait at least five minutes before trying once more. This is not a Gemini quota error. No replacement URL was created.'
        return
    }
    $urlMatch = [regex]::Match($tunnelLog,'https://[a-z0-9-]+\.trycloudflare\.com')
    if ($urlMatch.Success) {
        $urlMatch.Value | Set-Content -LiteralPath '.local-share\url.txt' -Encoding ASCII
        Write-Output "New demo URL: $($urlMatch.Value)"
        Write-Output 'Your saved username/password remain unchanged. Use the new URL.'
        exit
    }
    if ($newTunnel.HasExited) { throw 'Cloudflare tunnel exited before creating a URL. Your protected server is unaffected. Check .local-share\tunnel.err.log.' }
}
Write-Output 'Tunnel is still starting. Check .local-share\tunnel.err.log for the new URL.'
