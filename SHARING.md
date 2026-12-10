# Temporary remote demo

The shared entry point is `shared_demo:app`, bound to `127.0.0.1:8010`.
It loads the existing verified ONNX checkpoint and protects every HTTP route
with a separate demo username/password. This does not change the normal
`app:app` entry point. Only expose the shared entry point through a tunnel.

Local credentials are generated in `.local-share/access.json`, excluded from
Git along with tunnel binaries, process records and logs. Send your friend
the temporary HTTPS URL and these demo credentials privately. Do not send your
Gemini key. Use HTTPS for the shared login; Basic authentication encodes rather
than encrypts credentials itself. The tunnel provides transport encryption.

The host laptop must remain awake and online. All generated answers use the
host's Gemini quota; the friend's supplied reference/PDF and question may be
sent to Google. Manual checks do not use Gemini. Do not share the link/password
beyond the intended tester. This is temporary demo access, not production hosting.

Run `stop_shared_demo.ps1` to stop the recorded tunnel and shared server.
It checks process identity and start time and does not stop the normal demo.
Stopping the tunnel makes its link unavailable. Browser login may stay cached
until the browser is closed; use a private window for testing.

Cloudflare Quick Tunnels provide an ephemeral URL for testing, without an account:
https://developers.cloudflare.com/tunnel/get-started/quick-tunnels/
The downloaded cloudflared executable was verified against the official GitHub
release asset's SHA256 digest before use.
