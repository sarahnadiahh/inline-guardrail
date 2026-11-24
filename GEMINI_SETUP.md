# Connect Gemini to your guardrail

This terminal demo asks Gemini using a reference and forwards the resulting text
to your existing local API. Only PASS answers are printed as answers. BLOCK
answers are withheld. A Gemini abstention is reported separately, not counted as
a factual claim. Your classifier can make mistakes; PASS is not a truth guarantee.

1. Start your local API in the first PowerShell terminal:

   ```powershell
   $env:GUARDRAIL_MODEL = "nli-fast"
   .\venv\Scripts\python.exe -m uvicorn app:app
   ```

2. Create/copy an API key at https://aistudio.google.com/apikey.
   Open `.env` in this project folder and replace `PASTE_YOUR_KEY_HERE`:

   ```text
   GEMINI_API_KEY=PASTE_YOUR_KEY_HERE
   ```

   Save it. The file is excluded from Git. The script reads it automatically,
   even when launched from another folder. Its key takes priority over an old
   terminal environment variable. In a SECOND PowerShell terminal, run:

   ```powershell
   .\venv\Scripts\python.exe gemini_guardrail.py
   ```

   No additional package is required: the demo uses the existing `requests`.
   Each run sends your reference and question to Google's API, subject to your
   account's quota/billing. It does not control the Gemini browser tab.

3. Ask another question:

   ```powershell
   .\venv\Scripts\python.exe gemini_guardrail.py --question "Is the library open on Sundays?"
   ```

The default reference is the same short library example used in Swagger.
Use `--context-file reference.txt` to supply a UTF-8 reference of your own.
Keep it short: your guardrail processes at most 512 tokens per pair and can
truncate longer contexts. Gemini is instructed to produce one short sentence.

The default model follows Google's current quickstart (`gemini-4-hydrogen`). If
your account uses a different available model, pass `--model MODEL_ID`.
Provider errors and local API failures withhold the answer. The displayed latency
is guardrail processing time, not total time spent waiting for Gemini.

The integration now defaults to Google's REST `generateContent` endpoint:
https://aistudio.google.com/api-reference/generate-content.
The earlier Interactions endpoint remains available with `--api interactions`.
Transient HTTP 502/503/504 responses are retried twice (three attempts maximum).
Errors include Google's message with the configured key redacted. Automatic
retries do not guarantee availability; each retry is another provider request.

No live Gemini request has been verified as part of implementation; you must
provide your own key locally. Never commit keys or paste them into chat.
