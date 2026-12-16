# Context-grounded demo

The presentation demo accepts a PDF, pasted reference text, or a web-search question.
Gemini generates standalone claims using that context; the local verifier checks
retrieved passages for every claim. The interface returns PASS/BLOCK with excerpts
and physical page links for PDFs. Google Search is available through
`/v1/demo/web` and the **Google Search** tab.

## Start

The latest presentation demo uses Docker and the verified retained ANLI candidate.
With Docker Desktop running and the local artifacts available, run:

```powershell
docker compose build guardrail-api
.\start_candidate_demo.ps1
```

Open http://127.0.0.1:8000/. Confirm `/health` reports
`/app/candidate-model/deberta_fp32.onnx`. Rebuild after pulling code updates.
The native `start_deberta_optimized_demo.ps1` launcher selects the earlier voice
checkpoint. Check CURRENT_STATE.md for artifact requirements; weights are not
included in Git.

## Experimental ANLI candidate (local Docker)

The experimental candidate can be served on the same local port using a
read-only model mount. Export verification must exist first:

```powershell
.\venv\Scripts\python.exe export_retained_demo_candidate.py
.\start_candidate_demo.ps1
```

Run the exporter only once; it preserves completed exports. If the verified
artifact is already present, run just `start_candidate_demo.ps1`.
Open http://127.0.0.1:8000/ and refresh. `/health` identifies the candidate as
`/app/candidate-model/deberta_fp32.onnx`. The threshold remains 0.50.

Return to the earlier Docker checkpoint with:

```powershell
.\restore_default_demo.ps1
```

The experimental classifier scored 41/48 on the reviewed two-document lecture
test, with three false PASS and four false BLOCK decisions. It also reduced
ANLI BLOCK recall, so this local demo activation does not mean it passed the
original primary selection rule or is ready for production. Earlier PDF-workflow
and Docker latency benchmarks describe the previous checkpoint, not this one.
The native launcher still selects the earlier checkpoint.

## Reference text

Select **Reference text**, paste up to 8,000 characters, enter a question,
select a Gemini model and click **Generate & verify**. The reference and question
are sent to Gemini. `/v1/demo/text` requests structured claims, retrieves up to
three passages per claim and verifies them individually. Evidence is labelled
Reference text; no fictional PDF page numbers or source URLs are displayed.

## Google Search

Select **Google Search**, enter a question, and generate an answer using a
search-capable Gemini model. The server fetches cited public pages and checks
claims against their text. Provider citation labels alone are not verification.
Unavailable or missing evidence can produce an unverified result. Search access
and quota depend on the configured Google account/model; API keys stay on the
server. Local manual PDF/reference checks do not use this route.

## PDF

Select **PDF document**, upload a text-based PDF (12 MB / 150 pages maximum),
and ask a question. The document and question are sent to a PDF-capable Gemini
model. `/v1/demo/pdf` generates structured claims and attaches retrieved page
evidence. Scanned diagrams are not read; physical PDF pages can differ from
printed slide numbers.

## Local checks

In either input mode, select **Check my own answer locally** to enter an answer
instead of requesting generation. This does not call Gemini or require its key.
The model selector and question are hidden. `/?mode=pdf&manual=1` opens local PDF
mode directly. Reference text mode is the default; `/?manual=1` opens local text
mode. Existing `/v1/guardrail` and `/v1/demo` contracts remain available.

## Results and limitations

A claim passes if at least one retrieved passage has entailment score >= 0.5.
Checking stops for a claim once a passage passes; untested passages are not labelled or shown as checked evidence. BLOCK claims still require checking every retrieved candidate.
The answer passes only when every checked claim passes. An abstention contains
no factual claims to classify. BLOCK indicates missing or conflicting support,
not necessarily falsehood. Blocked drafts remain visible for demo inspection.

Lexical retrieval can miss evidence. Model scores can be wrong, including false
support for related passages. Each passage is checked independently; facts that
require combining pages may fail. Support scores are not truth guarantees.

Guardrail timing sums classification calls and excludes Gemini and retrieval.
Total server time includes server-side work, but is not a concurrent P99 result.

## Credentials

Copy .env.example to .env and add your own Gemini key. Credentials stay on the
server; only the selected context and question go to Google. Free text generation
can still have model/access/quota restrictions. This is a local demo without
public authentication or usage limits. Do not publicly deploy it unchanged.
