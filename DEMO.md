# Inline demo

Start the local server, then open http://127.0.0.1:8000/:

```powershell
$env:GUARDRAIL_MODEL = "nli-fast"
.\venv\Scripts\python.exe -m uvicorn app:app
```

## Ask the web

Choose a Gemini model, type a question, and select Search, answer & verify.
No reference text is required. The server enables Gemini's Google Search tool,
reads source URLs from Google's grounding metadata, and fetches up to four cited
public web pages. It extracts readable page text, retrieves matching passages,
and checks answer sentences with the local classifier. Generated answer text or
citation titles are never substituted for independently fetched evidence.

The result shows the answer, source URLs, retrieved excerpts and sentence-level
checks. PASS means the model found support for every checked sentence. BLOCK
means at least one sentence failed a check against retrieved text; it is not
proof of falsehood. UNVERIFIED means enough usable evidence was not available.
ABSTAIN means Gemini declined to answer. The draft remains visible for review.

Google Search support, quota and billing vary by model/project. A listed model
is not guaranteed to support search. If the API rejects the search tool, select
another model. If Google does not search or returns no citations, the draft is
UNVERIFIED; the app does not silently generate an unchecked PASS. Transient
provider errors receive limited retries. Google search suggestions, when
returned, are displayed in a sandboxed frame separately from evidence.

Source fetching does not run page JavaScript or bypass paywalls. It supports
readable HTML/text pages, validates public URLs and redirects, and limits source
sizes and fetch times. Some sites block retrieval. It is a bounded local-demo
fetcher, not a production crawler. Source text is capped at 100,000 characters
per page. Source text and uploads are not saved to disk. Gemini receives the
question; source pages are fetched by a separate session without the API key.

## Check lecture slides

### Local checks when Gemini quota is exhausted

Open http://127.0.0.1:8000/?mode=pdf&manual=1 and leave
**Check my own answer locally — no Gemini quota** selected. Upload the PDF and
write a short claim yourself or paste an earlier answer, then select
**Check slides locally**. This entry path does not call model discovery or
Gemini generation; it uses only the local health and PDF verification endpoints.
No API key is needed. Keep the local server running with the verifier you want
to evaluate. Use the review controls to label and save examples afterward.

For an incorrect example, alter a fact or reverse the roles, then check its
expected label yourself against the PDF. Human-written examples are useful for
verifier diagnostics but should not be reported as a measured Gemini error rate.
Uncheck the local option to return to Gemini-generated PDF answers when quota
is available. That mode sends the PDF/question to Google as described below.

PDF generation now uses a structured JSON schema: `status` plus up to 12
standalone factual `claims`. The server constructs the visible bullet answer
from those claims and sends the same claims to verification. It does not ask
Gemini for a separate prose answer, so extra prose cannot be displayed without
being checked. Generated claims bypass the old intro/bullet parsing rules;
those remain available for legacy pasted-answer requests.

Malformed JSON, extra fields, empty answer claims, introductory colon-ended
claims and inconsistent abstentions are rejected. If the selected model does
not support the requested schema, the provider error is shown; there is no
silent unstructured fallback. Schema compliance does not prove atomicity,
factual correctness, answer completeness or verifier accuracy. A valid factual
claim can still receive a false BLOCK from the classifier. This path has been
tested with mocked Gemini responses, not a new live request.

Select Check lecture slides, upload a text-based PDF, choose a Gemini model and
ask a question. Select Ask slides & verify. You no longer need to paste an answer.
The PDF and question are sent to Google's Gemini API as inline PDF data. The
answer is generated using the slides, without Google Search. This consumes your
Gemini generation/document quota and may incur charges under your project plan.

The local guardrail then checks the generated answer against extracted page
text from the same PDF. Evidence page numbers come from local extraction, not
page numbers claimed by Gemini. The selected model and generation time are
shown. If Gemini declines to answer, ABSTAIN is shown without classifying it as
a factual claim. Provider failures do not produce a PASS.

Expand a sentence's candidate passages to inspect original extracted text and
physical PDF page numbers. The PDF link uses a browser-local file object. This
app does not save uploads to disk or create persistent Files API uploads.
Google's handling of submitted data is governed by your Google API account.

Limits: 12 MB, 150 pages, 12 generated sentences/bullets per check. Invalid,
encrypted, empty-text and oversized PDFs are rejected before contacting Gemini.
The local verifier reads extracted text only, even if Gemini can interpret a
visual diagram. Diagram-only claims may therefore lack verifiable evidence.
Blank pages retain page positions; numbers are PDF pages, not slide labels.

The legacy API still accepts a pasted answer in /v1/demo/pdf for local testing;
that route skips generation when a nonempty answer is supplied. The browser
sends a question instead, so the full generation-and-verification flow is used.

## Evaluation limits

Coverage-topic retrieval is no longer tied to a complete introductory sentence.
It extracts the topic after include/cover/describe/discuss/will-learn verbs in
lecture-topic claims, normalizes supported singular/plural and multi-modal
spellings, and requires the distinctive topic terms in candidate text. This
prevents generic natural-interface pages from ranking for a multimodal-interface
claim merely because both mention interfaces. It ranks the whole extracted PDF
before selecting candidates; the result reports readable pages searched.
These remain lexical retrieval rules and can miss synonyms; they do not change
classification thresholds or guarantee PASS for a direct topic mention.

For recognized lecture/topic-coverage claims, passage ranking now prefers an
explicit occurrence of the named topic over an incidental related mention.
Singular/plural interface names and multi-modal/multimodal spelling are matched.
Among passages classified PASS, direct topic matches appear ahead of indirect
ones even if the latter have a higher model probability. The cards distinguish
**Direct topic match** from **Related passage**. These are relevance labels,
not factuality verdicts; a direct topic match can still be BLOCK. The candidate
count and model decision threshold are unchanged.

Simple category enumerations can now be decomposed into separately cited
membership claims. For example, a statement that prototypes can be categorized
into low-fidelity and high-fidelity prototypes produces two checks, each with
its own retrieved page. Both must pass for the answer to pass. Each check shows
the original compound sentence. Recognized category terms must occur in the
candidate passage before it can support the membership check. No absent
category is accepted just because the other category was found.

This rule handles a limited set of explicit enumeration forms, not arbitrary
cross-page reasoning. Statements with counts, exclusivity or negation are not
weakened into simple memberships. On reconstructed pages, both known types
passed, removing the high-fidelity page caused BLOCK, and adding an invented
zero-fidelity type caused BLOCK. The original lecture PDF still needs testing.

### Collect human-reviewed examples

After any slide or web result, expand **Review this check / create a test
example** below a statement. Read the actual source, select the right evidence
passage and choose the expected PASS/BLOCK verdict yourself. **Test & save
example** reruns the local classifier on that one pair and saves the result in
browser local storage. Editing the statement lets you create deliberately
incorrect cases without calling Gemini again. Re-saving the same source,
context and statement updates its existing record.

The bottom panel counts correct predictions, false PASS and false BLOCK cases.
Aim initially for five supported and five incorrect examples. These are a
diagnostic collection, not a representative held-out benchmark. Keep source
documents together when later splitting training and evaluation data.

**Download test set** exports `reviewed_slide_cases.jsonl` with the exact model
context/statement, human label (0=PASS, 1=BLOCK), original excerpt, page, source
group and current prediction. The PDF and API key are not in the export.
Excerpts remain in this browser until storage is cleared; download for backup.
Browser storage is local to the browser/profile/origin, not Git or the server.

Re-evaluate the downloaded set using the existing evaluator, for example:

```powershell
.\venv\Scripts\python.exe evaluate_semantics.py --backend nli-onnx --onnx guardrail_nli_dynamic_int8.onnx --data reviewed_slide_cases.jsonl --output reviewed_results_fast.json
```

Point `--data` to the actual downloaded file or copy it into the project folder.
Other verifier backends should receive the same pairs and human labels. This
feature collects comparisons; it does not retrain or improve model weights.

Lecture-coverage lists receive a narrow parsing treatment. A presentation intro
such as "Based on the lecture slides, the types of interfaces covered are:"
is excluded only when followed by a bullet list; the skipped intro is disclosed.
Title-only bullets inherit the coverage relation and are checked as "We will
learn [topic]." Joined title-only items are checked separately. A parenthesized
acronym is removed only if it matches the title's initials. Original answers,
list items, checked wording and original page excerpts remain available.
Substantive sentences and negations are not skipped by this rule.

On a reconstruction of the interface-list screenshot, all five listed topics
passed against the page-3 text. Adding the unsupported "Olfactory User Interface"
caused BLOCK. These are targeted regression checks, not general accuracy scores;
the original uploaded PDF has not been available for automated testing.

PDF excerpts are now normalized before inference: broken whitespace is joined,
soft hyphens and font-specific bullet artifacts are removed. Numbers, negation
and ordinary punctuation are preserved. The original extracted excerpt and PDF
page are retained for citations. Expand **Text cleaned for the model** inside an
evidence card to inspect the exact classifier input. Private-use glyphs may
contain meaningful symbols in unusual fonts; review the original when checking
mathematical or symbol-heavy slides. This is not OCR or semantic rewriting.

`check_slide_regression.py` evaluates a transcription of the reported hi-fi slide
against three supported paraphrases and three negated claims. The local result
was 3/6 raw versus 6/6 normalized, at the same decision threshold. This is a tiny
targeted regression, not an estimate of general accuracy. The original PDF was
not provided, so retry the actual uploaded slide after restarting the server.

Retrieval uses lexical ranking and can miss paraphrases. Sentence splitting is
heuristic, not atomic claim extraction. Each passage is checked independently;
reasoning that requires combining pages/sources may fail. A model verdict and
its support score are estimates, not proof that a source or answer is true.
Guardrail timing excludes retrieval, Google generation and browser overhead;
total server timing includes server-side work.

The reference-text form and manual text-reference mode have been removed from
the demo. Existing /v1/guardrail and legacy /v1/demo endpoints retain their
context-based contracts for existing callers and experiments. The CLI demo is
also retained. The normal browser flow uses /v1/demo/web or /v1/demo/pdf.

## Setup on another machine

Install requirements.txt, supply the model artifacts, and put your Gemini key
in .env as described in GEMINI_SETUP.md. The key is never sent to the browser.
Use this as a local demo; it has no public authentication or usage limits.
The Docker image includes the code and assets but not .env.

Google API references:
https://ai.google.dev/gemini-api/docs/google-search
https://ai.google.dev/api/generate-content

Web and PDF generation paths were verified with mocked provider responses; local evidence checks were also tested with a sample PDF.
A real Google Search-grounded generation is not yet verified for your account.
