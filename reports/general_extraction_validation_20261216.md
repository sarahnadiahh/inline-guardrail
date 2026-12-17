# General evidence extraction validation — 2026-12-16

The PDF and web workflows now share `evidence_passages.py`. Passage construction
uses document boundaries rather than names, URLs, expected verdicts, or NLI scores.

Changes:

- Preserve initials, common abbreviations, decimals, and numbered headings.
- Build bounded literal sentence, paragraph, section, and overlapping text spans;
  retain adjacent context for pronouns and keep the tail of long text searchable.
- Retain PDF page numbers and literal character offsets. HTML heading context is
  exposed as source spans, with visible paragraph/list/table records kept local.
- Retain a section's literal heading with later PDF sentence windows when within
  budget. Heading offsets and excerpt offsets refer to the original PDF page;
  retained headings are displayed for inspection without rewriting entity names.
- Retain useful repeated running headers/footers only from the same source page,
  with original coordinates. Copyright text is excluded. No filename-based subject
  guesses or replacements of pronouns/entities are performed.
- Normalize source-grounded unique full/short name forms only in model inputs,
  preserving displayed claims/excerpts and logging mappings. Shared short forms
  are not merged. Unestablished conflicting full-name identities are UNVERIFIED
  before NLI rather than allowed to borrow a different person's evidence. Initial
  compatibility is not used to invent an expanded middle name.
- Retain sibling main/article regions rather than selecting only the largest.
- Resolve explicit HTML rowspan/colspan relationships into row-local fields,
  retaining original cell coordinates. Row spans stop at row-group boundaries;
  blank cells are never filled from preceding rows without an explicit span.
- Rank claim coverage and anchored numeric details; use source record labels
  without filmography-specific predicate matching.
- Include missing numeric details in the existing bounded source-discovery hint.
  Classifier BLOCK alone still does not trigger repeated searches.
  Selected-evidence numeric gaps are retained even when the number appears in
  unrelated page text. Source-local record preferences cannot suppress an
  independent source documenting a different detail about the same subject.
- Permit bounded joint evidence from adjacent PDF slides sharing a topic heading.
  Both original page excerpts and page links are retained. Oversized joint proofs
  are skipped intact. Contained single-page excerpts cannot overrule a joint
  proof covering a strict superset of claim terms; this is decided before NLI.

Validation:

- 235 automated tests passed, including nineteen cross-format structural tests
  and twelve merged-table tests (shared cells, multi-level headings, blank cells,
  row groups, independent tables, malformed spans, and optional closing tags),
  plus eleven PDF-continuation tests. The PDF UI test checks links to both pages.
  The full suite also includes the shared source-faithful generation-policy test.
  Twenty-one name-matching tests cover distinct identities, shared short forms,
  wrapped names, initials, possessives, negation, qualifiers, source isolation,
  unchanged displayed claims, and unsupported-person identity handling.
  Person matching now requires attached biographical language; event titles,
  organizations, products and date ranges alone do not establish person identity.
  An event-date integration test confirms normal verification is reached without
  the erroneous full-name warning. This is a regression fix, not a new accuracy estimate.
  Web shortlists now favor passages adding uncovered claim details over overlapping
  copies. Missing nonnumeric relations in selected passages also trigger the existing
  single bounded discovery round, even if the words occur in unrelated page content.
  Discovery requests explicitly distinguish event dates from publication or venue
  opening dates. The original draft, source provenance and classifier threshold remain
  unchanged; lexical coverage is a discovery hint, never a support guarantee.
  Table model inputs now order fields by column-label relevance to the claim,
  preserving all cells and headings. No entity or numeric value is changed.
  The observed Park Chung Hee presidency claim changed from BLOCK (0.0849) to
  PASS (0.9160); a fourth-president control remained BLOCK (0.1494).
  This development example is not held-out accuracy. A correctly worded rank-by-
  tenure claim still failed, documenting a remaining table reasoning limitation.
  Complete sentence windows now extend to five sentences within the existing word
  budget. PDF retrieval reserves a complete window when clipped spans otherwise
  fill the shortlist at equal lexical coverage. On the observed Chopin list,
  six of seven supported genre claims passed; ballads remained a false BLOCK.
  The unsupported operas control remained BLOCK. These are development checks,
  not an independent accuracy estimate; no claim or threshold was rewritten.
  Sentence boundaries also recognize bullet-prefixed statements, including a
  replacement glyph at a sentence start. On the observed chemistry PDF this
  corrected the electron and mass-spectrometer examples; proton and ion claims
  remained false BLOCKs. Reversed-charge controls remained BLOCK with this fix.
  A more aggressive atomic-shortlist experiment introduced a false PASS and was
  discarded. No word-splitting guesses or chemistry-specific rules were deployed.
  A conservative web subject filter rejects gross subject mismatches before the
  bounded shortlist is formed, while preserving the original record-identity audit.
  It recognizes named subjects before explicit predicates and group-membership
  subjects. Source headings count; citation titles, URLs and grounding prose do not.
  It requires some literal subject overlap, not full-name repetition or agreement
  with claimed values. With no eligible evidence the result is UNVERIFIED and the
  existing single discovery round targets missing terms. Tests cover unrelated
  member lists, contrary member lists and relevant source selection. All eleven
  existing real-source scenarios retained expected results. No live Gemini search
  was used to measure the reported BTS example; retrieval can still be incomplete.
  Web generation now explicitly discourages joining independent facts. A narrow
  compound-clause parser adds fact checks for explicit named-subject clauses linked
  by while/because/after, retaining the original relationship as a required check.
  Quoted, reported, modal, negative, conditional and ambiguous clauses stay intact.
  The observed Alpha Drive One example produces two PASS fact checks while its
  original compound check remains BLOCK; this is diagnostic, not a claimed full
  correction. Passing parts cannot override an unverified causal/temporal link.
  Alternative discovery excludes already inspected exact URLs before applying
  its four-source budget, so repeated citations cannot hide a new fifth result.
  The search prompt lists inspected URLs and requests different pages. A route
  regression test verifies new evidence is fetched once, original prose stays
  unchanged, and the original four sources remain available. This does not
  guarantee Gemini returns a better source; no live provider call was made.
  A direct fetch of the One Direction Wikipedia page exceeded the existing
  source-size/time bound. No bypass or increased download budget was introduced.
  Named editions are now disambiguated using literal source title/heading text.
  Fallback paragraphs retain their containing section heading. The source HTML
  document title is extracted independently of provider citation metadata, so a
  1964 article cannot borrow a Tokyo 2020 label from search. Ordinary disputed
  dates remain eligible for NLI; numeric agreement is not a support override.
  A direct check of the actual JOC Tokyo 1964 page excludes it for both reported
  Tokyo 2020 claims (UNVERIFIED with zero verifier calls when it is the sole
  source). This confirms exclusion, not successful live Tokyo 2020 discovery.
  PDF continuation retrieval now recognizes function headings and explicit
  caller/callee transitions across adjacent pages within the same word budget.
  Function bundles require the named functions in the claim; explicit directed
  call assertions must match the source call edge. A different function mention
  alone never establishes a transition. The observed IP input claim passes with
  pages 27 and 28 together (0.8641). Wrong-callee, reversed-call and skipped-check
  controls remain BLOCK. Initial unconstrained bundling produced false PASSes
  on these controls and was not deployed. This is an observed development check,
  not a new held-out accuracy result; single-page NLI limitations remain.
  The earlier eleven cross-format scenarios still matched their expected results
  after name consistency was enabled, including member lists and initialled names.
- Google Search and local PDF JavaScript UI checks passed.
- Eleven local verification requests across six real documents/pages matched
  their expected outcomes. These include three PDFs (Bach narrative, labor-history
  bullets, interface lists) and three web pages (official event biography, member
  roles, dated catalogue). Incorrect history-date, member-role, and appearance-role
  controls remained BLOCK. The previously reported date claim was retrieved from
  the official page's event sentence instead of a profile caption.
- Three additional requests checked a seventh source page containing merged
  filmography cells. The reported title/year/main-role/character claim passed
  against the single resolved row; changed-role and changed-character controls
  remained BLOCK. No release status was invented from a missing table symbol.
- The catalogue request expanded into four independent appearance checks. Request
  counts and claim counts therefore differ. These smoke scenarios are development
  checks, not a new held-out accuracy estimate or evidence of model superiority.
- Five SSD/LFS development requests from an eighth document checked two supported
  multi-page claims (pages 7–8 and 12–13), two contradictory controls, and a claimed
  SSD performance benefit not established by the lecture. The two supported claims
  passed and the other three requests remained BLOCK. Joint evidence is not an
  automatic license to synthesize causation or treat a source question as proof.
- The Telemann full-name claim passed with its literal source section heading;
  its negated version remained BLOCK. The eleven earlier cross-format development
  requests were repeated without changed expected outcomes. These are regression
  checks on observed cases, not fresh model-accuracy estimates.
- A pronoun-based Köthen claim passed with the same page's repeated Bach running
  title. A changed-place control remained BLOCK, and the Telemann case still passed.
- Both supplied full-name Bach/Handel claims passed after source-name alignment.
  An altered-negation control remained BLOCK. A different full name sharing Bach
  was UNVERIFIED. These checks use observed lecture statements, including their
  wording about Voyager II; no independent historical verification is claimed.
- A band discography listing alone did not establish an album's track count.
  With a readable independent report explicitly stating all 12 tracks, the count
  claim passed (99.46%); a 13-track control remained BLOCK. Mocked route tests
  confirm one bounded additional discovery round retains the original answer.
  No live Gemini search success rate or new held-out accuracy is claimed.

The DeBERTa weights, label mapping, and 0.50 threshold are unchanged. The retained
ANLI candidate remains experimental. Incorrect-year acceptance is a known model
weakness and is not resolved by better extraction. OCR, inaccessible pages,
JavaScript-only content, ambiguous source structure, and NLI errors remain limits.
The previous frozen classifier evaluations and earlier latency measurements must
not be relabelled as results for this updated retrieval pipeline.
