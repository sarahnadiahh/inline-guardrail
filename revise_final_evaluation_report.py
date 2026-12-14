"""Preserve the submitted report and produce an evidence-qualified DOCX revision."""
import csv
import hashlib
import json
import io
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'reports/final_evaluation_review'
SOURCE = ROOT.parent/'Inline Guardrail Final Evaluation Report (1).docx'
NS = {'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
W = '{'+NS['w']+'}'


def text(paragraph):
    return ''.join(n.text or '' for n in paragraph.findall('.//w:t',NS))


def replace(paragraph, value):
    for child in list(paragraph):
        if child.tag != W+'pPr': paragraph.remove(child)
    run=ET.SubElement(paragraph,W+'r')
    node=ET.SubElement(run,W+'t');node.text=value


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    benchmark=json.loads((OUT/'benchmark_corrected.json').read_text(encoding='utf-8'))
    old_pdf=json.loads((ROOT/'training_runs/new_pdf_workflow_v1/report.json').read_text(encoding='utf-8'))
    with (ROOT/'heldout_eval_details.csv').open(encoding='utf-8-sig',newline='') as stream:
        heldout=list(csv.DictReader(stream))
    if len(heldout)!=40: raise ValueError('Expected 40 saved held-out observations')
    for field in ('base_pred','ft_pred'):
        if sum(r[field]==r['gold_label'] for r in heldout)!=35:
            raise ValueError('Saved held-out scores differ from submitted report; inspect manually.')
    path=OUT/'heldout_label_review.csv'
    if not path.exists():
        rows=[]
        for r in heldout:
            rows.append({'id':r['id'],'slice':r['slice'],'evidence':r['evidence'],
                'claim':r['claim'],'original_label':r['gold_label'],
                'reviewed_label':'','evidence_sufficient':'','source_pdf_page':'',
                'human_reviewed':'FALSE','notes':
                'Check quartets vs string quartets and unresolved He before accepting PASS.' if r['id']=='moz_para_04' else ''})
        with path.open('w',encoding='utf-8-sig',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    results=benchmark['results']
    successes=sum(r['success'] for r in results);errors=sum(r['errors'] for r in results)
    counts=[v['token_count'] for r in results for v in r['observations'] if 'token_count' in v]
    token_range=f'{min(counts)}–{max(counts)}' if counts else 'unavailable'
    replacements={
        'Inline Guardrail Microservice': 'Inline Guardrail Microservice — Evaluation Report (Reviewed Revision)',
        'The production-containerized':
            'This academic prototype was evaluated using a 40-pair PyTorch model comparison, a 36-case local PDF workflow evaluation, a separately reported 10-scenario web-demo audit, and Docker HTTP load measurements. The 40-pair comparison achieved 35/40 correct for both checkpoints under the existing labels, pending evidence/label review. The 36-case PDF evaluation achieved 33/36 correct, including one false PASS and two false BLOCKs. These finite samples do not establish zero hallucination leakage or production readiness.',
        'Classifier Model:':
            'Models must be distinguished: the reported PyTorch comparison names deberta_lecture_domain_run1; the deployed Docker ONNX artifact is training_runs/deberta_voice_run1/optimized/deberta_fp32.onnx (FP32). Both use DeBERTa-v3-small with order 0: contradiction, 1: entailment, 2: neutral. The per-example held-out CSV does not retain the evaluated checkpoint path/hash; its identity is reported by the original evaluation record rather than independently recoverable from that CSV.',
        'Untouched Evaluation Lecture PDFs:':
            'Evaluation lecture PDFs: 06_Japanese Colonization.pdf (32 pages), [COM] Week 4 Mozart 1.pdf (3 pages), and 13. Heuristic Evaluation.pdf (24 pages). These decks were newly supplied for evaluation, but have since been inspected and reused in diagnostic experiments. Do not describe subsequent tests on them as untouched independent final evaluation.',
        'Section 1:': 'Section 1: Model Comparison on 40 Curated Evidence–Claim Pairs (Labels Provisional)',
        'The pretrained cross-encoder':
            'The submitted experiment compares pretrained cross-encoder/nli-deberta-v3-small with a checkpoint reported as deberta_lecture_domain_run1 in PyTorch FP32 at a 0.50 entailment threshold. The curated set contains 40 pairs (20 PASS, 20 BLOCK under current labels). Some passages are rewritten or lack explicit subjects. All ground-truth judgments should be reviewed for support from the exact supplied evidence before interpreting errors as model failures. Preserve the original results and version any corrected dataset; do not silently replace labels or call this a randomized benchmark.',
        '*Note: Supported Paraphrase':
            'Single-class slice caution: supported paraphrase has 14 PASS labels and no BLOCK references; its observed accuracy is 11/14 (78.6%). Its reported macro-F1 is affected by class coverage and false BLOCK predictions. Prefer accuracy and error counts for such slices rather than comparing their macro-F1 directly with balanced slices.',
        'Zero Leaked Hallucinations':
            'Observed BLOCK performance: both models blocked all 20 BLOCK-labelled pairs in this particular 40-case set. This is not a guarantee of zero leakage. The separate 36-case PDF evaluation recorded one false PASS.',
        'Zero Out-of-Domain Regression:':
            'Paired comparison: the saved predictions show zero improvements and zero regressions between the two models on these 40 pairs (reported exact McNemar p = 1.0000). No difference was observed in this sample; this does not establish equivalence, preserved generalization across domains, or absence of overfitting.',
        'Sharp Bimodal Probability Separation:':
            'Score interpretation: the submitted results show high support scores for most accepted claims and low scores for the five PASS-labelled misses. Pronoun binding, added specificity, list structure and paraphrase are hypotheses for investigation, not established causes. Scores are model estimates, not calibrated probabilities of factual truth. In moz_para_04, the claim adds “string” to “quartets”; verify the label against the exact evidence before counting it as a false BLOCK.',
        'Section 2:': 'Section 2: Separate PDF Workflow Evaluations',
        'The containerized web application':
            'Two distinct PDF evaluations are reported. A saved 36-case, user-reviewed local extraction/retrieval evaluation used the corrected Docker /predict verifier and did not call Gemini. A separately submitted 10-scenario audit exercised the web application /v1/demo/pdf, including generated answers, abstention and input checks. Do not pool their denominators. Generated wording may change between calls. The 10-scenario values below are retained as submitted observations; the original raw response record was not available in this report revision.',
        'Perfect Upstream Extraction, Retrieval, and Citations':
            'Stage interpretation: successful text extraction and correct page counts establish processing completion, not perfect textual or diagram fidelity. Retrieving the annotated page is not the same as supplying a sufficient passage. Agreement with an expected page number is citation-location agreement, not semantic support. Human citation review remains necessary.',
        'Strict Zero-Hallucination Guardrail Behavior on P4:':
            'P4 is a reported false BLOCK on a supported answer. Missing context at a passage boundary is a possible contributor, but a correct page citation does not establish that this was the sole cause. Preserve the exact claim and checked excerpts before attributing the failure to truncation. A separate Eulsa Treaty reproduction also changed from BLOCK on the full page to PASS on its literal bullet, demonstrating sensitivity to the supplied context.',
        'Effective Abstention & Input Validation Routing:':
            'The submitted audit reports one successful Gemini abstention. Separately, the corrected JSON PDF-input audit confirmed five expected 400/422 responses without Gemini generation. Empty-question requests were rejected before generation; this does not establish robustness to all malformed input.',
        'Section 3:': 'Section 3: Corrected Docker HTTP Benchmark (Measured Token Counts)',
        'The production Docker container':
            f'The corrected benchmark reads token_count from /predict, checks the warmup response, and records per-request observations. A new run completed {successes} successful requests with {errors} errors, at concurrency 1, 4 and 8 (80 measured requests per level, excluding warmups). Actual paired input lengths were {token_range} tokens. This measures the deployed voice ONNX checkpoint, not the lecture-domain PyTorch checkpoint. Raw results are saved in benchmark_corrected.json.',
        '100% Reliability Under Load:':
            f'Observed reliability: {successes} successful requests and {errors} errors in this finite benchmark run. This is a short local experiment, not evidence of sustained uptime or production reliability.',
        'Sequence-Length Scaling:':
            'Length effects were not isolated in this benchmark. Comparisons with earlier short-input runs may also differ in warmup, system load and other conditions. Do not infer quadratic runtime scaling from two input lengths. Server timing includes tokenization, ONNX execution and postprocessing.',
        'Concurrency Operating Sweet Spot:':
            'Interpret concurrency using the revised table and raw observations. Each level was run once; the 99th percentile from 80 requests is a noisy tail estimate. Client semaphore waiting is excluded from individual request latency. Higher throughput with longer response times can indicate contention, but identifying its cause or benefits of replicas requires controlled measurements. Compare the measured latency explicitly with the proposal target rather than declaring the target met.',
        'The evaluation confirms':
            'The prototype demonstrates working source-grounded NLI verification, PDF evidence retrieval and containerized serving. Current results support an academic demonstration, with remaining false PASS and false BLOCK errors. They do not establish zero leakage, production readiness or fine-tuning superiority. The 40-pair comparison remains provisional pending label review; the saved 36-case PDF run provides a separate reproducible workflow result.',
        'Slide-Header Context Injection:':
            'Slide-header context: evaluate adding literal slide titles or surrounding source text to resolve omitted subjects. Do not replace pronouns with inferred names or introduce facts without preserving provenance. Test for new false PASS as well as corrected false BLOCK.',
        'Sentence-Aware Overlapping Chunking:':
            'Passage construction: the existing pipeline already includes word-overlap windows and some sentence candidates. Compare improved sentence/bullet boundaries and literal context against the unchanged baseline. Avoid claiming all failures arise from character cutoffs or that any proposed fix is already validated.',
        'Horizontal Replica Scaling:':
            'Deployment capacity: consider replica experiments only if required by the expected demo load. Measure CPU/memory use, repeated tail latency and errors first; no specific concurrency threshold for replica deployment has been established.',
    }
    with ZipFile(SOURCE) as original:
        source_xml=original.read('word/document.xml')
        namespaces=dict(value for _,value in ET.iterparse(io.BytesIO(source_xml),events=['start-ns']))
        for prefix,uri in namespaces.items():
            if not (prefix.startswith('ns') and prefix[2:].isdigit()):
                ET.register_namespace(prefix,uri)
        document=ET.fromstring(source_xml)
        body=document.find('w:body',NS)
        matched=[]
        for paragraph in body.findall('w:p',NS):
            old=text(paragraph)
            for prefix,new in replacements.items():
                if old.startswith(prefix): replace(paragraph,new);matched.append(prefix);break
        missing=set(replacements)-set(matched)
        if missing: raise ValueError(f'Unmatched report paragraphs: {missing}')
        tables=body.findall('w:tbl',NS)
        # Make the original failure hypotheses and citation/location scope explicit.
        for paragraph in document.findall('.//w:p',NS):
            old=text(paragraph)
            if old.startswith('Table 1C:'):
                replace(paragraph,'Table 1C: Five PASS-Labelled Misses (Ground Truth and Causes Require Review)')
            if old=='Primary Failure Trigger': replace(paragraph,'Possible contributor (requires controlled testing)')
            if old=='PDF Text Extraction': replace(paragraph,'PDF processing completion (not visual fidelity)')
            if old=='Page Citations': replace(paragraph,'Citation page-number agreement (not semantic support)')
            if 'sole miss (P4) caused by chunk-boundary truncation' in old:
                replace(paragraph,'4/5 PASS, 3/3 BLOCK, 1/1 ABSTAIN; P4 is a false BLOCK; truncation is a proposed cause.')
            if old=='Chunk truncation cut off "to Joseph II" at passage boundary (0.1% support score)':
                replace(paragraph,'Supported answer blocked; retain exact checked passages to test the proposed boundary/context cause.')
        # Replace performance table with the newly measured run, preserving row structure.
        table=tables[-1]
        for row, result in zip(table.findall('w:tr',NS)[1:],results):
            values=[str(result['conc']),f"{result['success']} / {benchmark['requests_per_level']}",
                str(result['errors']),f"{result['rps']:.2f}",f"{result['srv_p50']:.2f} ms",
                f"{result['e2e_p50']:.2f} ms",f"{result['e2e_p95']:.2f} ms",f"{result['e2e_p99']:.2f} ms"]
            for cell,value in zip(row.findall('w:tc',NS),values): replace(cell.find('w:p',NS),value)
        heading=next(p for p in body.findall('w:p',NS) if text(p).startswith('Section 3:'))
        paragraph=ET.Element(W+'p')
        replace(paragraph,
            f"Additional saved PDF evaluation: 33/36 correct (91.7%), macro-F1 {old_pdf['metrics']['macro_f1']:.4f}, BLOCK recall 23/24 (95.8%), one false PASS and two false BLOCKs. Annotated pages were retrieved for 12/12 supported claims; direct reviewed-passage verification was correct on 34/36 cases. All 86 checked excerpts matched their cited extracted pages; semantic citation review is a separate pending step. Source: training_runs/new_pdf_workflow_v1/report.json. These cases are now development evidence, not a reusable untouched final test.")
        body.insert(list(body).index(heading),paragraph)
        # Preserve declarations referenced only by mc:Ignorable values as well.
        used_uris={node.tag[1:].split('}')[0] for node in document.iter() if node.tag.startswith('{')}
        used_uris.update(key[1:].split('}')[0] for node in document.iter()
                         for key in node.attrib if key.startswith('{'))
        for prefix,uri in namespaces.items():
            if prefix and uri not in used_uris and prefix!='xml':
                document.set('xmlns:'+prefix,uri)
        destination=OUT/'Inline Guardrail Evaluation Report - Corrected.docx'
        if destination.exists(): raise ValueError('Preserve the revised report; use a new revision filename.')
        with ZipFile(destination,'w') as revised:
            for item in original.infolist():
                revised.writestr(item,ET.tostring(document,encoding='utf-8',xml_declaration=True)
                                 if item.filename=='word/document.xml' else original.read(item.filename))
    with ZipFile(destination) as revised:
        if revised.testzip() is not None: raise ValueError('Corrupt DOCX archive')
        ET.fromstring(revised.read('word/document.xml'))
    manifest={'original_report_sha256':hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        'heldout_details_sha256':hashlib.sha256((ROOT/'heldout_eval_details.csv').read_bytes()).hexdigest(),
        'heldout_dataset_sha256':hashlib.sha256((ROOT/'heldout_test.jsonl').read_bytes()).hexdigest(),
        'benchmark_sha256':hashlib.sha256((OUT/'benchmark_corrected.json').read_bytes()).hexdigest(),
        'note':'Original DOCX and held-out labels/scores unchanged. The ten-case audit is retained as user-reported, not independently reproduced. PyTorch checkpoint identity requires the original run command/log. Corrected benchmark is a fresh run and replaces the submitted performance table in this revision.',
        'replaced_paragraphs':len(matched),'revised_docx':str(destination)}
    (OUT/'revision_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(destination)
    print('Actual benchmark input token range:',token_range)
    print('Held-out label review:',path)


if __name__=='__main__':
    main()
