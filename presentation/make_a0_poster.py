"""Generate the original A0 poster using the shared document renderer."""
from poster_canvas import *

rect(0,0,WIDTH,HEIGHT,BG)
rect(0,0,WIDTH,208,NAVY)
rect(0,0,WIDTH,6,TEAL)
text(32,24,777,'TEAM IPADKIDZ  /  CAPSTONE RESEARCH',24,True,'#B9DCD0')
text(29,53,780,'INLINE GUARDRAIL',104,True,WHITE,max_h=50)
text(32,105,777,'Source-Grounded Verification\nof LLM Answers',57,True,WHITE,max_h=60)
text(32,178,777,'[Author names]  |  [Department / University]  |  Advisor: [Name]',25,False,'#D3E4DD',max_h=22)

for i,(value,label,note) in enumerate([
    ('91.7%','PDF workflow accuracy','33 / 36 reviewed cases'),
    ('87.5%','Model comparison accuracy','35 / 40 for both models*'),
    ('240 / 240','Successful HTTP requests','One local Docker benchmark'),
]):
    x=32+i*265.7
    rect(x,224,245.7,87,WHITE,LINE,5)
    text(x+14,232,220,value,59,True,TEAL,max_h=29)
    text(x+14,265,220,label,25,True,max_h=14)
    text(x+14,286,220,note,21,False,MUTED,max_h=15)

card(32,328,777,158,'01 / System workflow','From source material to a claim-level decision')
nodes=[('SOURCE','PDF or reference\n+ user question'),('GENERATE','Gemini drafts\nfactual claims'),('DECOMPOSE','Separate\nclaims'),('RETRIEVE','Rank source\npassages'),('VERIFY','DeBERTa\nNLI scoring'),('REPORT','PASS / BLOCK\n+ page evidence')]
for i,(label,body) in enumerate(nodes):
    x=47+i*124.5
    rect(x,390,112,56,PALE,None,3)
    text(x+5,397,102,label,18,True,TEAL,align='center',max_h=10)
    text(x+5,411,102,body,21,False,INK,align='center',max_h=29)
    if i<5:text(x+113,408,13,'→',28,True,TEAL)
text(47,460,745,'Local mode accepts a user-written answer and bypasses Gemini. PDF checks preserve physical page numbers.',22,False,MUTED,max_h=20)

X1,X2,CW=32,430.5,378.5
card(X1,504,CW,150,'02 / Motivation','Can the source support the answer?')
y=560
y=bullet(X1+15,y,CW-30,'LLM answers can introduce unsupported facts or alter relationships in a source.',26)
y=bullet(X1+15,y,CW-30,'We test support from supplied evidence, rather than universal factual truth.',26)
text(X1+15,y,CW-30,'Research focus: evaluate retrieval and semantic interpretation separately.',25,True,TEAL,max_h=34)

card(X1,672,CW,218,'03 / Method','A three-class NLI verifier')
text(X1+15,728,CW-30,'Evidence + claim → joint DeBERTa-v3-small encoder → three class scores [1]',26,max_h=32)
for i,label in enumerate(['Contradiction','Entailment','Neutral']):
    x=X1+15+i*117
    rect(x,769,111,24,PALE,None,2)
    text(x+3,774,105,label,22,True,TEAL,align='center',max_h=14)
text(X1+15,806,CW-30,'PASS if P(entailment) ≥ 0.50\nBLOCK otherwise: contradiction + neutral.',28,True,max_h=32)
text(X1+15,845,CW-30,'Fine-tuning: WANLI [2], reviewed PAWS pairs, synthetic role/voice pairs; lecture-domain experiments. Maximum input: 512 tokens.',23,False,MUTED,max_h=36)

card(X1,908,CW,210,'04 / Failure analysis','Correct page ≠ correct interpretation')
text(X1+15,963,CW-30,'SOURCE: the March 1st Movement triggered the shift to cultural rule.',25,True,TEAL,max_h=35)
text(X1+15,1001,CW-30,'REVERSED CLAIM: the shift to cultural rule triggered the March 1st Movement.',25,True,RED,max_h=35)
text(X1+15,1040,CW-30,'The verifier incorrectly passed this claim. Other misses involved Mozart’s appointment and the “3–5 evaluators / 75%” paraphrase.',25,max_h=44)
text(X1+15,1090,CW-30,'Next: controlled tests of passage boundaries and semantic relations.',23,True,TEAL,max_h=20)

card(X2,504,CW,248,'05 / Evaluation','Results with explicit scope')
text(X2+15,558,CW-30,'40-pair PyTorch comparison*',27,True,max_h=16)
text(X2+15,581,210,'Model',22,True,MUTED)
text(X2+233,581,125,'Accuracy / F1',22,True,MUTED)
for i,(name,value) in enumerate([('Pretrained DeBERTa','87.5% / 0.8730'),('Fine-tuned DeBERTa','87.5% / 0.8730')]):
    yy=602+i*20
    rect(X2+15,yy-2,CW-30,19,PALE if i else BG)
    text(X2+18,yy,210,name,23)
    text(X2+233,yy,125,value,22,True)
text(X2+15,649,CW-30,'36-case PDF workflow: macro-F1 0.9042;\n1 false PASS, 2 false BLOCKs.\nAnnotated page retrieved: 12 / 12 supported cases.',24,max_h=44)
text(X2+15,700,CW-30,'*One label is uncertain. Both models score 35/39 on the sufficient-evidence subset (post-hoc). No superiority was observed. Five invalid-input checks passed.',21,False,MUTED,max_h=43)

card(X2,770,CW,200,'06 / Deployment benchmark','Latency increases under concurrency')
benchmark=json.loads((ROOT/'reports/final_evaluation_review/benchmark_corrected.json').read_text(encoding='utf-8'))
for i,result in enumerate(benchmark['results']):
    yy=833+i*28
    text(X2+15,yy,53,f"C{result['conc']}",24,True)
    rect(X2+65,yy+2,180*result['e2e_p99']/1600,10,TEAL)
    text(X2+252,yy,112,f"{result['e2e_p99']/1000:.2f} s",25,True)
text(X2+15,923,CW-30,'Bars: end-to-end p99. 80 requests per level; 208–285 tokens; ONNX FP32, 4 ORT threads. Warmups excluded. One run; tail estimates are noisy.',22,False,MUTED,max_h=38)

card(X2,988,CW,130,'07 / Limits & conclusion','A prototype, with measurable gaps')
text(X2+15,1043,CW-30,'Text-only PDFs; diagrams are not interpreted. Small curated samples and pending semantic citation review limit generalization. Fine-tuning did not outperform the baseline in this comparison.',24,max_h=48)

text(32,1135,777,'TAKEAWAY  Evaluate the evidence pipeline—not only the final verdict.',31,True,TEAL,max_h=18)
text(32,1158,777,'References: [1] DeBERTaV3, arXiv:2111.09543.  [2] WANLI, Findings of EMNLP 2022, paper 508.',17,False,MUTED,max_h=10)
text(32,1170,777,'Scope: PyTorch comparison reports the lecture-domain checkpoint; Docker/PDF tests use the voice ONNX checkpoint. Academic prototype.',17,False,MUTED,max_h=10)

pdf.showPage();pdf.save()
prs.save(OUT/'inline_guardrail_A0_portrait.pptx')
preview.save(OUT/'inline_guardrail_A0_portrait_preview.png')
(OUT/'layout.json').write_text(json.dumps({'width_mm':WIDTH,'height_mm':HEIGHT,'text_boxes':records},indent=2,ensure_ascii=False),encoding='utf-8')
(OUT/'PRINT_AND_EDIT.txt').write_text(
    'A0 PORTRAIT: 841 x 1189 mm. One page/slide.\n'
    'Print the PDF at 100% / Actual Size on A0 paper; do not stretch or fit to a different paper size.\n'
    'The PowerPoint contains editable text and shapes. Replace the author, university/department and advisor placeholders.\n'
    'Draft: confirm checkpoint identity for the original PyTorch run and complete the semantic citation review before final submission.\n'
    'PDF chart values come from reports/final_evaluation_review/benchmark_corrected.json.\n'
    '36-case results: training_runs/new_pdf_workflow_v1/report.json.\n'
    'Model comparison: original 40-case scores retained; one insufficient-evidence case disclosed.\n'
    'References: https://arxiv.org/abs/2111.09543 and https://aclanthology.org/2022.findings-emnlp.508/\n'
    'Preview PNG is for review, not printing. PDF contains vector text/shapes with embedded fonts.\n',encoding='utf-8')
print('Created poster files:',OUT)
