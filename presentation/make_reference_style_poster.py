"""A0 portrait research poster following the supplied blue two-column reference."""
import os
SUPPLIED_GRAPHS=os.environ.get('POSTER_USE_SUPPLIED_GRAPHS')=='1'
os.environ['POSTER_OUTPUT_NAME']='poster_with_graphs' if SUPPLIED_GRAPHS else 'poster_reference_style'
from poster_canvas import *

BLUE='#203D88'; BLUE2='#4266B0'; CYAN='#12948A'; DARK='#14243C'
LIGHT='#F1F4FA'; EDGE='#D8E0ED'; ORANGE='#E8A329'; CORAL='#D9534F'
rect(0,0,WIDTH,HEIGHT,'#F7F9FC')
rect(0,0,WIDTH,8,BLUE)
text(24,23,793,'KOREA UNIVERSITY  /  DEPARTMENT OF DATA SCIENCE  /  TEAM IPADKIDZ',22,True,BLUE)
text(24,47,793,'Inline Guardrail Microservice',70,True,DARK,max_h=39)
text(24,86,793,'NLI Verification for Source-Grounded Lecture Answers',37,True,BLUE,max_h=28)
text(24,115,793,'A containerized verifier for evidence–claim support with PDF page provenance',27,False,MUTED,max_h=22)
text(24,141,793,'Muhammad Aliff Bin Mohd Nawi  |  Department of Data Science, Korea University',24,False,DARK,max_h=16)

stats=[('87.5%','40-pair NLI accuracy','35/40 for both models; one uncertain label'),
       ('95.8%','PDF workflow BLOCK recall','23/24 BLOCK claims; overall accuracy 33/36'),
       ('221 ms','Median E2E latency · C1','208–285 tokens; p99 = 332 ms'),
       ('240/240','Successful HTTP requests','One local load run; zero HTTP errors')]
for i,(value,label,note) in enumerate(stats):
    x=24+i*202.25
    rect(x,178,186.25,94,WHITE,EDGE,3)
    rect(x,178,186.25,2,BLUE)
    text(x+10,188,166,value,49,True,BLUE,max_h=26)
    text(x+10,218,166,label,21,True,DARK,max_h=21)
    text(x+10,245,166,note,18,False,MUTED,max_h=20)

CW=388.5;L=24;R=428.5


def section(x,y,h,num,title):
    rect(x,y,CW,h,WHITE,EDGE,3)
    rect(x+13,y+12,14,14,BLUE,None,2)
    text(x+14,y+13,12,str(num),23,True,WHITE,align='center',max_h=13)
    text(x+34,y+12,CW-48,title,27,True,DARK,max_h=18)
    rect(x+13,y+33,CW-26,.65,BLUE)


def para(x,y,value,size=23,bold=False,color=DARK,h=70):
    return text(x,y,CW-28,value,size,bold,color,max_h=h)


def table(x,y,widths,headers,rows,size=20,row_h=18):
    x0=x
    for w,label in zip(widths,headers):
        rect(x,y,w,row_h,BLUE)
        text(x+3,y+4,w-6,label,size,True,WHITE,max_h=row_h-3)
        x+=w
    for i,row in enumerate(rows):
        x=x0; yy=y+(i+1)*row_h
        for w,value in zip(widths,row):
            rect(x,yy,w,row_h,LIGHT if i%2==0 else WHITE)
            text(x+3,yy+4,w-6,str(value),size,False,DARK,max_h=row_h-3)
            x+=w
    return y+(len(rows)+1)*row_h


section(L,290,147,1,'Problem & Research Motivation')
yy=para(L+14,336,'Lecture assistants can produce plausible answers that reverse relations, omit qualifiers, or introduce unsupported details.',25,h=44)
yy=para(L+14,yy+7,'Objective: verify sentence-level claims against supplied lecture evidence using a local NLI service.',25,True,BLUE,h=42)
para(L+14,yy+6,'Research question: where do failures arise—extraction, retrieval, passage construction, or interpretation?',23,h=32)

section(L,452,233,2,'System Architecture & NLI Gate')
para(L+14,497,'FastAPI + Uvicorn + ONNX Runtime, served with Docker Compose. Generation is optional in local-answer mode.',23,h=30)
steps=[('1  EXTRACT','PDF text + pages'),('2  GENERATE','Gemini draft / abstain'),('3  RETRIEVE','Per-claim top-3'),('4  VERIFY','NLI + page evidence')]
for i,(title,body) in enumerate(steps):
    x=L+14+i*91
    rect(x,541,83,47,LIGHT,EDGE,2)
    text(x+3,547,77,title,18,True,BLUE,align='center',max_h=12)
    text(x+3,562,77,body,17,False,DARK,align='center',max_h=22)
    if i<3:text(x+83,556,8,'→',21,True,BLUE)
para(L+14,601,'PASS: P(entailment) ≥ 0.50\nBLOCK: contradiction + neutral > 0.50',25,True,BLUE,h=32)
para(L+14,637,'Three-class DeBERTa-v3-small jointly encodes evidence and claim (≤512 tokens). Fine-tuning experiments use WANLI, reviewed PAWS, role/voice pairs and lecture examples.',22,h=38)

section(L,700,180,3,'Evaluation Corpora & Protocol')
table(L+14,746,[151,36,173],['Lecture deck','Pages','Format'],[
    ['Japanese Colonization','32','Bullets / fragments'],
    ['Mozart 1','3','Narrative / pronouns'],
    ['Heuristic Evaluation','24','Rules / nested lists']],20,18)
para(L+14,827,'Separate protocols: 40-pair PyTorch comparison; 36-case local PDF workflow; 10-scenario web audit (reported); 240 Docker HTTP requests.',22,h=40)

section(L,895,240,4,'Error Analysis & Evidence Review')
para(L+14,940,'Both models share five PASS-labelled misses. Proposed contributors require controlled testing:',23,h=32)
table(L+14,980,[86,57,217],['Case','Score','Possible contributor'],[
    ['moz_para_01','0.0972','Pronoun + paraphrase'],
    ['moz_para_04*','0.0043','Added “string” specificity'],
    ['hci_para_03','0.0097','Abstract paraphrase'],
    ['col_neg_pass_03','0.0015','Omitted subject'],
    ['hci_neg_pass_01','0.0006','Header/list dependency']],18,17)
para(L+14,1090,'*Post-hoc review: 39 cases have sufficient evidence; one remains uncertain. Both models score 35/39 (89.7%) on this subset. This is not a new independent test.',21,False,BLUE,h=36)

if SUPPLIED_GRAPHS:
    import shutil
    assets=OUT/'assets';assets.mkdir(exist_ok=True)
    for name in ['Code_Generated_Image (1).png','Code_Generated_Image (2).png']:
        shutil.copy2(ROOT.parent/name,assets/name)
    section(R,290,388,5,'Model & PDF Workflow Results')
    placed_image(assets/'Code_Generated_Image (1).png',R+14,338,360,180)
    para(R+14,521,'Separate suites; 39 pairs are post-hoc. BLOCK recall is a label-based metric, not general safety; the web audit has only 3 BLOCK cases.',18,h=21)
    table(R+14,548,[153,62,70,75],['Evaluation','Correct','F1','False PASS'],[
        ['Pretrained / 40','35/40','0.8730','0'],
        ['Fine-tuned / 40','35/40','0.8730','0'],
        ['PDF workflow','33/36','0.9042','1'],
        ['Web audit\u2020','9/10','\u2014','0 of 3']],19,18)
    para(R+14,646,'Both models have identical 40-pair decisions. PDF reference retrieval: 12/12 supported cases; citation page provenance is separate from semantic support.',20,h=27)

    section(R,693,300,6,'Docker Load & Latency Benchmark')
    placed_image(assets/'Code_Generated_Image (2).png',R+14,738,360,182)
    para(R+14,918,'One warm benchmark run; 80 requests per level. P99 estimates from this sample are noisy.',18,h=16)
    bench=json.loads((ROOT/'reports/final_evaluation_review/benchmark_corrected.json').read_text(encoding='utf-8'))['results']
    table(R+14,938,[40,60,83,83,94],['C','RPS','E2E p50','E2E p95','E2E p99'],[
        [r['conc'],f"{r['rps']:.2f}",f"{r['e2e_p50']:.0f} ms",f"{r['e2e_p95']:.0f} ms",f"{r['e2e_p99']:.0f} ms"] for r in bench],18,11)

    section(R,1008,127,7,'Conclusions & Next Steps')
    para(R+14,1051,'A working source-grounded verifier with page evidence. Fine-tuning superiority and production readiness are not established.',23,True,BLUE,h=32)
    para(R+14,1087,'Next: controlled passage/context tests and semantic citation review. Small samples and text-only extraction limit generalization.',22,h=33)
else:
    section(R,290,355,5,'Model & PDF Workflow Results')
    # Native editable grouped chart; model and workflow samples have separate labels.
    cx,cy,cw,ch=R+45,350,300,90
    for value in [0,50,100]:
        yy=cy+ch-ch*value/100
        rect(cx,yy,cw,.4,EDGE)
        text(R+14,yy-3,25,str(value),18,False,MUTED)
    for i,(label,accuracy,recall) in enumerate([
        ('Pretrained\n40 pairs',87.5,100),('Fine-tuned\n40 pairs',87.5,100),('PDF workflow\n36 cases',91.6667,95.8333)]):
        x=cx+16+i*100
        for offset,value,color in [(0,accuracy,BLUE),(31,recall,CYAN)]:
            hh=ch*value/100;rect(x+offset,cy+ch-hh,27,hh,color)
            text(x+offset-4,cy+ch-hh-10,38,f'{value:.1f}',17,True,color,align='center')
        text(x-11,cy+ch+7,85,label,18,False,DARK,align='center',max_h=25)
    rect(R+22,483,8,5,BLUE);text(R+34,479,130,'Accuracy (%)',19,False,DARK)
    rect(R+180,483,8,5,CYAN);text(R+192,479,175,'BLOCK recall (%)',19,False,DARK)
    table(R+14,503,[153,62,70,75],['Evaluation','Correct','F1','False PASS'],[
        ['Pretrained / 40','35/40','0.8730','0'],
        ['Fine-tuned / 40','35/40','0.8730','0'],
        ['PDF workflow','33/36','0.9042','1'],
        ['Web audit†','9/10','—','0 of 3']],19,18)
    para(R+14,603,'No difference was observed between model predictions. PDF reference retrieval: 12/12 supported cases. Page provenance: 86/86 excerpts; semantic citation review is separate.',20,h=34)
    
    section(R,660,279,6,'Docker Load & Latency Benchmark')
    para(R+14,705,'208–285 tokens; ONNX FP32; 4 ORT threads.\n80 requests per concurrency; warmups excluded.',23,h=30)
    bench=json.loads((ROOT/'reports/final_evaluation_review/benchmark_corrected.json').read_text(encoding='utf-8'))['results']
    cx,cy,cw,ch=R+44,758,305,78
    for value in [0,800,1600]:
        yy=cy+ch-ch*value/1600;rect(cx,yy,cw,.4,EDGE)
        text(R+9,yy-3,33,str(value),17,False,MUTED)
    for i,result in enumerate(bench):
        x=cx+14+i*100
        for j,(key,color) in enumerate([('e2e_p50',BLUE2),('e2e_p95',ORANGE),('e2e_p99',CORAL)]):
            hh=ch*result[key]/1600;rect(x+j*23,cy+ch-hh,20,hh,color)
        text(x-6,cy+ch+4,83,f"C{result['conc']} / {result['rps']:.2f} RPS",17,True,DARK,align='center',max_h=20)
    for i,(label,color) in enumerate([('p50',BLUE2),('p95',ORANGE),('p99',CORAL)]):
        rect(R+45+i*90,861,8,5,color);text(R+58+i*90,857,70,label+' (ms)',18,False,DARK)
    table(R+14,882,[40,60,83,83,94],['C','RPS','E2E p50','E2E p95','E2E p99'],[
        [r['conc'],f"{r['rps']:.2f}",f"{r['e2e_p50']:.0f} ms",f"{r['e2e_p95']:.0f} ms",f"{r['e2e_p99']:.0f} ms"] for r in bench],18,12)
    
    section(R,954,181,7,'Conclusions & Next Steps')
    para(R+14,1000,'Contribution: a working source-grounded verifier with page evidence and reproducible stage-level evaluation.',24,True,BLUE,h=34)
    para(R+14,1043,'Limits: small curated samples; one false PASS in the PDF run; text-only extraction. Fine-tuning superiority and production readiness are not established.',23,h=40)
    para(R+14,1091,'Next: test literal context and bullet boundaries; complete citation review; repeat sustained-load experiments.',22,h=32)

rect(24,1150,793,.6,BLUE)
text(24,1158,793,'† Web audit: user-reported 10 scenarios, including abstention and grouped input checks; not pooled with the 36-case test.',17,False,MUTED,max_h=10)
text(24,1170,793,'Checkpoint scope: PyTorch = reported lecture-domain model; Docker/PDF = voice ONNX export. Research prototype · Team ipadkidz.',17,False,MUTED,max_h=10)

pdf.setTitle('Inline Guardrail Microservice — A0 Portrait Research Poster')
pdf.showPage();pdf.save()
# The shared renderer writes its PDF using the common filename; provide clear revised names.
(OUT/'inline_guardrail_A0_portrait.pdf').replace(OUT/'Inline_Guardrail_A0_Revised.pdf')
prs.save(OUT/'Inline_Guardrail_A0_Revised.pptx')
preview.save(OUT/'Inline_Guardrail_A0_Revised_preview.png')
(OUT/'layout.json').write_text(json.dumps({'width_mm':WIDTH,'height_mm':HEIGHT,'text_boxes':records},ensure_ascii=False,indent=2),encoding='utf-8')
(OUT/'EDIT_BEFORE_PRINT.txt').write_text(
    'A0 portrait, 841 x 1189 mm. Print the PDF at actual size (100%).\n'
    'Blue/white two-column design follows the supplied Inline_Guardrail_A0_Poster.pdf.\n'
    'Author and affiliation follow the supplied version; confirm the full team author list before printing.\n'
    'Corrected workflow: PDF extraction -> Gemini draft/abstain -> per-claim retrieval -> NLI verification.\n'
    'The 39-case post-hoc result is supplementary; the 40-case comparison remains visible.\n'
    'The ten-scenario audit is explicitly user-reported and distinct from the saved 36-case PDF evaluation.\n'
    'Scores and latency bars use the project evaluation records. Semantic citation review remains pending.\n'
    'PPTX text, diagrams and tables are editable; supplied graphs are embedded unchanged when selected.\n',encoding='utf-8')
print('Created revised reference-style poster:',OUT)
