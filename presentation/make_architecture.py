"""Create editable SVG architecture slides from the implemented PDF workflow."""
import json
from html import escape
from pathlib import Path

OUT=Path(__file__).resolve().parent
PURPLE='#70458A'; INK='#243345'; BLUE='#DCE7F8'; EDGE='#6E8DC4'


def node(x,y,w,h,lines,fill=BLUE,border=EDGE,size=23):
    return dict(x=x,y=y,w=w,h=h,lines=lines,fill=fill,border=border,size=size)


slides=[
 dict(name='system_architecture',title='Inline Guardrail — Inference Overview',
      subtitle='Lecture-slide workflow · answer generation and source-grounded verification',
      nodes=[
       node(65,190,225,100,['User question'],'#FFF3CF','#BB9C51'),
       node(65,420,225,110,['Lecture slides','PDF'],'#FFF3CF','#BB9C51'),
       node(395,175,270,130,['Gemini','Answer generation'],size=24),
       node(395,410,270,130,['PDF text extraction','Keep page numbers'],size=22),
       node(785,175,270,130,['Answer claims','One factual claim each'],size=22),
       node(785,410,270,130,['Passage retrieval','Lexical ranking','Top 3 per claim'],size=22),
       node(1170,410,350,130,['Fine-tuned DeBERTa','Claim + evidence passage','ONNX Runtime · CPU'],'#F9E8DB','#BC9272',22),
       node(1170,165,350,150,['PASS / BLOCK','PDF page + excerpt','Evidence for each claim'],'#E2EFE1','#7CA17A',23),
      ],
      edges=[[[290,240],[395,240]],[[290,455],[340,455],[340,280],[395,280]],
             [[290,475],[395,475]],[[665,240],[785,240]],[[920,305],[920,410]],
             [[665,475],[785,475]],[[1055,475],[1170,475]],[[1345,410],[1345,315]]],
      annotations=[dict(x=78,y=110,text='INPUTS',size=17,color=PURPLE),
                   dict(x=403,y=110,text='GENERATION & EXTRACTION',size=17,color=PURPLE),
                   dict(x=792,y=110,text='CLAIMS & EVIDENCE',size=17,color=PURPLE),
                   dict(x=1178,y=110,text='VERIFICATION & RESULT',size=17,color=PURPLE)],
      footers=['Local-check option: a user-written answer replaces Gemini generation.',
               'The classifier checks each passage separately. A claim passes if at least one retrieved passage passes;',
               'the whole answer passes only when every checked claim passes. Missing support does not prove a claim false.']),
 dict(name='verifier_architecture',title='DeBERTa Verifier — Model Architecture',
      subtitle='Fine-tuned cross-encoder · three-way NLI classification mapped to a binary guardrail decision',
      nodes=[
       node(75,190,355,100,['Evidence passage'],'#FFF3CF','#BB9C51'),
       node(75,350,355,100,['One answer claim'],'#FFF3CF','#BB9C51'),
       node(555,230,320,155,['Joint tokenization','Paired input','Up to 512 tokens total'],size=23),
       node(1015,205,475,205,['DeBERTa-v3-small','6 transformer layers','Hidden size: 768','NLI classification head'],'#F9E8DB','#BC9272',25),
       node(1015,535,475,145,['Softmax scores','Entailment · Contradiction · Neutral'],size=22),
       node(555,520,320,175,['Fixed decision rule','Entailment score ≥ 0.5','PASS; otherwise BLOCK'],size=22),
       node(75,535,355,145,['PASS / BLOCK','Return scores + latency'],'#E2EFE1','#7CA17A',24),
      ],
      edges=[[[430,240],[495,240],[495,275],[555,275]],[[430,400],[495,400],[495,340],[555,340]],
             [[875,307],[1015,307]],[[1252,410],[1252,535]],[[1015,607],[875,607]],[[555,607],[430,607]]],
      annotations=[dict(x=82,y=125,text='SOURCE + CLAIM',size=17,color=PURPLE),
                   dict(x=562,y=165,text='PAIRED INPUT',size=17,color=PURPLE),
                   dict(x=1022,y=140,text='JOINT ENCODING + CLASSIFICATION',size=17,color=PURPLE)],
      footers=['Entailment = supported · Contradiction = conflicts with evidence · Neutral = insufficient evidence.',
               'BLOCK score = contradiction + neutral scores. Scores are model estimates, not guarantees.',
               'Serving: variable-length ONNX FP32 + FastAPI. INT8 was tested and rejected because accuracy decreased.']),
]


def render(slide):
    parts=['<svg xmlns="http://www.w3.org/2000/svg" width="1600" height="900" viewBox="0 0 1600 900">',
           '<defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="9" markerHeight="9" orient="auto-start-reverse"><path d="M 0 0 L 10 5 L 0 10 z" fill="#243345"/></marker></defs>',
           '<rect width="1600" height="900" fill="white"/>',
           '<g font-family="Arial, sans-serif">',
           f'<text x="1520" y="57" text-anchor="end" font-size="34" font-weight="700" fill="{PURPLE}">{escape(slide["title"])}</text>',
           f'<text x="1520" y="91" text-anchor="end" font-size="18" fill="#697386">{escape(slide["subtitle"])}</text>']
    # Connections are behind the boxes.
    for points in slide['edges']:
        pts=' '.join(f'{x},{y}' for x,y in points)
        parts.append(f'<polyline points="{pts}" fill="none" stroke="{INK}" stroke-width="3" marker-end="url(#arrow)"/>')
    for n in slide['nodes']:
        parts.append(f'<rect x="{n["x"]}" y="{n["y"]}" width="{n["w"]}" height="{n["h"]}" rx="12" fill="{n["fill"]}" stroke="{n["border"]}" stroke-width="1.5"/>')
        step=n['size']*1.5
        first=n['y']+n['h']/2-(len(n['lines'])-1)*step/2
        for index,line in enumerate(n['lines']):
            parts.append(f'<text x="{n["x"]+n["w"]/2}" y="{first+index*step}" dominant-baseline="middle" text-anchor="middle" font-size="{n["size"]}" font-weight="{700 if index==0 else 400}" fill="{INK}">{escape(line)}</text>')
    for a in slide['annotations']:
        parts.append(f'<text x="{a["x"]}" y="{a["y"]}" font-size="{a["size"]}" fill="{a["color"]}" font-weight="700">{escape(a["text"])}</text>')
    parts.append('<line x1="75" y1="746" x2="1520" y2="746" stroke="#DFE3E8"/>')
    for i,line in enumerate(slide['footers']):
        parts.append(f'<text x="75" y="{785+i*30}" font-size="18" fill="#697386">{escape(line)}</text>')
    parts += [f'<text x="1520" y="885" text-anchor="end" font-size="20" fill="{PURPLE}" font-weight="700">ipadkidz · Methodology</text>','</g></svg>']
    (OUT/(slide['name']+'.svg')).write_text('\n'.join(parts),encoding='utf-8')


for slide in slides:render(slide)
(OUT/'architecture_layout.json').write_text(json.dumps(slides,ensure_ascii=False,indent=2),encoding='utf-8')
print('Created two editable SVG architecture slides.')
