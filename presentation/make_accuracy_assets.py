"""Poster-ready accuracy table and graph from frozen project evaluation records."""
import os
os.environ['POSTER_OUTPUT_NAME']='accuracy_results_assets'
import poster_canvas as pc
import csv
import json
from pathlib import Path
import pymupdf

ROOT=pc.ROOT;OUT=pc.OUT
review=json.loads((ROOT/'reports/final_evaluation_review/reviewed_labels_v1/metrics.json').read_text(encoding='utf-8'))
workflow=json.loads((ROOT/'training_runs/new_pdf_workflow_v1/report.json').read_text(encoding='utf-8'))
base=review['all_40_under_recorded_labels']['pretrained']
fine=review['all_40_under_recorded_labels']['finetuned']
subset=review['confirmed_evidence_subset']['finetuned']
pdf_metrics={**workflow['metrics'],'total':workflow['examples'],
    'correct':sum(r['correct'] for r in workflow['results']),
    'false_pass':workflow['false_pass'],'false_block':workflow['false_block']}
rows=[('Pretrained DeBERTa',base),('Fine-tuned DeBERTa',fine),('Local PDF workflow',pdf_metrics)]
BLUE='#203D88';TEAL='#12948A';INK='#14243C';MUTED='#526A70';GRID='#D8E0ED';PALE='#F1F4FA'
pc.WIDTH=400;pc.HEIGHT=215;pc.SCALE=4
pc.prs.slide_width=pc.Mm(400);pc.prs.slide_height=pc.Mm(215)


def page(name, first=False):
    if not first: pc.slide=pc.prs.slides.add_slide(pc.prs.slide_layouts[6])
    pc.pdf=pc.canvas.Canvas(str(OUT/(name+'.pdf')),pagesize=(400*pc.MM,215*pc.MM))
    pc.preview=pc.Image.new('RGB',(1600,860),'white');pc.draw=pc.ImageDraw.Draw(pc.preview)
    pc.rect(0,0,400,215,'#FFFFFF')


def export(name):
    pc.pdf.showPage();pc.pdf.save()
    document=pymupdf.open(OUT/(name+'.pdf'))
    document[0].get_pixmap(matrix=pymupdf.Matrix(300/72,300/72)).save(str(OUT/(name+'.png')))


page('evaluation_graph',True)
pc.text(14,10,372,'Accuracy and BLOCK Recall',33,True,INK,max_h=20)
pc.text(14,28,372,'Different evaluation units; results are not pooled.',19,False,MUTED,max_h=12)
for x,color,label in [(73,BLUE,'Accuracy (%)'),(218,TEAL,'BLOCK recall (%)')]:
    pc.rect(x,47,7,4,color);pc.text(x+11,43,130,label,19,False,INK,max_h=12)
chart_x,chart_y,chart_w,chart_h=41,67,344,102
for tick in [0,25,50,75,100]:
    yy=chart_y+chart_h-chart_h*tick/100
    pc.rect(chart_x,yy,chart_w,.35,GRID)
    pc.text(14,yy-3,21,str(tick),18,False,MUTED,align='center')
for index,(label,metric) in enumerate(rows):
    x=chart_x+24+index*113
    for dx,value,color in [(0,metric['accuracy']*100,BLUE),(32,metric['per_class']['BLOCK']['recall']*100,TEAL)]:
        height=chart_h*value/100
        pc.rect(x+dx,chart_y+chart_h-height,28,height,color)
        pc.text(x+dx-7,chart_y+chart_h-height-11,42,f'{value:.1f}%',20,True,color,align='center')
    caption=["Pretrained DeBERTa\n40 evidence–claim pairs","Fine-tuned DeBERTa\n40 evidence–claim pairs","Local PDF workflow\n36 reviewed cases"][index]
    pc.text(x-21,176,105,caption,19,False,INK,align='center',max_h=23)
pc.text(14,200,372,'BLOCK recall: 20/20, 20/20 and 23/24 respectively; finite samples do not establish zero leakage.',16,False,MUTED,max_h=12)
export('evaluation_graph')

page('accuracy_table')
pc.text(14,12,372,'Model and PDF Verification Results',32,True,INK,max_h=20)
pc.text(14,34,372,'Original comparison retained; evidence-sufficiency review reported separately.',18,False,MUTED,max_h=13)
widths=[115,36,43,43,53,41,41]
headers=['Evaluation','Correct','Accuracy','Macro-F1','BLOCK recall','False PASS','False BLOCK']
table_rows=[(name,metric) for name,metric in rows]+[('Both models: subset*',subset)]
y=57;xx=14
for width,label in zip(widths,headers):
    pc.rect(xx,y,width,20,BLUE)
    pc.text(xx+3,y+4,width-6,label,16,True,'#FFFFFF',max_h=15)
    xx+=width
for i,(name,m) in enumerate(table_rows):
    yy=y+(i+1)*20;xx=14
    values=[name,f"{m['correct']}/{m['total']}",f"{m['accuracy']:.1%}",f"{m['macro_f1']:.4f}",
            f"{m['per_class']['BLOCK']['recall']:.1%}",str(m['false_pass']),str(m['false_block'])]
    for width,value in zip(widths,values):
        pc.rect(xx,yy,width,20,PALE if i%2==0 else '#FFFFFF')
        pc.text(xx+3,yy+5,width-6,value,18,False,INK,max_h=14)
        xx+=width
pc.text(14,165,372,'*39 cases have sufficient evidence; moz_para_04 remains uncertain. The 35/39 result is a post-hoc subset analysis, not an independent improvement.',18,False,MUTED,max_h=24)
pc.text(14,190,372,'Scope: the PyTorch comparison reports the lecture-domain checkpoint; the PDF workflow uses the deployed voice ONNX checkpoint. Fine-tuning showed no observed advantage here.',17,False,MUTED,max_h=21)
export('accuracy_table')
pc.prs.save(OUT/'accuracy_table_and_graph_editable.pptx')
with (OUT/'accuracy_results.csv').open('w',encoding='utf-8-sig',newline='') as stream:
    writer=csv.writer(stream);writer.writerow(headers)
    for name,m in table_rows:
        writer.writerow([name,f"{m['correct']}/{m['total']}",m['accuracy'],m['macro_f1'],m['per_class']['BLOCK']['recall'],m['false_pass'],m['false_block']])
(OUT/'CAPTIONS.txt').write_text(
    'Table: Model and PDF verification results at a fixed entailment threshold of 0.50. Both models have identical binary decisions on the 40-pair comparison. One case has insufficient evidence; the 39-case result is a post-hoc sensitivity analysis.\n\n'
    'Figure: Accuracy and BLOCK recall for the two model checkpoints and the local PDF workflow. Evaluation units and samples differ; percentages are not pooled and do not imply comparable population performance.\n\n'
    'Interpretation: Fine-tuning produced no observed advantage in this comparison. The PDF workflow scored 33/36, with one false PASS and two false BLOCKs.\n\n'
    'PNG files: 300 dpi. PDF files: vector. PowerPoint: two editable slides. Insert at preserved aspect ratio.\n',encoding='utf-8')
print('Created accuracy assets:',OUT)
