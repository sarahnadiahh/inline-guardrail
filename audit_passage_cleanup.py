"""Source-information controls for experimental cleanup; no model inference.

Tests preservation of literal facts/structure, not NLI accuracy. Never deploys.
"""
import csv
import json
from pathlib import Path

from compare_passage_construction import clean_structure

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'training_runs/passage_cleanup_controls_v1'

CONTROLS=[
    ('date','9. History\nThe conservatory opened in 1862.\n12',12,{'9. History'},'1862',False),
    ('quantity','9. Inventory\nThe cabinet contains exactly 10 objects.\n12',12,{'9. Inventory'},'exactly 10 objects',False),
    ('range','9. Timing\nThe task takes between 2 and 4 minutes.\n12',12,{'9. Timing'},'between 2 and 4 minutes',False),
    ('negation','9. Entry\nVisitors must not enter after 6 PM.\n12',12,{'9. Entry'},'must not enter after 6 PM',False),
    ('conditional','9. Eligibility\nA student receives a certificate only if the course is completed.\n12',12,{'9. Eligibility'},'only if the course is completed',False),
    ('uncertainty','9. Launch\nThe team may launch in June; no date has been confirmed.\n12',12,{'9. Launch'},'may launch in June; no date has been confirmed',False),
    ('temporal','9. Residence\nAisha visited Paris in 2022 but currently lives in Rome.\n12',12,{'9. Residence'},'visited Paris in 2022 but currently lives in Rome',False),
    ('roles','9. Sale\nMaya sold the bicycle to Liam for 80 dollars.\n12',12,{'9. Sale'},'Maya sold the bicycle to Liam for 80 dollars',False),
    ('numbered_list','Agenda\n1. Command Line Interface\n2. Graphical User Interface\n12',12,set(),'1. Command Line Interface\n2. Graphical User Interface',False),
    ('list_scope','9. Interfaces\nWe will learn\nMultimodal Interface\nShareable Interface\n12',12,{'9. Interfaces'},'We will learn\nMultimodal Interface\nShareable Interface',False),
    ('chapter_reference','9. Prototyping\nThis section discusses prototypes.\n12',12,{'9. Prototyping'},'9. Prototyping',True),
    ('quantity_at_page_boundary','Survey results\nThe number of participants is\n10',10,set(),'The number of participants is\n10',True),
    ('measurement_at_start','5\nwas the measured score on the test.\nResults',5,set(),'5\nwas the measured score',True),
    ('repeated_step_mistaken_for_header','1. Check power\nConfirm that the cable is connected.\n12',12,{'1. Check power'},'1. Check power',True),
]


def main():
    if OUT.exists() and any(OUT.iterdir()):raise ValueError('Preserve previous audit results.')
    results=[]
    for name,text,page,headers,required,boundary in CONTROLS:
        cleaned=clean_structure(text,page,headers)
        kept=required in cleaned
        results.append({'control':name,'original_text':text,'cleaned_text':cleaned,
                        'required_information':required,'information_preserved':kept,
                        'boundary_case':boundary,'model_inference_performed':False})
        print(name,'PRESERVED' if kept else 'INFORMATION LOST')
    OUT.mkdir(parents=True,exist_ok=True)
    report={'note':'Assistant-authored structural preservation controls. These are NOT classifier predictions or representative accuracy scores. Literal information loss is sufficient to reject automatic cleanup; external page metadata might recover some facts but the classifier does not receive it.',
            'controls':len(results),'preserved':sum(r['information_preserved'] for r in results),
            'information_loss_cases':[r['control'] for r in results if not r['information_preserved']],
            'decision':'Do not deploy automatic numeric-label cleanup. Existing focused-passage demo remains unchanged.',
            'results':results}
    (OUT/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    with (OUT/'controls.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(results[0]));writer.writeheader();writer.writerows(results)
    lines=['# Cleanup preservation audit','',report['note'],'',
           '| Control | Required information preserved? |','|---|---|']
    for r in results:lines.append(f"| {r['control']} | {'Yes' if r['information_preserved'] else 'No'} |")
    lines+=['','## Decision','',report['decision'],'',
            'The earlier improvement fixed one known full-page decision but did not improve the complete workflow. These controls reveal four ways the same rule can remove relevant information. Do not trade those losses for a single familiar-case improvement.',
            '', 'Next: use document structure or manually confirmed excerpts to distinguish actual metadata from content, preserve original source text, and test any candidate transformation on legitimate-number controls before NLI benchmarking. More classifier training does not repair deleted input facts.']
    (OUT/'summary.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('Decision:',report['decision'])


if __name__=='__main__':main()
