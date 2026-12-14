"""Version a post-hoc context correction without overwriting reviewed v1 data."""
import csv
import json
from pathlib import Path

from compare_hard_meaning_pilot import sha

ROOT=Path(__file__).resolve().parent
OLD=ROOT/'training_data/beethoven_validation_draft_v1'
OUT=ROOT/'training_data/beethoven_validation_context_v2'


def main():
    if OUT.exists(): raise ValueError('Preserve the existing revision and review.')
    original=[json.loads(line) for line in (OLD/'reviewed.jsonl').read_text(encoding='utf-8').splitlines()]
    pages=json.loads((ROOT/'training_data/new_lecture_sources_v1/beethoven_pages.json').read_text(encoding='utf-8'))
    page=' '.join(pages[0]['text'].split())
    heading="Beethoven's personality"
    assert heading in page
    target_context=next(r['context'] for r in original if r['id']=='beethoven-validation-007')
    assert target_context in page
    revised=[];changes=[]
    for source in original:
        row=dict(source)
        changed=row['context']==target_context
        if changed:
            row['context']=heading+'\n'+source['context']
            # A previous review does not automatically confirm a revised input.
            row['human_reviewed']=False
            row['extraction_ok']=''
            row['review_decision']=''
            row['notes']=''
            changes.append(dict(id=row['id'],page=row['page'],old_context=source['context'],
                new_context=row['context'],reason='Restore literal section heading to identify the pronoun subject. Applied to all six claims sharing this passage, including negative/unspecified controls.'))
        row['context_revision']='literal_heading_added' if changed else 'unchanged_from_reviewed_v1'
        row['previous_review_inherited']=not changed
        row['purpose']='post-hoc context-corrected development validation; never training'
        revised.append(row)
    assert len(changes)==6 and len(revised)==24
    assert all(a['response']==b['response'] and a['nli_label']==b['nli_label'] for a,b in zip(original,revised))
    training=[json.loads(line) for line in (ROOT/'training_data/music_lecture_training_draft_v1/reviewed.jsonl').read_text(encoding='utf-8').splitlines()]
    assert not {r['filename'] for r in training}&{r['filename'] for r in revised}
    OUT.mkdir(parents=True)
    (OUT/'draft.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in revised),encoding='utf-8')
    with (OUT/'review.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(revised[0]));writer.writeheader();writer.writerows(revised)
    (OUT/'context_changes.json').write_text(json.dumps(changes,ensure_ascii=False,indent=2),encoding='utf-8')
    (OUT/'manifest.json').write_text(json.dumps(dict(original_sha256=sha(OLD/'reviewed.jsonl'),
        revised_draft_sha256=sha(OUT/'draft.jsonl'),examples=24,changed_contexts=6,
        review_required_ids=[r['id'] for r in changes],
        construction='Literal heading plus literal paragraph from physical PDF page 1; intervening text omitted; whitespace normalized.',
        limitations='Post-hoc revision after inspecting v1 failures. Not a new independent evaluation or evidence of fine-tuning improvement. Original labels and claims unchanged. Six changed rows require renewed user review. No model, runtime chunking, training mixture, or prior results changed.'),indent=2),encoding='utf-8')
    (OUT/'REVIEW.txt').write_text(
        'Review rows beethoven-validation-007 through beethoven-validation-012 (six rows).\n'
        'Check the actual page 1 heading and paragraph against each context. The heading and paragraph are literal excerpts with intervening text omitted.\n'
        'Set extraction_ok=TRUE and human_reviewed=TRUE after checking. Confirm nli_label against the complete revised context.\n'
        'Other 18 unchanged rows retain your earlier review; previous_review_inherited identifies them.\n'
        'Use review_decision=change/exclude with notes for problems. Do not change labels merely because of model scores.\n'
        'This is a post-hoc development correction, not a new independent test. Original v1 and baseline reports remain preserved.\n',encoding='utf-8')
    print('Prepared revised validation draft; six rows require renewed review:',OUT/'review.csv')


if __name__=='__main__':main()
