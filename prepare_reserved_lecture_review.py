"""Draft the frozen candidate's final lecture transfer check before scoring."""
import csv
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'training_data/reserved_lecture_test_20261216'
# Page-local literal spans; choices precede any model predictions.
GROUPS=[
 ('bach',1,'It\'s been said','became popular.','rediscovery',[
 'Felix Mendelssohn rediscovered Bach\'s St. Matthew Passion in 1829, helping Bach\'s music become popular.',
 'Felix Mendelssohn rediscovered Bach\'s St. Matthew Passion in 1929.',
 'Mendelssohn purchased the score of St. Matthew Passion for exactly 100 thalers.']),
 ('bach',1,'J.S.Bach and his children','He was also a great husband,','family_count',[
 'Bach married twice and fathered twenty children.',
 'Bach married twice and fathered twelve children.',
 'Every one of Bach\'s twenty children became a professional musician.']),
 ('bach',2,None,None,'period_order',[
 'The Weimar years of 1708-1717 came before the Köthen years of 1717-1723 and the Leipzig years of 1723-1750.',
 'The Leipzig years of 1723-1750 came before the Weimar years of 1708-1717.',
 'Bach moved from Köthen to Leipzig on January 1, 1723.']),
 ('bach',3,'Bach composed music','The Art of fugue.','genres_and_exception',[
 'Bach composed in nearly every popular genre of his time except opera.',
 'Bach composed operas as part of nearly every popular genre of his time.',
 'Bach composed exactly three hundred organ works.']),
 ('bach',4,'COUNTERPOINT',None,'simultaneous_independence',[
 'Counterpoint combines simultaneous melodic lines that depend on each other harmonically but remain rhythmically independent.',
 'Counterpoint requires every melodic line to have identical rhythm and melodic contour.',
 'Counterpoint always requires exactly four melodic lines.']),
 ('bach',5,'Cantatas can be divided','20 secular cantatas.','cantata_types',[
 'Church cantatas were written for worship services, whereas secular cantatas served celebrations of the nobility.',
 'Church cantatas served celebrations of the nobility, whereas secular cantatas were written for worship services.',
 'Each church cantata was performed exactly twice before publication.']),
 ('bach',5,'The Coffee Cantata begins',None,'fictional_roles',[
 'In the Coffee Cantata, the father wants his daughter to stop drinking coffee, while she praises it.',
 'In the Coffee Cantata, the daughter wants her father to stop drinking coffee, while he praises it.',
 'The daughter in the Coffee Cantata is exactly eighteen years old.']),
 ('bach',6,'Bach\'s Goldberg Variations','appearing at the very end.','variation_structure',[
 'The Goldberg Variations presents a theme, thirty variations and a return to the theme.',
 'The Goldberg Variations presents a theme, thirteen variations and a return to the theme.',
 'Every variation in the Goldberg Variations lasts exactly two minutes.']),
 ('week14',1,'1. Schumann','2. Chopin','selection_counts',[
 'Schumann composed about thirty short pieces and selected thirteen for Scenes from Childhood.',
 'Schumann composed about thirteen short pieces and selected thirty for Scenes from Childhood.',
 'Schumann selected the thirteen pieces in a single afternoon.']),
 ('week14',1,'2. Chopin',None,'poetry_to_music',[
 'Chopin composed four ballades, each inspired by poems by Adam Mickiewicz.',
 'Adam Mickiewicz composed four ballades inspired by poems written by Chopin.',
 'Mickiewicz personally attended the first performance of every Chopin ballade.']),
 ('week14',2,'3. Brahms','4. The Overture','symphony_time_place',[
 'Brahms completed his Third Symphony in Wiesbaden during the summer of 1883.',
 'Brahms completed his Third Symphony in Wiesbaden during the summer of 1833.',
 'Brahms completed the Third Symphony on July 15, 1883.']),
 ('week14',2,'4. The Overture',None,'academic_overture_songs',[
 'At Berthold Scholz\'s suggestion, Brahms composed an overture based on four popular student songs.',
 'At Berthold Scholz\'s suggestion, Brahms composed an overture based on fourteen popular student songs.',
 'Brahms completed the Academic Festival Overture in exactly fourteen days.']),
 ('week14',3,'5. Hector Berlioz','6 Gustav','artist_inspiration',[
 'Berlioz transformed the sorrow of his rejected love for Harriet Smithson into Symphonie Fantastique.',
 'Berlioz created Symphonie Fantastique to celebrate Harriet Smithson accepting his love letters.',
 'Harriet Smithson attended the premiere of Symphonie Fantastique with Berlioz\'s parents.']),
 ('week14',3,'6 Gustav',None,'movement_and_instruments',[
 'The Adagietto is the fourth movement of Mahler\'s Fifth Symphony and is scored for strings and harp.',
 'The Adagietto is the fifth movement of Mahler\'s Fourth Symphony.',
 'Mahler rehearsed the Adagietto with exactly twenty string players.']),
 ('week14',4,'7. Edward Elgar','8. Karl Orff','royal_request',[
 'King Edward VII requested Pomp and Circumstance March No. 1 for his coronation, leading to Land of Hope and Glory.',
 'King Edward VII requested Pomp and Circumstance March No. 2 for his coronation.',
 'Elgar received exactly 500 pounds for the coronation request.']),
 ('week14',4,'8. Karl Orff',None,'medieval_text_modern_setting',[
 'Orff composed Carmina Burana in 1936 using twenty-four poems from a thirteenth-century collection.',
 'Orff composed Carmina Burana in the thirteenth century using poems written in 1936.',
 'Orff spent exactly three years selecting the twenty-four poems.'])]


def main():
 if (OUT/'draft.jsonl').exists():raise ValueError('Preserve final-test draft and review.')
 protocol=json.loads((OUT/'protocol.json').read_text())
 sources={r['id']:r for r in protocol['sources']}
 rows=[]
 for key,page,start,end,family,claims in GROUPS:
  pages=json.loads((OUT/f'{key}_pages.json').read_text(encoding='utf-8'))
  full=' '.join(pages[page-1]['text'].split())
  first=full.index(start) if start is not None else 0
  # Most end markers are inclusive terminal sentences. Section-title markers
  # delimit the next work and are excluded; both remain literal substrings.
  if end is None:last=len(full)
  elif end in ('2. Chopin','4. The Overture','6 Gustav','8. Karl Orff','He was also a great husband,'):
   last=full.index(end,first)
  else:last=full.index(end,first)+len(end)
  context=full[first:last].strip()
  assert context in full
  for label,claim in zip(['entailment','contradiction','neutral'],claims):
   rows.append({'id':f'reserved-lecture-{len(rows)+1:03}','partition':'test',
    'filename':sources[key]['filename'],'page':page,'source_sha256':sources[key]['sha256'],
    'group':f'reserved-document-{key}','family':family,'context':context,'response':claim,
    'suggested_nli_label':label,'nli_label':label,'human_reviewed':False,'extraction_ok':False,
    'review_decision':'','notes':'','purpose':'Frozen-candidate lecture transfer test; passage-level NLI'})
 assert len(rows)==protocol['target_examples']
 assert len({(r['context'],r['response']) for r in rows})==len(rows)
 (OUT/'draft.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')
 with (OUT/'review.csv').open('w',encoding='utf-8-sig',newline='') as stream:
  writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
 (OUT/'README.md').write_text('# Reserved lecture transfer test: review before scoring\n\nCandidate weights, baseline revision and threshold were frozen in protocol.json before source extraction. 48 drafted pairs across 16 passage families in two previously reserved documents. Each family includes one supported claim, one contradictory claim and one unsupported-detail claim. No model predictions have been used to draft these examples.\n\nReview context and claim against the physical PDF page. Confirm/correct nli_label and mark human_reviewed and extraction_ok TRUE only after inspection. For edits mark review_decision change and explain in notes; exclude ambiguous or unreliable claims with a reason. Labels describe what the supplied evidence supports, not independently verified world history. Do not change labels after scoring to improve results.\n\nThe documents are from the same music course, and Week14 includes composers discussed in training, so this is new-document transfer rather than independent-topic evaluation. Examples within one passage/document are related. This is a classifier test with supplied evidence, not a PDF retrieval or Gemini test. Candidate previously failed ANLI BLOCK-recall selection; report that limitation regardless of these results.\n',encoding='utf-8')
 print('Prepared',len(rows),'test draft pairs; no model scoring performed.')


if __name__=='__main__':main()
