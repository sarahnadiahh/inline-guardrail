"""Verify frozen inputs, then compare retained rerun against archived scores."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
BASE=ROOT/'training_data/anli_replay_pilot_20261216'
OLD=ROOT/'training_runs/deberta_anli_replay_run1/report.json'
NEW=ROOT/'training_runs/deberta_anli_replay_retained_run1'


def main():
 parser=argparse.ArgumentParser();parser.add_argument('--preflight',action='store_true');args=parser.parse_args()
 manifest=json.loads((BASE/'manifest.json').read_text())
 for name,digest in manifest['file_sha256'].items():
  if hashlib.sha256((BASE/name).read_bytes()).hexdigest()!=digest:raise ValueError('Frozen input changed: '+name)
 old=json.loads(OLD.read_text())
 if args.preflight:
  if NEW.exists() and any(NEW.iterdir()):raise ValueError('Preserve existing rerun; do not overwrite.')
  print('Input hashes verified. Rerun retains an experimental checkpoint; selection criteria unchanged.')
  return
 new=json.loads((NEW/'report.json').read_text())
 allowed={'output','no_save_candidates','reuse_candidate_checkpoint'}
 differences={k:[v,new['arguments'].get(k)] for k,v in old['arguments'].items()
              if k not in allowed and v!=new['arguments'].get(k)}
 if differences:raise ValueError('Training settings changed: '+str(differences))
 comparisons={}
 for split,field in [('anli','validation'),('guard','paraphrase_validation')]:
  a=old['epochs'][-1][field]['scores'];b=new['epochs'][-1][field]['scores']
  if len(a)!=len(b) or any((x['index'],x['gold'])!=(y['index'],y['gold']) for x,y in zip(a,b)):
   raise ValueError('Example alignment changed.')
  comparisons[split]={'maximum_score_difference':max(abs(x['pass_probability']-y['pass_probability']) for x,y in zip(a,b)),
   'decision_differences':sum((x['pass_probability']>=.5)!=(y['pass_probability']>=.5) for x,y in zip(a,b))}
 candidate=new['epochs'][-1]['candidate_checkpoint']
 if not candidate or not (ROOT/candidate/'model.safetensors').is_file():raise ValueError('Experimental weights missing.')
 guard=new['epochs'][-1]['paraphrase_validation']['scores']
 slices={name:{'correct':sum(('PASS' if r['pass_probability']>=.5 else 'BLOCK')==r['gold'] for r in guard[lo:hi]),'total':hi-lo}
  for name,(lo,hi) in manifest['guard_ranges'].items()}
 result={'archived_report':str(OLD),'retained_candidate':candidate,'settings_match':True,
  'score_comparison':comparisons,'guard_slices':slices,
  'warning':'Experimental weights only; original primary ANLI selection failure still applies. Not deployed or independently tested.'}
 (NEW/'reproduction_audit.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
 print(json.dumps(result,indent=2))


if __name__=='__main__':main()
