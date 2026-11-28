"""Compare plain generation and Search grounding without printing API credentials."""
import argparse
import json
import os
from pathlib import Path
from urllib.parse import quote

import requests
from gemini_guardrail import read_local_settings, provider_error_details


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model')
    parser.add_argument('--live',action='store_true',help='Send one plain and one Google Search diagnostic request')
    args=parser.parse_args()
    settings=read_local_settings(Path(__file__).resolve().parent/'.env')
    key=settings.get('GEMINI_API_KEY',os.getenv('GEMINI_API_KEY','')).strip()
    model=args.model or settings.get('GEMINI_MODEL') or os.getenv('GEMINI_MODEL') or 'gemini-4-hydrogen'
    if not key or key=='PASTE_YOUR_KEY_HERE':parser.error('Configure your Gemini key in .env first')
    if not args.live:
        print('Key is configured. Add --live to send two short diagnostic requests; no key is printed.')
        return
    url=f'https://generativelanguage.googleapis.com/v1beta/models/{quote(model,safe="")}:generateContent'
    for web in (False,True):
        prompt=('Use Google Search to find the official University of Oxford website. Reply with its URL only.'
                if web else 'Reply with OK only.')
        payload={'contents':[{'parts':[{'text':prompt}]}],
                 'generationConfig':{'maxOutputTokens':256}}
        if web:payload['tools']=[{'googleSearch':{}}]
        try:
            response=requests.post(url,headers={'x-goog-api-key':key},json=payload,timeout=(15,90))
            try:data=response.json()
            except ValueError:data={}
            result={'test':'google_search' if web else 'plain_generation','http_status':response.status_code,
                    'model':model}
            if not response.ok:result['details']=provider_error_details(data,key,model,web)
            else:
                candidates=data.get('candidates',[])
                result['finish_reason']=candidates[0].get('finishReason') if candidates else None
                result['grounding_sources']=len(candidates[0].get('groundingMetadata',{}).get('groundingChunks',[])) if candidates else 0
            print(json.dumps(result,ensure_ascii=True),flush=True)
        except requests.RequestException as error:
            print(json.dumps({'test':'google_search' if web else 'plain_generation',
                              'network_error':type(error).__name__}),flush=True)


if __name__=='__main__':main()
