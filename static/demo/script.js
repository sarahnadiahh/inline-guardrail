const $ = id => document.getElementById(id);
let mode='text',busy=false,pdfUrl=null,modelsLoading=false;
const duration=n=>n==null?'—':n<1000?`${n.toFixed(1)} ms`:`${(n/1000).toFixed(2)} s`;
function node(tag,text,cls){const n=document.createElement(tag);if(text!=null)n.textContent=text;if(cls)n.className=cls;return n;}
function link(url,text){const a=node('a',text);try{if(['https:','http:','blob:'].includes(new URL(url).protocol))a.href=url;}catch{}a.target='_blank';a.rel='noopener noreferrer';return a;}
function resetResult(){for(const id of ['result','error','pdf-evidence'])$(id).hidden=true;$('empty').hidden=false;}
function localPDF(){return mode!=='web'&&$('pdf-local').checked;}
function setMode(next){
 if(busy)return;mode=next;
 for(const [id,name] of [['gemini-tab','text'],['pdf-tab','pdf'],['web-tab','web']]){$(id).classList.toggle('active',mode===name);$(id).setAttribute('aria-pressed',String(mode===name));}
 const local=localPDF();
 $('question-group').hidden=local;$('model-group').hidden=local;
 $('pdf-group').hidden=mode!=='pdf';$('text-group').hidden=mode!=='text';$('manual-answer-group').hidden=!local;
 $('local-toggle').hidden=mode==='web';$('web-note').hidden=mode!=='web';
 $('question').required=!local;$('manual-answer').required=local;$('pdf-file').required=mode==='pdf';$('reference-text').required=mode==='text';
 $('submit-label').textContent=mode==='web'?'Search & verify':local?'Check answer locally':'Generate & verify';
 $('mode-note').textContent=mode==='web'?'Your question is sent to Gemini with Google Search. Cited public pages are retrieved for local evidence checks.':local?'Your answer and context are checked on this server. No Gemini request.':'Your context and question are sent to Gemini. Its claims are checked locally against that context.';
 $('question').placeholder=mode==='web'?'Ask a question to research on Google':'Ask a question about your context';
 $('pdf-note').textContent=local?'One text-based PDF, up to 12 MB / 150 pages. No Gemini request.':'One text-based PDF, up to 12 MB / 150 pages. The PDF and question are sent to Gemini.';
 resetResult();if(!local&&$('gemini-model').options.length===1)loadModels();
}
$('pdf-local').onchange=()=>setMode(mode);
$('manual-answer').oninput=resetResult;
$('gemini-tab').onclick=()=>setMode('text');$('pdf-tab').onclick=()=>setMode('pdf');$('web-tab').onclick=event=>{event.preventDefault();setMode('web');};['question','reference-text'].forEach(id=>$(id).oninput=resetResult);$('pdf-file').onchange=resetResult;
function renderWebSources(data,container){
 if(data.source_kind!=='web')return;
 if(data.fallback?.note)container.append(node('p',data.fallback.note,'hint'));
 container.append(node('h4','Sources returned by Google Search'));
 if(!(data.sources||[]).length)container.append(node('p','Google returned no usable source links. No source text could be checked.','hint'));
 for(const source of data.sources||[]){
  const row=node('p');row.append(link(source.url,source.title||source.url),node('span',source.status==='retrieved'?' — Source text retrieved':' — '+(source.note||'Source could not be retrieved'),'hint'));container.append(row);
 }
 if((data.search_queries||[]).length)container.append(node('p','Search queries: '+data.search_queries.join('; '),'hint'));
 for(const html of (data.search_suggestions||[data.search_html]).filter(Boolean)){
  const frame=document.createElement('iframe');frame.title='Google Search suggestions';
  frame.setAttribute('sandbox','allow-popups allow-popups-to-escape-sandbox');
  frame.setAttribute('referrerpolicy','no-referrer');frame.style.width='100%';frame.style.border='0';frame.height='180';
  frame.srcdoc='<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; style-src \'unsafe-inline\'; img-src https: data:; base-uri \'none\'; form-action \'none\'">'+html;
  container.append(frame);
 }
}
function showResult(data,file){const descriptions={PASS:['Support found in retrieved evidence','The model found support for every checked statement. Review the sources; this is not a truth guarantee.'],BLOCK:['Some statements need review','A checked statement was not supported by the passages examined. This does not prove it is false.'],UNVERIFIED:['Unable to verify','Not enough readable evidence was retrieved to check every statement.'],ABSTAIN:['Not enough information to answer','Gemini declined to give a factual answer.']};if(!descriptions[data.verdict])throw Error('Unexpected response.');$('verdict').textContent=data.verdict;$('verdict').className='badge '+(['UNVERIFIED','ABSTAIN'].includes(data.verdict)?'abstain':data.verdict.toLowerCase());$('result-heading').textContent=descriptions[data.verdict][0];$('explanation').textContent=descriptions[data.verdict][1];$('result-model').textContent=data.gemini_model||(data.source_kind==='text'?'Reference evidence checks':'PDF evidence checks');$('answer-title').textContent=data.gemini_model?'GEMINI’S DRAFT':'YOUR ANSWER (LOCAL CHECK)';$('answer-text').textContent=data.answer;$('probability').hidden=true;const times=(data.checks||[]).flatMap(c=>c.evidence.map(e=>e.latency_ms||0));$('guardrail-time').textContent=times.length?duration(times.reduce((a,b)=>a+b,0)):'Not checked';$('gemini-time').textContent=duration(data.generation_ms);$('total-time').textContent=duration(data.total_ms);const container=$('pdf-evidence');container.replaceChildren();container.append(node('p',(data.warning||'')+(data.unreadable_pages?.length?' Pages without readable text: '+data.unreadable_pages.join(', '):'')+(data.skipped_preambles?.length?' Introductory text not treated as a claim: '+data.skipped_preambles.join(' '):'')));renderWebSources(data,container);if(file){if(pdfUrl)URL.revokeObjectURL(pdfUrl);pdfUrl=URL.createObjectURL(file);}(data.checks||[]).forEach(check=>{const card=node('article',null,'statement-card');card.append(node('span',check.verdict,'badge '+(check.verdict==='UNVERIFIED'?'abstain':check.verdict.toLowerCase())),node('h4',check.statement));if(check.identity_note)card.append(node('p',check.identity_note,'hint'));if(check.original_statement)card.append(node('p','Part of: '+check.original_statement,'hint'));if(check.model_statement&&check.model_statement!==check.statement)card.append(node('p','Checked as: '+check.model_statement,'hint'));if(!check.evidence.length&&!check.identity_note)card.append(node('p','No usable matching passage retrieved. Unable to verify.','hint'));if(check.stopped_after_support)card.append(node('p',`Checked ${check.checked_passages} of ${check.retrieved_passages} retrieved passages; stopped after finding support.`,'hint'));check.evidence.forEach((e,index)=>{const details=document.createElement('details');details.open=index===0;const name=file?`${data.filename} · PDF ${e.pages?.length>1?"pages "+e.pages.join(", "):"page "+e.page}`:(e.title||'Reference text');details.append(node('summary',`${name} · ${e.direct_topic_match?'Direct topic match':'Related passage'} · ${e.verdict==='PASS'?'Model found support':'Candidate only — no support found'} · ${(e.pass_probability*100).toFixed(1)}% support score`),node('blockquote',e.excerpt));if(file)for(const page of (e.pages||[e.page]))details.append(link(`${pdfUrl}#page=${page}`,`Open PDF page ${page}`));if(e.source_heading)details.append(node('p',e.source_heading,'hint'));for(const source of (e.source_context||[]))details.append(node('p',source.text,'hint'));if(e.url)details.append(link(e.url,'Open source'));if(e.name_normalization?.length){const names=document.createElement('details');names.append(node('summary','Source name matching'),node('p',[...new Set(e.name_normalization.map(n=>n.full_name+' / '+n.short_name))].join('; ')));if(e.model_statement)names.append(node('p','Claim checked: '+e.model_statement));details.append(names);}if(e.text_normalized){const normalized=document.createElement('details');normalized.append(node('summary','Text cleaned for the model ? view input'),node('blockquote',e.model_context));details.append(normalized);}card.append(details);});if(window.addReviewControls)window.addReviewControls(card,check,data);container.append(card);});container.hidden=false;$('result').hidden=false;}
function base64(file){return new Promise((resolve,reject)=>{const reader=new FileReader();reader.onload=()=>resolve(reader.result.split(',')[1]);reader.onerror=()=>reject(Error('Cannot read PDF.'));reader.readAsDataURL(file);});}
$('demo-form').onsubmit=async event=>{
 event.preventDefault();if(busy)return;resetResult();busy=true;$('empty').hidden=true;$('loading').hidden=false;
 $('loading-title').textContent=localPDF()?'Checking your answer locally...':'Asking Gemini & checking claims...';
 $('result-panel').setAttribute('aria-busy','true');const controls=[...document.querySelectorAll('form input,form textarea,form select,button')];controls.forEach(c=>c.disabled=true);
 try{
  const local=localPDF();let endpoint='/v1/demo/text',file=null;
  let payload={context:$('reference-text').value,question:local?'':$('question').value,mode:local?'manual':'gemini',model:local?null:($('gemini-model').value||null)};
  if(local){if(!$('manual-answer').value.trim())throw Error('Enter an answer to check.');payload.answer=$('manual-answer').value.trim();}
  if(mode==='pdf'){
   file=$('pdf-file').files[0];if(!file||file.size>12*1024*1024)throw Error('Choose a PDF no larger than 12 MB.');
   endpoint='/v1/demo/pdf';payload={filename:file.name,pdf_base64:await base64(file),question:payload.question,model:payload.model,...(local?{answer:payload.answer}:{})};
  }else if(mode==='web'){
   endpoint='/v1/demo/web';payload={question:$('question').value.trim(),model:$('gemini-model').value||null};
   if(!payload.question)throw Error('Enter a question to search for.');
  }else if(!payload.context.trim())throw Error('Add reference text first.');
  const response=await fetch(endpoint,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)}),data=await response.json();
  if(!response.ok)throw Error(typeof data.detail==='string'?data.detail:'Check your input.');showResult(data,file);
 }catch(error){$('error').textContent=`No successful verification. ${error.message}`;$('error').hidden=false;$('empty').hidden=false;}
 finally{busy=false;$('loading').hidden=true;$('result-panel').setAttribute('aria-busy','false');controls.forEach(c=>c.disabled=false);}
};
$('copy').onclick=async()=>{try{await navigator.clipboard.writeText($('answer-text').textContent);$('copy').textContent='Copied';}catch{$('copy').textContent='Select text to copy';}setTimeout(()=>$('copy').textContent='Copy text',1800);};
async function health(){try{const data=await(await fetch('/health')).json();$('connection').textContent=data.model_loaded?`Ready · ${data.model_mode}`:'Model starting…';$('connection').classList.toggle('ready',!!data.model_loaded);}catch{$('connection').textContent='Server offline';}}
async function loadModels(){if(busy||modelsLoading)return;modelsLoading=true;$('refresh-models').disabled=true;$('models-note').textContent='Loading models…';const previous=$('gemini-model').value;try{const response=await fetch('/v1/demo/models'),data=await response.json();if(!response.ok)throw Error(data.detail||'Could not load models.');$('gemini-model').replaceChildren(new Option(`Server default (${data.default})`,''));data.models.forEach(m=>$('gemini-model').add(new Option(`${m.name} — ${m.id}`,m.id)));if(data.models.some(m=>m.id===previous))$('gemini-model').value=previous;$('models-note').textContent=mode==='web'?'Choose a model with Google Search support. Search access and quota vary.':'PDF mode requires a PDF-capable model. Generation access and quota vary.';}catch(error){$('models-note').textContent=error.message;}finally{modelsLoading=false;$('refresh-models').disabled=busy;}}
$('refresh-models').onclick=loadModels;$('gemini-model').onchange=resetResult;const params=new URLSearchParams(location.search);if(params.has('manual'))$('pdf-local').checked=params.get('manual')!=='0';setMode(['pdf','web'].includes(params.get('mode'))?params.get('mode'):'text');health();setInterval(health,30000);
