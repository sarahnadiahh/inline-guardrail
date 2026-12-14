(function(root){
'use strict';
function makeCase(statement,expected,evidence,actual,filename,nliLabel){
 if(nliLabel!==undefined && (!["entailment","contradiction","neutral"].includes(nliLabel) || (nliLabel==="entailment"?"PASS":"BLOCK")!==expected))throw Error("NLI label must match the expected verdict.");
 if(!['PASS','BLOCK'].includes(expected)||!['PASS','BLOCK'].includes(actual.verdict))throw Error('Choose a valid expected verdict.');
 if(!statement.trim()||!(evidence.model_context||evidence.excerpt))throw Error('Statement and evidence are required.');
 return {...(nliLabel?{nli_label:nliLabel}:{}),group:filename||evidence.url||'reviewed-source',category:'human-reviewed',context:evidence.model_context||evidence.excerpt,response:statement.trim(),label:expected==='PASS'?0:1,filename:filename||null,page:evidence.page||null,source_url:evidence.url||null,original_excerpt:evidence.excerpt,predicted:actual.verdict==='PASS'?0:1,pass_probability:actual.pass_probability,model_mode:actual.model_mode||null,latency_ms:actual.latency_ms,reviewed_at:new Date().toISOString()};
}
function summary(cases){const counts={total:0,correct:0,false_pass:0,false_block:0,expected_pass:0,expected_block:0};for(const c of cases){if(![0,1].includes(c.label)||![0,1].includes(c.predicted))continue;counts.total++;if(c.label===0)counts.expected_pass++;else counts.expected_block++;if(c.label===c.predicted)counts.correct++;else if(c.predicted===0)counts.false_pass++;else counts.false_block++;}return counts;}
if(typeof module!=='undefined'&&module.exports){module.exports={makeCase,summary};return;}
const KEY='inline-reviewed-cases-v1';
function node(tag,text){const n=document.createElement(tag);if(text)n.textContent=text;return n;}
function load(){try{const value=JSON.parse(localStorage.getItem(KEY)||'[]');return Array.isArray(value)?value:[];}catch{return [];}}
function update(){const s=summary(load());document.getElementById('review-summary').textContent=`${s.total} saved | ${s.expected_pass} expected PASS / ${s.expected_block} expected BLOCK | ${s.correct} correct | ${s.false_block} false BLOCK / ${s.false_pass} false PASS`;}
root.addReviewControls=function(card,check,data){
 if(!check.evidence?.length)return;
 const details=node('details');details.className='review-controls';details.append(node('summary','Review this check / create a test example'));
 const help=node('p','Read the actual source first. Edit the statement to create an incorrect example if needed. Label only the chosen passage: supported, contradicted, or not enough information. Choose the same source document name for every page from that document. This does not call Gemini.');help.className='hint';
 const text=node('textarea');text.rows=3;text.maxLength=4000;text.value=check.model_statement||check.statement;text.setAttribute('aria-label','Statement to evaluate');
 const passage=node('select');passage.setAttribute('aria-label','Evidence passage');passage.add(new Option('Choose the correct evidence passage',''));
 check.evidence.forEach((e,i)=>passage.add(new Option(e.page?`PDF page ${e.page}: ${e.excerpt.slice(0,60)}`:e.title||e.url,String(i))));
 const expected=node('select');expected.setAttribute('aria-label','Your expected verdict');expected.add(new Option('Your expected verdict',''));expected.add(new Option('Supported: the passage establishes the claim','entailment'));expected.add(new Option('Contradicted: the passage conflicts with the claim','contradiction'));expected.add(new Option('Not enough information in this passage','neutral'));
 const button=node('button','Test & save example');button.type='button';const status=node('p');status.className='hint';status.setAttribute('role','status');
 button.onclick=async()=>{button.disabled=true;try{
  if(passage.value===''||!expected.value)throw Error('Choose evidence and your expected verdict first.');
  const evidence=check.evidence[Number(passage.value)];if(!text.value.trim())throw Error('Enter a statement.');
  const response=await fetch('/v1/guardrail',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({context:evidence.model_context||evidence.excerpt,response:text.value.trim()})});
  const actual=await response.json();if(!response.ok)throw Error(typeof actual.detail==='string'?actual.detail:'Could not evaluate this example.');
  const verdict=expected.value==='entailment'?'PASS':'BLOCK';
  const record=makeCase(text.value,verdict,evidence,actual,data.filename,expected.value),saved=load();
  const index=saved.findIndex(c=>c.group===record.group&&c.context===record.context&&c.response===record.response);if(index>=0)saved[index]=record;else saved.push(record);
  localStorage.setItem(KEY,JSON.stringify(saved));status.textContent=`Saved. Expected ${verdict} (${expected.value}); actual ${actual.verdict}. ${record.label===record.predicted?'Correct.':'Model error recorded.'}`;update();
 }catch(error){status.textContent=error.message||'Could not save. Check browser storage permissions.';}finally{button.disabled=false;}};
 details.append(help,text,passage,expected,button,status);card.append(details);
};
document.getElementById('export-reviews').onclick=()=>{const cases=load();if(!cases.length){document.getElementById('review-summary').textContent='Save at least one reviewed example first.';return;}const url=URL.createObjectURL(new Blob([cases.map(c=>JSON.stringify(c)).join('\n')+'\n'],{type:'application/x-ndjson'}));const a=node('a');a.href=url;a.download='reviewed_slide_cases.jsonl';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);};
update();
})(typeof window==='undefined'?globalThis:window);
