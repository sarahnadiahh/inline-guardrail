const fs = require('node:fs');
const vm = require('node:vm');
const assert = require('node:assert/strict');
const html = fs.readFileSync(__dirname + '/static/demo/index.html', 'utf8');
const script = fs.readFileSync(__dirname + '/static/demo/script.js', 'utf8');
assert.match(html, /id="web-tab"[^>]*href="\/\?mode=web"/);
assert.match(html, /script\.js\?v=google-search-3/);
function element(tag) {
  return {tag, value:'', checked:false, files:[], options:[{},{}], children:[], style:{}, attributes:{},
    classList:{toggle(){}}, setAttribute(k,v){this.attributes[k]=v;},
    replaceChildren(...items){this.children=items;}, append(...items){this.children.push(...items);}, add(){}};
}
const elements = Object.fromEntries([...html.matchAll(/id="([^"]+)"/g)].map(m=>[m[1],element(m[1])]));
elements['pdf-local'].checked = true;
elements.question.value = 'Who invented the World Wide Web?';
elements['gemini-model'].value = 'gemini-selected';
const calls = [];
const data = {source_kind:'web', verdict:'PASS', answer:'Tim Berners-Lee invented the Web.', gemini_model:'gemini-selected',
  generation_ms:10,total_ms:20,search_queries:['Web inventor'],search_html:'<div>Google Search suggestions</div>',
  search_suggestions:['<div>Original Google Search suggestions</div>','<div>Alternative Google Search suggestions</div>'],
  fallback:{attempted:true,note:'Alternative sources were checked.'},
  sources:[{url:'https://example.org/source',title:'Source title',status:'retrieved'}],
  checks:[{statement:'Tim Berners-Lee invented the Web.',verdict:'PASS',evidence:[{url:'https://example.org/source',title:'Source title',
    excerpt:'Tim Berners-Lee invented the Web.',verdict:'PASS',pass_probability:.9,latency_ms:1}]}]};
const context = {document:{getElementById:id=>elements[id],querySelectorAll:()=>[],createElement:element},
  location:{search:'?mode=web'}, URLSearchParams, URL, setInterval(){},setTimeout,window:{},
  fetch:async(url,options)=>{calls.push({url,options});return {ok:true,json:async()=>url==='/health'?{model_loaded:true}:data};}};
(async()=>{
  vm.runInNewContext(script,context);
  await new Promise(resolve=>setImmediate(resolve));
  assert.equal(elements['reference-text'].required,false);
  assert.equal(elements['pdf-file'].required,false);
  assert.equal(elements['local-toggle'].hidden,true);
  assert.equal(elements['manual-answer-group'].hidden,true);
  assert.equal(elements.question.required,true);
  assert.equal(elements['submit-label'].textContent,'Search & verify');
  await elements['demo-form'].onsubmit({preventDefault(){}});
  assert.equal(calls.at(-1).url,'/v1/demo/web');
  assert.deepEqual(JSON.parse(calls.at(-1).options.body),{question:'Who invented the World Wide Web?',model:'gemini-selected'});
  assert.equal(elements['verdict'].textContent,'PASS');
  const children=[];
  function collect(n){children.push(n);for(const child of n.children||[])collect(child);}
  collect(elements['pdf-evidence']);
  assert.ok(children.some(n=>n.tag==='a'&&n.href==='https://example.org/source'));
  const frame=children.find(n=>n.tag==='iframe');
  assert.equal(children.filter(n=>n.tag==='iframe').length,2);
  assert.ok(children.some(n=>n.textContent==='Alternative sources were checked.'));
  assert.ok(frame);
  assert.ok(!frame.attributes.sandbox.includes('allow-scripts'));
  assert.ok(!frame.attributes.sandbox.includes('allow-same-origin'));
  assert.ok(frame.srcdoc.includes('Content-Security-Policy'));
  vm.runInNewContext("setMode('text')",context);
  assert.equal(elements['local-toggle'].hidden,false);
  assert.equal(elements['manual-answer-group'].hidden,false);
  let prevented=false;
  elements['web-tab'].onclick({preventDefault(){prevented=true;}});
  assert.ok(prevented);
  assert.equal(elements['submit-label'].textContent,'Search & verify');
  assert.equal(elements['reference-text'].required,false);
  console.log('Google Search UI: question-only request, source links, sandboxed suggestions, and mode switching passed.');
})().catch(error=>{console.error(error);process.exitCode=1;});
