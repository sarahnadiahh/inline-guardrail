const fs=require('node:fs');
const vm=require('node:vm');
const assert=require('node:assert/strict');
const html=fs.readFileSync(__dirname+'/static/demo/index.html','utf8');
const script=fs.readFileSync(__dirname+'/static/demo/script.js','utf8');
function element(tag){return {tag,children:[],value:'',checked:false,files:[],options:[{}],classList:{toggle(){}},setAttribute(){},replaceChildren(...items){this.children=items;},append(...items){this.children.push(...items);},add(){}};}
const elements=Object.fromEntries([...html.matchAll(/id="([^"]+)"/g)].map(match=>[match[1],element()]));
elements['pdf-file'].files=[{name:'slides.pdf',size:100}];
elements['manual-answer'].value='A supported claim from the slides.';
const calls=[];
const context={document:{getElementById:id=>elements[id],querySelectorAll:()=>[],createElement:element},
 location:{search:'?mode=pdf&manual=1'},URLSearchParams,
 URL:class extends URL{static createObjectURL(){return 'blob:test';}static revokeObjectURL(){}},
 FileReader:class{readAsDataURL(){this.result='data:application/pdf;base64,JVBERi0=';this.onload();}},
 setInterval(){},setTimeout,window:{},
 fetch:async(url,options)=>{calls.push({url,options});return {ok:true,json:async()=>url==='/health'?{model_loaded:true,model_mode:'nli-finetuned'}:
 {verdict:'PASS',answer:'A supported claim from the slides.',gemini_model:null,checks:[],unreadable_pages:[],total_ms:1}};}};
(async()=>{
 vm.runInNewContext(script,context);
 await new Promise(resolve=>setImmediate(resolve));
 assert.deepEqual(calls.map(c=>c.url),['/health']);
 assert.equal(elements['model-group'].hidden,true);
 assert.equal(elements['manual-answer-group'].hidden,false);
 assert.equal(elements.question.required,false);
 await elements['demo-form'].onsubmit({preventDefault(){}});
 assert.deepEqual(calls.map(c=>c.url),['/health','/v1/demo/pdf']);
 const payload=JSON.parse(calls[1].options.body);
 assert.equal(payload.answer,'A supported claim from the slides.');
 assert.equal(payload.question,'');
 assert.equal(payload.model,null);
 assert.equal(elements['answer-title'].textContent,'YOUR ANSWER (LOCAL CHECK)');
 // Both new reference-text paths route locally, never to Search.
 elements['reference-text'].value='The library closes at 8 PM.';
 elements['manual-answer'].value='The library closes at 8 PM.';
 vm.runInNewContext("setMode('text')",context);
 assert.equal(elements['text-group'].hidden,false);
 assert.equal(elements['pdf-file'].required,false);
 await elements['demo-form'].onsubmit({preventDefault(){}});
 assert.equal(calls.at(-1).url,'/v1/demo/text');
 assert.equal(JSON.parse(calls.at(-1).options.body).mode,'manual');
 elements['gemini-model'].options=[{},{}];
 elements['pdf-local'].checked=false;
 elements.question.value='When does the library close?';
 vm.runInNewContext("setMode('text')",context);
 assert.equal(elements.question.required,true);
 await elements['demo-form'].onsubmit({preventDefault(){}});
 const generatedPayload=JSON.parse(calls.at(-1).options.body);
 assert.equal(generatedPayload.mode,'gemini');
 assert.equal(generatedPayload.context,'The library closes at 8 PM.');
 assert.equal(calls.some(c=>c.url==='/v1/demo/web'),false);
 context.jointFixture={verdict:'PASS',answer:'The device is fast and uses less power.',filename:'slides.pdf',total_ms:1,
  checks:[{statement:'The device is fast and uses less power.',verdict:'PASS',evidence:[{
   page:7,pages:[7,8],verdict:'PASS',pass_probability:.99,latency_ms:1,
   excerpt:'[PDF page 7] Fast. [PDF page 8] Less power.'}]}]};
 vm.runInNewContext("showResult(jointFixture,{name:'slides.pdf'})",context);
 const nodes=[];
 function collect(n){nodes.push(n);for(const child of n.children||[])collect(child);}
 collect(elements['pdf-evidence']);
 assert.ok(nodes.some(n=>n.tag==='summary'&&n.textContent.includes('PDF pages 7, 8')));
 assert.ok(nodes.some(n=>n.tag==='a'&&n.href==='blob:test#page=7'));
 assert.ok(nodes.some(n=>n.tag==='a'&&n.href==='blob:test#page=8'));
 context.headingFixture={verdict:'PASS',answer:'Lee was a writer.',filename:'slides.pdf',total_ms:1,
  checks:[{statement:'Lee was a writer.',verdict:'PASS',evidence:[{page:3,verdict:'PASS',pass_probability:.99,
   excerpt:'Lee was considered a leading writer.',source_heading:'Alex Morgan Lee (1980-2020)',
   source_context:[{text:'Literature Lecture Alex Morgan Lee'}]}]}]};
 vm.runInNewContext("showResult(headingFixture,{name:'slides.pdf'})",context);
 nodes.length=0;collect(elements['pdf-evidence']);
 assert.ok(nodes.some(n=>n.tag==='p'&&n.textContent==='Alex Morgan Lee (1980-2020)'));
 assert.ok(nodes.some(n=>n.tag==='p'&&n.textContent==='Literature Lecture Alex Morgan Lee'));
 context.nameFixture={verdict:'PASS',answer:'Alice Morgan Lee wrote books.',filename:'slides.pdf',total_ms:1,
  checks:[{statement:'Alice Morgan Lee wrote books.',model_statement:'Lee wrote books.',verdict:'PASS',evidence:[{
   page:1,verdict:'PASS',pass_probability:.99,excerpt:'Lee wrote books.',model_statement:'Lee wrote books.',
   name_normalization:[{full_name:'Alice Morgan Lee',short_name:'Lee'}]}]}]};
 vm.runInNewContext("showResult(nameFixture,{name:'slides.pdf'})",context);
 nodes.length=0;collect(elements['pdf-evidence']);
 assert.ok(nodes.some(n=>n.tag==='h4'&&n.textContent==='Alice Morgan Lee wrote books.'));
 assert.ok(nodes.some(n=>n.tag==='summary'&&n.textContent==='Source name matching'));
 assert.ok(nodes.some(n=>n.tag==='p'&&n.textContent==='Alice Morgan Lee / Lee'));
 context.unresolvedFixture={verdict:'UNVERIFIED',answer:'Alexandra Morgan Lee wrote books.',filename:'slides.pdf',total_ms:1,
  checks:[{statement:'Alexandra Morgan Lee wrote books.',verdict:'UNVERIFIED',evidence:[],identity_note:'The source does not establish this full-name identity.'}]};
 vm.runInNewContext("showResult(unresolvedFixture,{name:'slides.pdf'})",context);
 nodes.length=0;collect(elements['pdf-evidence']);
 assert.ok(nodes.some(n=>n.tag==='p'&&n.textContent==='The source does not establish this full-name identity.'));
 console.log('Local PDF UI passed: no model discovery/generation call, manual payload, local-answer label.');
})().catch(error=>{console.error(error);process.exitCode=1;});
