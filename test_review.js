const assert = require('node:assert/strict');
const {makeCase, summary} = require('./static/demo/review.js');
const evidence = {page:3, excerpt:'Original slide text', model_context:'Clean slide text'};
const blocked = {verdict:'BLOCK', pass_probability:.24, model_mode:'nli-fast', latency_ms:10};
const falseBlock = makeCase('Robots and drones are mentioned.','PASS',evidence,blocked,'Interfaces.pdf');
assert.equal(falseBlock.label,0);
assert.equal(falseBlock.predicted,1);
assert.equal(falseBlock.context,'Clean slide text');
assert.equal(falseBlock.original_excerpt,'Original slide text');
assert.equal(falseBlock.group,'Interfaces.pdf');
assert.equal(falseBlock.page,3);
const correctBlock = makeCase('An unsupported statement.','BLOCK',evidence,blocked,'Interfaces.pdf');
const falsePass = makeCase('Another unsupported statement.','BLOCK',evidence,{verdict:'PASS'},'Interfaces.pdf');
assert.deepEqual(summary([falseBlock,correctBlock,falsePass]),{total:3,correct:1,false_pass:1,false_block:1,expected_pass:1,expected_block:2});
assert.throws(()=>makeCase('Claim','',evidence,blocked,'Slides.pdf'));
assert.throws(()=>makeCase('','PASS',evidence,blocked,'Slides.pdf'));
const jsonl=[falseBlock,correctBlock].map(c=>JSON.stringify(c)).join('\n');
assert.equal(JSON.parse(jsonl.split('\n')[0]).label,0);
console.log('Review-data checks passed: labels, provenance, error counts, validation, JSONL compatibility.');

for (const [nli, verdict] of [["entailment","PASS"],["contradiction","BLOCK"],["neutral","BLOCK"]]) {
 const row=makeCase("Claim",verdict,evidence,blocked,"Slides.pdf",nli);
 assert.equal(JSON.parse(JSON.stringify(row)).nli_label,nli);
 assert.equal(row.label,verdict==="PASS"?0:1);
}
assert.throws(()=>makeCase("Claim","PASS",evidence,blocked,"Slides.pdf","neutral"));
assert.throws(()=>makeCase("Claim","BLOCK",evidence,blocked,"Slides.pdf","unknown"));
