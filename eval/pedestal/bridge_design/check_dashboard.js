// Run with Node and jsdom. The generated page itself has no dependencies.
const {JSDOM,VirtualConsole}=require('jsdom'),fs=require('fs'),assert=require('assert');
const errors=new VirtualConsole();
errors.on("jsdomError",e=>{throw e});
const d=new JSDOM(fs.readFileSync(__dirname+'/report/index.html','utf8'),{runScripts:'dangerously',virtualConsole:errors}).window.document;
const f=id=>d.getElementById(id);
assert.strictEqual(f("case").options.length,29);
assert(f("summary").textContent.includes('76 ms'));
assert(f("summary").textContent.includes('16 ms'));
assert.strictEqual(d.querySelectorAll('#rows tr').length,12);
const profiles=JSON.parse(fs.readFileSync(__dirname+'/report/contracts.json','utf8')).contracts;
assert.strictEqual(f('candidate').options.length,9);
for(const item of Array.from(f('candidate').options)){
  f('candidate').value=item.value;
  f('candidate').onchange();
  const card=f('contract').textContent, policy=profiles[item.value];
  assert(card.includes(policy.notes)&&card.includes(policy.action_space.expected_outcome.change));
  assert(!card.includes('undefined'));
  for (const problem of policy.failure_modes) assert(card.includes(problem.response));
}
let reviews=0;
for(let k of Array.from(f("case").options)){
  f("case").value=k.value;
  f("case").onchange();
  for(let a of Array.from(f('stream').options)){
    f('stream').value=a.value;
    f('stream').onchange();
    assert(f('summary').textContent&&!f('summary').textContent.includes('undefined'));
    for(let e of Array.from(f('event').options)){
      f('event').value=e.value;
      f('event').onchange();
      assert(f('facts').textContent.includes('계약상 후보'));
      assert(!f('audit').textContent.includes('undefined'));
      reviews++;
    }
  }
}
assert(reviews>800);
console.log('verified',reviews,'decision views');

const stress=new JSDOM(fs.readFileSync(__dirname+'/report/stress.html','utf8'),{runScripts:'dangerously',virtualConsole:errors}).window.document;
const pick=stress.getElementById('case');
assert.strictEqual(pick.options.length,24);
assert.strictEqual(stress.querySelectorAll('#timing tr').length,12);
assert.strictEqual(stress.querySelectorAll('#delay td').length,36);
assert.strictEqual(stress.querySelectorAll('#delay .bad').length,12);
for(const opt of Array.from(pick.options)){
  pick.value=opt.value;
  pick.onchange();
  assert.strictEqual(stress.querySelectorAll('polyline').length,4);
  assert(!/undefined|NaN/.test(stress.querySelector('main').innerHTML));
}
console.log('verified 24 trajectory comparisons, 12 event times and 36 delay cases');
