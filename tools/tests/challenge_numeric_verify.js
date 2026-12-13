'use strict';
const assert=require('node:assert/strict');
const fs=require('node:fs');
const path=require('node:path');
const vm=require('node:vm');
const ROOT=path.resolve(__dirname, '..', '..', 'course');
const Engine=require('../../course/assets/ui/study-engine.js');
const source=fs.readFileSync(path.join(ROOT,'app.js'),'utf8').replace(/\r\n?/g,'\n');
const scripts=['data/skill-challenges.js','assets/ui/gallery.js','assets/ui/reasoning.js','assets/ui/challenge-checks.js'].map(file=>[file,fs.readFileSync(path.join(ROOT,file),'utf8')]);
function functionSource(name){
  const start=source.search(new RegExp('^  (?:async )?function '+name+'\\(','m'));
  assert.ok(start>=0,name);
  const end=source.indexOf('\n  }\n',start);
  assert.ok(end>start,name+' boundary');
  return source.slice(start,end+5);
}
const esc=value=>String(value??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
function session(raw={}){
  let persisted='',saves=0;
  const main={innerHTML:'',handlers:{},addEventListener(type,handler){this.handlers[type]=handler;},querySelectorAll:selector=>selector==='[data-challenge-verify]'?[button]:[]};
  const route={addEventListener(){}};
  const button={handlers:{},addEventListener(type,handler){this.handlers[type]=handler;},closest:()=>container};
  const context={
    window:{},document:{getElementById:()=>route},localStorage:{getItem:()=>null,setItem(){}},
    engine:Engine,state:Engine.normalize(raw),main,renderRevision:1,currentLesson:null,
    routeGuides:{'local-llm':{title:'語言模型與推論'}},byId:new Map(),URLSearchParams,
    renderNavigation(){},setBreadcrumbs(){},icon:()=>'',esc,lessonCard:()=>'',location:{hash:''},
    saveState:()=>{persisted=JSON.stringify(context.state);saves++;return true;}
  };
  vm.createContext(context);
  for(const [filename,script] of scripts)vm.runInContext(script,context,{filename});
  for(const name of ['challengeNumericResult','challengeNumericFeedback','challengeNumericSummary','challengeNumericMarkup','renderChallenges','saveChallenge','exportLearningState','importLearningState'])vm.runInContext(functionSource(name),context);
  const inputStart=source.indexOf("  main.addEventListener('input',event=>{");
  const inputEnd=source.indexOf('\n  });',inputStart);
  vm.runInContext(source.slice(inputStart,inputEnd+6),context);
  const challenge=context.window.SKILL_CHALLENGES.find(item=>item.id==='local-llm-memory');
  const record=context.state.challenges[challenge.id]||{};
  const inputs=Object.fromEntries(context.challengeNumericResult(challenge).results.map(field=>[field.id,{
    dataset:{challengeNumber:field.id},value:record.numericCheck?.values?.[field.id]||'',attributes:{},
    setAttribute(name,value){this.attributes[name]=value;},
    closest(selector){return selector==='[data-challenge]'?container:selector.includes('[data-challenge-number]')?this:null;}
  }]));
  const evidence={value:record.evidence||'',closest(selector){return selector==='[data-challenge]'?container:selector.includes('[data-challenge-evidence]')?this:null;}};
  const checks=new Set(record.checks||[]);
  const feedback={innerHTML:'',className:''},score={textContent:''},status={textContent:''};
  const container={
    dataset:{challenge:challenge.id},
    querySelectorAll(selector){
      if(selector==='[data-challenge-number]')return Object.values(inputs);
      if(selector==='[data-challenge-check]:checked')return challenge.rubric.flatMap((item,i)=>checks.has(item.label)?[{dataset:{challengeCheck:String(i)}}]:[]);
      return [];
    },
    querySelector(selector){
      if(selector==='[data-challenge-evidence]')return evidence;
      if(selector==='[data-challenge-score]')return score;
      if(selector==='[data-challenge-feedback]')return feedback;
      if(selector==='.note-status')return status;
      const match=selector.match(/^\[data-challenge-number="([^"]+)"\]$/);
      if(match)return inputs[match[1]];
      return null;
    }
  };
  return {context,challenge,container,inputs,evidence,checks,feedback,score,status,main,button,persisted:()=>persisted,saves:()=>saves,
    render:()=>context.renderChallenges(new URLSearchParams({case:challenge.id})),
    input:id=>main.handlers.input({target:inputs[id]}),
    verify:()=>button.handlers.click()};
}
async function run(){
  const setup=session();
  const challenge=setup.challenge;
  const result=setup.context.challengeNumericResult(challenge);
  const expected=[3.3969838619232178,34.89698386192322,41803,30359,83607];
  assert.deepEqual(Array.from(result.results,field=>field.answer),expected);
  const doubled=JSON.parse(JSON.stringify(challenge));doubled.memoryBudget.parameters*=2;
  const variant=setup.context.challengeNumericResult(doubled);
  assert.equal(variant.results[0].answer,expected[0]+1500000000/2**30,'weight parameter drives the calculation');
  assert.equal(variant.results[2].answer,expected[3],'doubling 4-bit parameter count has the same weight budget as 8-bit');
  const correct=Object.fromEntries(result.results.map(field=>[field.id,field.integer?String(field.answer):field.answer.toFixed(6)]));
  assert.equal(setup.context.challengeNumericResult(challenge,correct).count,5,'six-decimal GiB values pass');
  const numericFormats={...correct,total_gqa:'３．３９６９８４',total_mha:'37470351104/1073741824',context_base:'４１，８０３'};
  assert.equal(setup.context.challengeNumericResult(challenge,numericFormats).count,5,'fullwidth, grouped integer, and fraction input pass');
  assert.equal(setup.context.challengeNumericResult(challenge,{...correct,total_gqa:'3.396983'}).count,4,'GiB outside rounding tolerance fails');
  assert.equal(setup.context.challengeNumericResult(challenge,{...correct,context_base:'41803.0001'}).count,4,'context must be an exact integer');
  assert.equal(setup.context.challengeNumericResult(challenge,{...correct,context_kv1:'83606'}).count,4,'flooring before the controlled variant is detected');
  assert.equal(setup.context.challengeNumericResult(challenge,{...correct,total_gqa:''}).count,4,'blank is not zero');
  const initial=Engine.normalize({});
  initial.challenges[challenge.id]={checks:challenge.rubric.map(item=>item.label),evidence:'原有的記憶體推導與自評',at:'2026-12-07T00:00:00.000Z'};
  const app=session(initial);
  await app.render();
  assert.equal(app.saves(),0);
  assert.ok(app.main.innerHTML.includes('100/100 · 數值 未核對'),'self score is separate from objective checks');
  assert.equal((app.main.innerHTML.match(/data-challenge-number=/g)||[]).length,5);
  assert.ok(app.main.innerHTML.indexOf('class="challenge-numeric"')>app.main.innerHTML.indexOf('<details class="challenge-rubric">'));
  assert.ok(app.main.innerHTML.includes('8 KV heads、batch 1'),'controlled-variant assumptions are visible');
  for(const input of Object.values(app.inputs))input.value='0';
  app.verify();
  let record=app.context.state.challenges[challenge.id];
  assert.equal(record.numericCheck.attempts,1);
  assert.equal(Object.values(record.numericCheck.results).filter(Boolean).length,0);
  assert.equal(app.score.textContent,'100/100 · 數值 0/5');
  for(const input of Object.values(app.inputs))assert.equal(input.attributes['aria-invalid'],'true');
  const partial={...correct,context_base:'41804',context_kv1:'83606'};
  for(const [id,value] of Object.entries(partial))app.inputs[id].value=value;
  app.verify();
  record=app.context.state.challenges[challenge.id];
  assert.equal(record.numericCheck.attempts,2);
  assert.equal(Object.values(record.numericCheck.results).filter(Boolean).length,3);
  assert.equal(app.score.textContent,'100/100 · 數值 3/5');
  assert.ok(app.feedback.innerHTML.includes('原設定最大 context（tokens）：'));
  assert.ok(app.feedback.innerHTML.includes('僅 KV 改為 1 byte（tokens）：'));
  assert.ok(!app.feedback.innerHTML.includes('僅權重改為 8-bit（tokens）：'),'correct field has no error hint');
  assert.equal(record.evidence,'原有的記憶體推導與自評');
  assert.equal(record.checks.length,4);
  const partialReload=session(JSON.parse(app.persisted()));
  await partialReload.render();
  assert.ok(partialReload.main.innerHTML.includes('100/100 · 數值 3/5'));
  assert.ok(partialReload.main.innerHTML.includes('value="41804"'));
  assert.equal(partialReload.context.state.challenges[challenge.id].numericCheck.attempts,2);
  for(const [id,value] of Object.entries(correct))app.inputs[id].value=value;
  app.input('context_base');
  record=app.context.state.challenges[challenge.id];
  assert.equal(record.numericCheck.checked,false);
  assert.equal(record.numericCheck.attempts,2);
  assert.equal(Object.keys(record.numericCheck.results).length,0);
  assert.equal(app.score.textContent,'100/100 · 數值 待復驗');
  const pendingBackup=JSON.stringify(app.context.exportLearningState());
  const pendingRestore=session();
  pendingRestore.context.state=pendingRestore.context.importLearningState(pendingBackup).state;
  assert.equal(pendingRestore.context.state.challenges[challenge.id].numericCheck.checked,false);
  assert.equal(pendingRestore.context.state.challenges[challenge.id].numericCheck.attempts,2);
  assert.equal(pendingRestore.context.state.challenges[challenge.id].numericCheck.values.context_base,'41803');
  app.verify();
  record=app.context.state.challenges[challenge.id];
  assert.equal(record.numericCheck.attempts,3);
  assert.equal(Object.values(record.numericCheck.results).filter(Boolean).length,5);
  assert.equal(app.score.textContent,'100/100 · 數值 5/5');
  assert.ok(app.feedback.innerHTML.includes('5/5 數值通過。'));
  for(const input of Object.values(app.inputs))assert.equal(input.attributes['aria-invalid'],'false');
  app.evidence.value='保留原推導，補上三種 context 的比較。';
  app.main.handlers.input({target:app.evidence});
  app.checks.delete(challenge.rubric[0].label);
  app.context.saveChallenge(app.container);
  record=app.context.state.challenges[challenge.id];
  assert.equal(record.numericCheck.checked,true,'editing evidence or self rating keeps numeric verification');
  assert.equal(record.numericCheck.attempts,3);
  assert.equal(app.score.textContent,'70/100 · 數值 5/5');
  const snapshot=JSON.stringify(record);
  const reloaded=session(JSON.parse(app.persisted()));
  await reloaded.render();
  assert.ok(reloaded.main.innerHTML.includes('70/100 · 數值 5/5'));
  assert.equal(JSON.stringify(reloaded.context.state.challenges[challenge.id]),snapshot);
  const backup=JSON.stringify(app.context.exportLearningState());
  const imported=session();
  imported.context.state=imported.context.importLearningState(backup).state;
  assert.equal(JSON.stringify(imported.context.state.challenges[challenge.id]),snapshot,'actual app backup wrappers retain values, results, attempts, self checks and evidence');
  const other=setup.context.window.SKILL_CHALLENGES.find(item=>item.id!==challenge.id);
  assert.equal(setup.context.challengeNumericResult(other),null);
  assert.equal(setup.context.challengeNumericMarkup(other,{}),'');
  console.log(JSON.stringify({ok:true,expected,checks:[
    'expected values follow the memory formula and change when parameters change',
    'six-decimal rounding, fullwidth and fractions pass; wrong, blank and fractional contexts fail',
    'all-wrong, partial and all-correct button checks identify only the incorrect fields',
    'input changes require re-verification without increasing attempts',
    'self assessment and evidence remain independent from objective 0/5, 3/5 and 5/5 results',
    'reload and actual app backup/import preserve values, results, attempts and pending status',
    'other challenges retain their existing workflow'
  ]},null,2));
}
run().catch(error=>{console.error(error);process.exitCode=1;});
