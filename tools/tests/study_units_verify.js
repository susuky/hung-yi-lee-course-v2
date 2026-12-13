'use strict';
const fs=require('fs'),path=require('path'),vm=require('vm'),os=require('os');
const root=path.resolve(__dirname, '..', '..', 'course'),out=fs.mkdtempSync(path.join(os.tmpdir(),'hylee-study-tests-'));
const errors=[],stats={lessons:0,questions:0,units:0,slicedUnits:0,fragmentedSections:0,minutes:0,maxUnitMinutes:0,routeCount:0};
const context={URL,history:{},document:{currentScript:{src:'http://127.0.0.1:18796/app.js?v=independent-review'}},window:{StudyEngine:require(path.join(root,'assets/ui/study-engine.js'))}};
vm.runInNewContext(fs.readFileSync(path.join(root,'data/lessons.js'),'utf8'),context);
const metadata=context.window.LESSONS,byId=new Map(metadata.map(x=>[x.id,x]));
const counts=value=>{const map=new Map();for(const w of String(value).replace(/<[^>]*>/g,' ').match(/[\p{L}\p{N}_]+/gu)||[])map.set(w,(map.get(w)||0)+1);return map;};
function issue(type,lesson,detail){errors.push({type,lesson,...detail});}
const longest=[];
async function inspectLesson(meta){
 const p=path.join(root,'data','lesson-pages',meta.id+'.js');
 let source;try{source=await fs.promises.readFile(p,'utf8');}catch(e){issue('missing-or-unreadable-page',meta.id,{message:e.message});return;}
 const c={window:{LESSON_PAGES:{}}};try{vm.runInNewContext(source,c);source=null;}catch(e){issue('page-parse',meta.id,{message:e.message});return;}
 const lesson=c.window.LESSON_PAGES?.[meta.id];
 if(!lesson){issue('missing-page-object',meta.id,{});return;}
 const units=lesson.studyUnits||lesson.units||[],sections=lesson.sections||[],exercises=lesson.exercises||[];
 stats.lessons++;stats.questions+=exercises.length;stats.units+=units.length;stats.minutes+=units.reduce((n,u)=>n+u.minutes,0);
 if(!units.length)issue('missing-units',meta.id,{});
 if(meta.unitCount!==units.length)issue('metadata-unit-count',meta.id,{metadata:meta.unitCount,actual:units.length});
 if(!meta.firstUnit||meta.firstUnit.id!==units[0]?.id||meta.firstUnit.minutes!==units[0]?.minutes)issue('metadata-first-unit',meta.id,{metadata:meta.firstUnit,actual:units[0]?{id:units[0].id,minutes:units[0].minutes}:null});
 const ids=new Set(),sectionIds=new Set(sections.map(s=>s.id)),usedSections=new Set(),qcounts=new Map(),fragments=new Map(),parts=new Map();
 for(const unit of units){
  if(unit.sectionRanges?.length||unit.sectionFragments?.length)stats.slicedUnits++;
  if(ids.has(unit.id))issue('duplicate-unit-id',meta.id,{unit:unit.id});ids.add(unit.id);
  stats.maxUnitMinutes=Math.max(stats.maxUnitMinutes,unit.minutes);
  if(!Number.isFinite(unit.minutes)||unit.minutes<1||unit.minutes>30)issue('unit-time',meta.id,{unit:unit.id,minutes:unit.minutes});
  for(const sid of unit.sectionIds||[]){usedSections.add(sid);if(!sectionIds.has(sid))issue('unit-unknown-section',meta.id,{unit:unit.id,section:sid});}
  for(const q of unit.exerciseIndices||[]){qcounts.set(q,(qcounts.get(q)||0)+1);if(q<0||q>=exercises.length)issue('unit-unknown-question',meta.id,{unit:unit.id,question:q});}
  for(const f of unit.sectionFragments||[]){if(!fragments.has(f.sectionId))fragments.set(f.sectionId,[]);fragments.get(f.sectionId).push(f.html);}
  for(const f of unit.sectionParts||[]){if(!parts.has(f.sectionId))parts.set(f.sectionId,[]);parts.get(f.sectionId).push(f);}
 }
 for(const sid of sectionIds)if(!usedSections.has(sid))issue('section-missing-from-units',meta.id,{section:sid});
 for(let q=0;q<exercises.length;q++)if(qcounts.get(q)!==1)issue('question-coverage',meta.id,{question:q,count:qcounts.get(q)||0});
 const duration=units.reduce((n,u)=>n+u.minutes,0);
 if(Math.abs(duration-Math.round(Number(meta.minutes)))>0)issue('minutes-total',meta.id,{expected:meta.minutes,actual:duration});
 for(const [sid,html] of fragments){
  stats.fragmentedSections++;
  const original=counts(sections.find(s=>s.id===sid)?.html),sliced=counts(html.join(' ')),missing=[];
  for(const [token,n] of original)if((sliced.get(token)||0)<n)missing.push({token,original:n,sliced:sliced.get(token)||0});
  if(missing.length)issue('fragment-content-missing',meta.id,{section:sid,missing:missing.slice(0,12),missingTokenKinds:missing.length});
 }
 for(const [sid,ranges] of parts){
  let offset=0;for(const range of ranges){if(range.start!==offset)issue('fragment-parts-gap-or-overlap',meta.id,{section:sid,expectedStart:offset,actualStart:range.start});offset=range.end;}
  if(offset!==ranges[0].total)issue('fragment-parts-incomplete',meta.id,{section:sid,expected:ranges[0].total,actual:offset});
 }
 longest.push({id:meta.id,minutes:meta.minutes,units:units.length,max:Math.max(...units.map(u=>u.minutes)),fragmentedSections:fragments.size,firstUnit:units[0]?.id});
}
async function main(){
 const ready=metadata.filter(meta=>meta.status==='ready');let next=0,completed=0;
 await Promise.all(Array.from({length:8},async()=>{while(next<ready.length){await inspectLesson(ready[next++]);completed++;if(completed%50===0)console.log('Reviewed '+completed+'/'+ready.length+' lesson pages');}}));
 const app=fs.readFileSync(path.join(root,'app.js'),'utf8');
vm.runInNewContext(app.slice(0,app.indexOf('  const main ='))+'globalThis.review={routeDefs,routeGuides,coreLessons};})();',context);
const routes=[];
for(const route of context.review.routeDefs){
 const id=route.id,core=context.review.coreLessons(id),ids=core.map(x=>x.id),position=new Map(ids.map((x,i)=>[x,i])),violations=[],cycles=[];
 function visit(id,stack,seen){if(stack.includes(id)){cycles.push([...stack.slice(stack.indexOf(id)),id]);return;}if(seen.has(id))return;seen.add(id);for(const dep of byId.get(id)?.prerequisites||[])visit(dep,[...stack,id],seen);}
 for(const item of core){const seen=new Set();function ancestors(id){for(const pre of byId.get(id)?.prerequisites||[]){if(seen.has(pre))continue;seen.add(pre);if(!byId.has(pre))issue('missing-prerequisite',id,{prerequisite:pre});if(position.has(pre)&&position.get(pre)>position.get(item.id))violations.push({lesson:item.id,prerequisite:pre,via:id});ancestors(pre);}}ancestors(item.id);visit(item.id,[],new Set());}
 const uniqueCycles=[...new Map(cycles.map(x=>[x.join('>'),x])).values()];
 if(violations.length||uniqueCycles.length)issue('route-prerequisites',id,{violations,cycles:uniqueCycles});
 routes.push({id,count:ids.length,ids,violations,cycles:uniqueCycles});stats.routeCount++;
}
longest.sort((a,b)=>b.minutes-a.minutes);
const report={generatedAt:new Date().toISOString(),stats,errors,longest:longest.slice(0,15),routes};
fs.mkdirSync(out,{recursive:true});fs.writeFileSync(path.join(out,'units-and-routes-code-review.json'),JSON.stringify(report,null,2));
console.log(JSON.stringify({stats,errorCount:errors.length,errors:errors.slice(0,30),longest:longest.slice(0,3)},null,2));
process.exitCode=errors.length?1:0;

}
main().catch(error=>{console.error(error.stack||String(error));process.exitCode=1;});
