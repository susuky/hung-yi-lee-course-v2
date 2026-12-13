'use strict';
const assert=require('node:assert/strict');
const fs=require('node:fs');
const path=require('node:path');
const vm=require('node:vm');
const ROOT=path.resolve(__dirname, '..', '..', 'course');
const Engine=require('../../course/assets/ui/study-engine.js');
const source=fs.readFileSync(path.join(ROOT,'app.js'),'utf8').replace(/\r\n?/g,'\n');
function functionSource(name){const start=source.search(new RegExp('  (?:async )?function '+name+'\\('));assert.ok(start>=0,name);const closing=source.indexOf('\n  }\n',start);assert.ok(closing>start,'function boundary: '+name);return source.slice(start,closing+5);}
const index={window:{}};vm.runInNewContext(fs.readFileSync(path.join(ROOT,'data/lessons.js'),'utf8'),index);
const lessons=index.window.LESSONS;
const records=new Map();
const context={engine:Engine,state:Engine.normalize({}),byId:new Map(lessons.map(x=>[x.id,{...x}])),ready:lessons,subjectOf:x=>x.topic,coreLessons:()=>lessons,sessionStorage:{getItem:key=>records.get(key)||null,setItem:(key,value)=>records.set(key,value)},Math,JSON,URLSearchParams,esc:x=>String(x??''),displayDate:String,answerMarkup:()=>'<p>ANSWER_ALREADY_REVEALED</p>'};
vm.createContext(context);
for(const name of ['practiceLesson','quizOptionOrder','quizHistoryItems', 'quizMarkup'])vm.runInContext(functionSource(name),context);
for(const lesson of lessons){const choice=context.practiceLesson(lesson.id);assert.ok(choice&&choice.exerciseCount>0,'practice destination: '+lesson.id);if(lesson.exerciseCount>0)assert.equal(choice.id,lesson.id);}
const emptyIds=lessons.filter(x=>!x.exerciseCount).map(x=>x.id);assert.equal(emptyIds.length,2);
for(const id of emptyIds)assert.ok(context.byId.get(id).related.includes(context.practiceLesson(id).id),'prefer related lesson: '+id);
const exercise={id:'shuffle-regression',question:'Choose the correct value.',options:['zero','one','two','three'],answer:2,explanation:'two'};
const lesson={id:'flow-regression',exercises:[exercise],sections:[]};
let previous;
for(let attempt=0;attempt<20;attempt++){
 const order=Array.from(context.quizOptionOrder(lesson,exercise));
 assert.deepEqual([...order].sort(),[0,1,2,3]);
 assert.deepEqual(Array.from(context.quizOptionOrder(lesson,exercise)),order,'reload preserves pending order');
 if(previous)assert.notDeepEqual(order,previous,'new attempt changes option order');
 const markup=context.quizMarkup(lesson,0,true,true);
 for(const match of markup.matchAll(/value="(\d+)"[^>]*><span>([^<]+)<\/span>/g))assert.equal(match[2],exercise.options[Number(match[1])]);
 assert.ok(!markup.includes('ANSWER_ALREADY_REVEALED'),'fresh recall hides feedback');
 const recorded=Engine.recordAnswer(context.state,lesson,exercise,2);
 assert.equal(recorded.correct,true);assert.equal(recorded.selected,2);previous=order;
}
const checks=['694 lesson practice destinations resolve to available exercises','zero-exercise guest lessons prefer related exercises','20 shuffled attempts retain original option indices and scoring','pending option order survives repeated render','new practice hides prior answer'];
function staleFilter(name){
 let elements={},pending,rendered=[];
 function element(id){
  return elements[id]||(elements[id]={
   isConnected:true,value:'',listeners:{},
   addEventListener(type,fn){this.listeners[type]=fn},setAttribute(){},
   set textContent(value){this.text=value;rendered.push([id,value])},
   set innerHTML(value){this.html=value;rendered.push([id,value])}
  });
 }
 const sharedLesson={id:'l',title:'Shared lesson',summary:'One lesson, separate original topics',keywords:[],minutes:20};
 const row={id:'r',title:'First original topic',courses:['c'],categories:['lecture'],ready_lesson_ids:['l'],lesson_sections:{l:'first-section'}};
 const second={...row,id:'r2',title:'Second original topic',lesson_sections:{l:'second-section'}};
 const material={...row,id:'r3',title:'Original material',ready_lesson_ids:[],lesson_sections:{},links:[{url:'https://example.org/material'}]};
 const rows=name==='renderCourse'?[row,second,material]:[row];
 const course={id:'c',family:'Machine Learning',year:2026,title:'Course',url:'https://example.org/course'};
 const c={
  renderRevision:1,filterTimer:null,ready:[sharedLesson],topics:[],subjectDescriptions:{},
  renderNavigation(){},setBreadcrumbs(){},format:String,esc:String,subjectCards:()=>'',
  href:(kind,id)=>'#/'+kind+'/'+id,listLessons:()=>'<ol>lessons</ol>',state:{completed:{}},main:{innerHTML:''},
  document:{getElementById:element,querySelectorAll:()=>[]},history:{replaceState(){}},URLSearchParams,
  setTimeout:fn=>{pending=fn;return 1},clearTimeout(){},getYear:x=>x.year,
  compareCourses:(a,b)=>b.year-a.year,unique:x=>[...new Set(x)],catalog:{courses:[course]},
  familyLabels:{},courseName:x=>x.title,rowsForCourse:()=>rows,
  lessonsForRows:items=>items.some(item=>item.ready_lesson_ids.includes('l'))?[sharedLesson]:[],
  categoriesForRow:x=>x.categories,courseById:new Map([['c',course]]),external:()=>'',icon:()=>'',
  galleryImage:()=>'<img alt="">',
  lessonHref:(id,unit,section)=>'#/lesson/'+id+(section?'?section='+section:''),
  window:{LectureGallery:{
   card:options=>'<li class="gallery-item"><a href="'+options.href+'">'+options.title+'</a><p>'+options.summary+'</p></li>',
   sourceCover:()=>({}),coverMarkup:()=>'<img alt="">'
  }}
 };
 vm.createContext(c);for(const helper of ['courseEntriesForRows','courseEntryMatches'])vm.runInContext(functionSource(helper),c);vm.runInContext(functionSource(name),c);
 if(name==='renderTopics')c[name]('all');else if(name==='renderCourse')c[name]('c');else c[name]();
 if(name==='renderCourse'){
  const markup=element('course-rows').html;
  assert.ok(markup.includes('gallery-grid course-row-gallery'),'course retains shared gallery layout');
  for(const [title,section] of [['First original topic','first-section'],['Second original topic','second-section']]){
   assert.ok(markup.includes('href="#/lesson/l?section='+section+'">'+title+'</a>'),'distinct topic title and independent section anchor: '+section);
   assert.ok(!markup.includes('原課列：'+title),'chapter card omits redundant topic summary: '+section);
  }
  assert.ok(markup.includes('Original material'),'original material remains available');
  assert.equal(element('course-row-count').text,'1 篇講義 · 3 個課程入口','count unique lessons and all independent entries');
  checks.push('shared lessons preserve every original topic and section anchor, with accurate course counts');
 }
 const query=element(name==='renderTopics'?'lesson-query':name==='renderCourse'?'course-row-query':'course-query');
 query.value='changed';query.listeners.input();
 const before=rendered.length;c.renderRevision++;query.isConnected=false;pending();
 assert.equal(rendered.length,before,name+' ignores callback after navigation');
 c.renderRevision--;query.listeners.input();pending();
 assert.equal(rendered.length,before,name+' ignores detached DOM even at same revision');
 checks.push(name+' drops delayed callback after navigation or same-page remount');
}
for(const name of ['renderTopics','renderCourses','renderCourse'])staleFilter(name);
console.log(JSON.stringify({ok:true,checks},null,2));
