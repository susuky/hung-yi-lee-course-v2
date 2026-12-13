'use strict';
// Run the actual topic renderer with the production metadata and search scorer.
const fs=require('node:fs'),path=require('node:path'),vm=require('node:vm'),assert=require('node:assert/strict');
const root=path.resolve(__dirname, '..', '..', 'course'),loads=[];
global.window=global;
global.document={createElement(){return {remove(){}}},head:{appendChild(element){loads.push(element.src);throw new Error('Topic search must not load the corpus or lesson bodies');}}};
vm.runInThisContext(fs.readFileSync(path.join(root,'data/lessons.js'),'utf8'));
vm.runInThisContext(fs.readFileSync(path.join(root,'assets/ui/search.js'),'utf8'));
const source=fs.readFileSync(path.join(root,'app.js'),'utf8').replace(/\r\n/g,'\n');
const start=source.indexOf('  function renderTopics('),end=source.indexOf('\n  function renderRoutePage(',start);
assert.ok(start>=0&&end>start,'actual topic renderer exists');
const renderSource=source.slice(start,end);
const ids=['singular-value-decomposition-2016','basis-machine-learning-2016','matrix-factorization-2017','pca'];
const items=ids.map(id=>LESSONS.find(lesson=>lesson.id===id));
assert.ok(items.every(Boolean),'fixture references real metadata');
function render(query='',read='',completed={}){
  const result={ids:[],url:''},elements={};
  function element(id){return elements[id]||(elements[id]={value:id==='lesson-query'?query:'',isConnected:true,addEventListener(){},textContent:'',innerHTML:''});}
  const context={window:{LectureSearch},lessons:LESSONS,ready:LESSONS,topics:['線性代數'],subjectDescriptions:{},subjectLessons:()=>items,
    renderRevision:1,filterTimer:null,state:{completed},main:{innerHTML:''},renderNavigation(){},setBreadcrumbs(){},
    format:String,esc:String,href:(kind,id)=>'#/'+kind+'/'+encodeURIComponent(id),listLessons:lessons=>{result.ids=Array.from(lessons,lesson=>lesson.id);return '<ul></ul>';},
    document:{getElementById:element},history:{replaceState(_state,_title,url){result.url=url;}},URLSearchParams,setTimeout,clearTimeout};
  vm.runInNewContext(renderSource,context);
  context.renderTopics('線性代數',new URLSearchParams({q:query,read}));
  result.count=element('lesson-count').textContent;
  return result;
}
assert.deepEqual(render().ids,ids,'empty query preserves the original curriculum order');
assert.deepEqual(render('   ').ids,ids,'whitespace-only query preserves the original curriculum order');
const pca=render('PCA');
assert.equal(pca.ids[0],'pca','explicit local concept query ranks its main lesson first');
assert.equal(pca.ids.length,4,'relevance sorting retains the other matching lessons');
assert.deepEqual(render('ＰＣＡ').ids,pca.ids,'local query uses the same NFKC normalization as global search');
assert.deepEqual(render('PCA','read',{pca:true}).ids,['pca'],'read-only filtering remains effective');
const unread=render('PCA','unread',{pca:true});
assert.ok(!unread.ids.includes('pca')&&unread.ids.length===3,'unread filtering remains effective');
assert.deepEqual(render('','unread',{pca:true}).ids,ids.slice(0,-1),'empty unread view preserves curriculum order');
assert.deepEqual(render('zz_no_local_match_987654').ids,[],'nonmatching query remains empty');
assert.equal(loads.length,0,'local ranking loads no index shard or lesson body');
console.log(JSON.stringify({ok:true,localQuery:'PCA',first:pca.ids[0],matchingLessons:pca.ids.length,emptyOrder:'preserved',readFilters:'passed',fullwidth:'passed',extraScriptLoads:loads.length},null,2));
