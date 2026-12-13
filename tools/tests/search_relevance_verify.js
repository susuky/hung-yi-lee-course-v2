'use strict';
// Exercise the shipped index with the same script-loading API as the reader.
const fs=require('node:fs'),path=require('node:path'),vm=require('node:vm'),assert=require('node:assert/strict');
const root=path.resolve(__dirname, '..', '..', 'course');
global.window=global;
global.document={createElement(){return {remove(){}}},head:{appendChild(element){
  fs.readFile(path.join(root,decodeURIComponent(element.src.split('?')[0])),'utf8',(error,source)=>{
    if(error){element.onerror(error);return;}
    try{vm.runInThisContext(source);element.onload();}catch(error){element.onerror(error);}
  });
}}};
vm.runInThisContext(fs.readFileSync(path.join(root,'data/lessons.js'),'utf8'));
vm.runInThisContext(fs.readFileSync(path.join(root,'assets/ui/search.js'),'utf8'));
(async()=>{
  const expectations=[['attention','attention-basics'],['self attention','attention-basics'],['self-attention','attention-basics'],['自注意力','attention-basics'],['PCA','pca'],['ＰＣＡ','pca'],['CNN','cnn'],['反向傳播','backpropagation']];
  const results=[];
  for(const [query,id] of expectations){
    const preview=LectureSearch.preview(query);
    const actual=await LectureSearch.search(query,{limit:9});
    assert.equal(actual.results[0].lessonId,id,query+' should begin with its concept lesson');
    assert.equal(actual.results[0].sectionId,'',query+' should open the complete lesson');
    assert.equal(preview[0].lessonId,actual.results[0].lessonId,query+' should retain the first preview result');
    results.push({query,first:id});
  }
  const attention=await LectureSearch.search('attention',{limit:9});
  assert.ok(attention.results.some(row=>row.lessonId==='flash-attention'&&row.sectionId===''),'compound-title preview must survive the full index');
  assert.deepEqual(attention.results.slice(0,3).map(row=>row.lessonId),LectureSearch.preview('attention').slice(0,3).map(row=>row.lessonId),'first three overview results should not jump after loading');
  const formula=await LectureSearch.search('attention',{type:'formula',limit:9});
  assert.equal(formula.results.length,9);
  assert.ok(formula.results.every(row=>row.type==='formula'&&row.sectionId),'formula scope should retain actual section results');
  const teacher=await LectureSearch.search('teacher forcing',{limit:9});
  const gradient=teacher.results.find(row=>row.lessonId==='tts-tacotron-2020'&&row.sectionId==='feedback-gradient');
  assert.ok(gradient,'the reported teacher-forcing gradient result remains findable');
  assert.match(gradient.snippet,/u_2=\.5/,'simple inline values remain readable');
  for(const result of teacher.results)assert.doesNotMatch(result.snippet,/\\(?:begin|end|qquad|frac|hat)|\\[()[\]]/,'teacher-forcing cards contain no raw math markup');
  for(const query of ['teacher forcing','softmax','attention']){
    const results=await LectureSearch.search(query,{type:'formula',limit:9});
    assert.equal(results.results.length,9);
    for(const result of results.results){
      assert.ok(result.snippet.trim()&&result.type==='formula'&&result.sectionId);
      assert.doesNotMatch(result.snippet,/\\(?:begin|end|qquad|frac|hat)|\\[()[\]]/,'formula cards use readable excerpts');
    }
  }
  const missing=await LectureSearch.search('zz_relevance_no_match_987654');
  assert.equal(missing.results.length,0);
  console.log(JSON.stringify({ok:true,conceptQueries:results,compoundTitle:'passed',stablePreview:'passed',formulaScope:'passed',mathExcerpts:'passed',emptyQuery:'passed'},null,2));
})().catch(error=>{console.error(error);process.exitCode=1;});
