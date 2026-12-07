/* Browser-only reasoning exercises. Numeric checks and written reasoning stay separate. */
(() => {
  'use strict';
  const storageKey='hylee-reasoning-v1';
  const esc=value=>String(value??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  const cases=()=>Array.isArray(window.REASONING_CASES)?window.REASONING_CASES:[];
  const link=(id,route='')=>'#/reasoning'+(id?'?case='+encodeURIComponent(id):route?'?route='+encodeURIComponent(route):'');
  const lessonLink=c=>'#/lesson/'+encodeURIComponent(c.lessonId)+(c.sectionId?'?section='+encodeURIComponent(c.sectionId):'');
  function readState(){try{const value=JSON.parse(localStorage.getItem(storageKey)||'{}');return value&&typeof value==='object'&&!Array.isArray(value)?value:{};}catch{return {};}}
  function cleanRecord(value){
    const record={stages:{},updatedAt:typeof value?.updatedAt==='string'?value.updatedAt:''};
    if(value?.stages&&typeof value.stages==='object')for(const [key,stage] of Object.entries(value.stages)){
      if(!/^[01]$/.test(key)||!stage||typeof stage!=='object')continue;
      record.stages[key]={values:{},reason:typeof stage.reason==='string'?stage.reason:'',checked:Boolean(stage.checked),attempts:Math.max(0,Number(stage.attempts)||0)};
      for(const [field,answer] of Object.entries(stage.values||{}))if(typeof answer==='string'||typeof answer==='number')record.stages[key].values[field]=String(answer);
    }
    return record;
  }
  const reasonSeparator='\n\n—— 同時編輯的另一份推理 ——\n\n';
  function mergeReason(current,incoming,base){
    const parts=current.split(reasonSeparator).filter(Boolean),index=base?parts.indexOf(base):-1;
    const added=incoming.split(reasonSeparator).filter(Boolean);
    if(index>=0)parts.splice(index,1,...added);
    else parts.push(...added);
    return [...new Set(parts.filter(Boolean))].join(reasonSeparator);
  }
  function writeRecord(id,index,changes,base={},verify=false){
    const state=readState(),record=cleanRecord(state[id]||{});
    const previous=record.stages[index]||{values:{},reason:'',checked:false,attempts:0};
    const stage={...previous,values:{...previous.values}};let conflict=false;
    for(const [field,value] of Object.entries(changes.values||{})){
      if(stage.values[field]!==value)stage.checked=false;
      stage.values[field]=value;
    }
    if(Object.prototype.hasOwnProperty.call(changes,'reason')){
      const before=base.reason||'',incoming=changes.reason;
      if(previous.reason!==before&&incoming!==before&&incoming!==previous.reason){
        stage.reason=mergeReason(previous.reason,incoming,before);conflict=true;
      }else if(incoming!==before)stage.reason=incoming;
    }
    if(verify){stage.checked=true;stage.attempts=previous.attempts+1;}
    record.stages[index]=stage;record.updatedAt=new Date().toISOString();state[id]=record;
    try{localStorage.setItem(storageKey,JSON.stringify(state));return {saved:true,record,conflict};}
    catch{return {saved:false,record,conflict};}
  }
  function parseNumber(value,field={}){
    let raw=String(value??'').normalize('NFKC').trim().replace(/\u2212/g,'-');
    const percent=raw.endsWith('%');if(percent)raw=raw.slice(0,-1).trim();
    if(/^[+-]?\d{1,3}(,\d{3})+(\.\d+)?$/.test(raw))raw=raw.replace(/,/g,'');
    const scalar=/^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?$/i;
    let number;
    if(raw.includes('/')){const parts=raw.split('/').map(x=>x.trim());if(parts.length!==2||!parts.every(x=>scalar.test(x))||Number(parts[1])===0)return null;number=Number(parts[0])/Number(parts[1]);}
    else{if(!scalar.test(raw))return null;number=Number(raw);}
    if(percent&&field.unit!=='%'&&field.unit!=='百分點')number/=100;
    return Number.isFinite(number)?number:null;
  }
  function grade(stage,values={}){
    const results=stage.fields.map(field=>{const value=parseNumber(values[field.id],field);return {id:field.id,value,correct:value!==null&&Math.abs(value-field.answer)<=field.tolerance+1e-10};});
    return {correct:results.every(r=>r.correct),count:results.filter(r=>r.correct).length,total:results.length,results};
  }
  function completion(c,record){return c.stages.filter((stage,i)=>record?.stages?.[i]?.checked&&grade(stage,record.stages[i].values).correct).length;}
  function coverFor(c,options){
    const result=typeof options.cover==='function'?options.cover(c.lessonId):window.LectureGallery?.cover?.(c.lessonId);
    return typeof result==='string'?{src:result,alt:c.title}:result||{};
  }
  function coverMarkup(c,options,hero=false){
    const cover=coverFor(c,options);
    if(cover.src)return '<img src="'+esc(cover.src)+'" alt="'+esc(cover.alt||c.title)+'" loading="'+(hero?'eager':'lazy')+'" decoding="async" width="640" height="360">';
    return '<svg viewBox="0 0 640 360" role="img" aria-label="'+esc(c.title)+'"><rect width="640" height="360" fill="#e8eef4"/><path d="M85 275V65M85 275H560M100 240Q230 255 330 110T550 100" fill="none" stroke="#32647e" stroke-width="5"/><circle cx="330" cy="110" r="12" fill="#d48243"/></svg>';
  }
  function card(c,record,options){
    const count=completion(c,record);
    return '<li class="reasoning-item"><a class="reasoning-card" href="'+link(c.id)+'"><figure>'+coverMarkup(c,options)+'<span class="reasoning-cover-label">'+esc(c.route)+'</span></figure><div class="reasoning-card-body"><div class="reasoning-card-meta"><span>'+c.minutes+' 分鐘</span><span>'+count+'/2 情境通過</span></div><h2>'+esc(c.title)+'</h2><p>'+esc(c.teaser)+'</p><span class="reasoning-card-action">'+(count===2?'換個角度再試':'動手推理')+' <span aria-hidden="true">↗</span></span></div></a></li>';
  }
  function stageMarkup(c,stage,index,record){
    const saved=record.stages?.[index]||{values:{},reason:'',checked:false};
    const result=grade(stage,saved.values),checked=saved.checked;
    return '<section class="reasoning-stage" data-reasoning-stage="'+index+'"><header><span class="reasoning-step">'+(index+1)+'</span><h2>'+esc(stage.title)+'</h2><span class="reasoning-stage-status">'+(checked&&result.correct?'數值通過':'')+'</span></header><p class="reasoning-scenario">'+esc(stage.scenario)+'</p><form class="reasoning-form" data-reasoning-form="'+index+'"><div class="reasoning-fields">'+stage.fields.map(field=>{
      const r=result.results.find(r=>r.id===field.id),invalid=checked&&!r.correct;
      return '<div class="reasoning-field"><label for="reasoning-'+index+'-'+esc(field.id)+'">'+esc(field.label)+(field.unit?' <span>('+esc(field.unit)+')</span>':'')+'</label><input id="reasoning-'+index+'-'+esc(field.id)+'" data-reasoning-input="'+esc(field.id)+'" name="'+esc(field.id)+'" type="text" inputmode="decimal" autocomplete="off" spellcheck="false" aria-describedby="reasoning-help-'+index+'-'+esc(field.id)+'" aria-invalid="'+invalid+'" value="'+esc(saved.values?.[field.id]||'')+'"><small id="reasoning-help-'+index+'-'+esc(field.id)+'">小數或分數 · 誤差 ≤ '+field.tolerance+(field.unit?' '+esc(field.unit):'')+'</small></div>';
    }).join('')+'</div><label class="reasoning-prompt" for="reasoning-note-'+index+'">'+esc(stage.reasonPrompt)+'</label><textarea id="reasoning-note-'+index+'" data-reasoning-note="'+index+'" rows="3" placeholder="寫下你的推理、假設與想驗證的反例…">'+esc(saved.reason)+'</textarea><div class="reasoning-submit-row"><button type="submit" class="button-link button-primary">驗證數值</button><span class="reasoning-save-status" role="status"></span></div><div class="reasoning-feedback '+(checked?(result.correct?'is-correct':'is-retry'):'')+'" role="status" aria-live="polite">'+(checked?feedback(stage,result):'')+'</div></form><details class="reasoning-derivation"><summary>看推導與判斷依據</summary><ol>'+stage.derivation.map(line=>'<li>'+esc(line)+'</li>').join('')+'</ol></details></section>';
  }
  function feedback(stage,result){
    if(result.correct)return '<strong>'+result.total+'/'+result.total+' 個數值正確。</strong> 把你的推理與下方推導對照，確認能說明條件改變的影響。';
    const hints=stage.fields.flatMap((field,i)=>{
      const answer=result.results[i];
      if(answer.correct)return [];
      return [esc(field.label)+'：'+(answer.value===null?'請填入有效數值，可用 0.75、3/4 或 75% 等格式。':esc(field.hint))];
    });
    return '<strong>'+result.count+'/'+result.total+' 個數值正確。</strong> '+hints.join(' ');
  }
  function render(root,options={}){
    const all=cases(),state=readState(),c=all.find(c=>c.id===options.caseId);
    if(!c){
      const route=all.some(c=>c.routeId===options.routeId)?options.routeId:'';
      const filtered=route?all.filter(c=>c.routeId===route):all;
      const passed=all.filter(c=>completion(c,state[c.id])===2).length;
      root.innerHTML='<div class="page reasoning-view"><header class="reasoning-heading"><div><h1>推理實驗</h1><p>先預測，再算一次，最後改變條件。</p></div><div class="reasoning-controls"><span>'+passed+'/'+all.length+' 案例通過</span><label class="sr-only" for="reasoning-route">推理實驗路線</label><select id="reasoning-route"><option value="">全部路線</option>'+all.map(c=>'<option value="'+esc(c.routeId)+'"'+(route===c.routeId?' selected':'')+'>'+esc(c.route)+'</option>').join('')+'</select></div></header><ul class="reasoning-grid">'+filtered.map(c=>card(c,state[c.id],options)).join('')+'</ul></div>';
      root.querySelector('#reasoning-route').addEventListener('change',event=>{location.hash=link('',event.target.value);});
      document.title='推理實驗｜李宏毅・學習講義';return;
    }
    const record=cleanRecord(state[c.id]||{});
    const next=all[(all.indexOf(c)+1)%all.length];
    const nextCard=window.LectureGallery.list([{id:next.lessonId,href:link(next.id),title:next.title,image:coverFor(next,options),badge:'下一個實驗',meta:[next.route,next.minutes+' 分鐘',completion(next,state[next.id])+'/2 情境通過']}],{className:'gallery-grid--compact reasoning-next',label:'下一個推理實驗'});
    root.innerHTML='<div class="page reasoning-view reasoning-detail"><nav class="reasoning-top"><a href="'+link('',options.routeId||'')+'">← 全部實驗</a><span>'+esc(c.route)+' · '+c.minutes+' 分鐘</span></nav><header class="reasoning-case-heading"><div><h1>'+esc(c.title)+'</h1><p>'+esc(c.teaser)+'</p><div class="reasoning-case-links"><a href="'+lessonLink(c)+'">回到相關講義 ↗</a><button type="button" class="reasoning-download">下載 Python 練習</button></div><p class="reasoning-overall" role="status"></p></div><figure>'+coverMarkup(c,options,true)+'</figure></header>'+c.stages.map((stage,i)=>stageMarkup(c,stage,i,record)).join('')+'<footer class="reasoning-end"><span>數值由程式驗證；推理筆記保留供你對照推導。</span>'+nextCard+'</footer></div>';
    const view=root.querySelector('.reasoning-view');let latestRecord=record;
    const updateOverall=()=>{const notes=Object.values(latestRecord.stages||{}).filter(s=>s.reason?.trim()).length;view.querySelector('.reasoning-overall').textContent=completion(c,latestRecord)+'/2 情境數值通過'+(notes?' · 已寫 '+notes+' 則推理':'');};
    // Compare with this form's displayed snapshot, then patch the latest stored stage.
    const collect=(index,form)=>{
      const previous=record.stages[index]||{},changes={values:{}};
      form.querySelectorAll('[data-reasoning-input]').forEach(input=>{const field=input.dataset.reasoningInput;if(input.value!==(previous.values?.[field]??''))changes.values[field]=input.value;});
      const reason=form.querySelector('textarea').value;if(reason!==(previous.reason||''))changes.reason=reason;
      return changes;
    };
    const refreshForm=(index,form,stage)=>{
      form.querySelectorAll('[data-reasoning-input]').forEach(input=>{const value=stage.values[input.dataset.reasoningInput]||'';if(input.value!==value)input.value=value;});
      const note=form.querySelector('textarea');
      if(note.value!==stage.reason){
        const before=note.value,start=note.selectionStart,end=note.selectionEnd;
        const offset=before&&stage.reason.endsWith(before)?stage.reason.length-before.length:0;
        note.value=stage.reason;
        if(typeof start==='number'&&typeof note.setSelectionRange==='function')note.setSelectionRange(start+offset,end+offset);
      }
      const result=grade(c.stages[index],stage.values),node=form.querySelector('.reasoning-feedback');
      node.innerHTML=stage.checked?feedback(c.stages[index],result):'';node.className='reasoning-feedback '+(stage.checked?(result.correct?'is-correct':'is-retry'):'');
      for(const r of result.results)form.querySelector('[data-reasoning-input="'+r.id+'"]').setAttribute('aria-invalid',String(stage.checked&&!r.correct));
      form.closest('section').querySelector('.reasoning-stage-status').textContent=stage.checked&&result.correct?'數值通過':'';
    };
    const persist=(index,form,verify=false)=>{
      const result=writeRecord(c.id,index,collect(index,form),record.stages[index],verify);
      if(result.saved){latestRecord=result.record;record.stages[index]=result.record.stages[index];refreshForm(index,form,record.stages[index]);}
      form.querySelector('.reasoning-save-status').textContent=result.saved?(result.conflict?'已儲存，兩份推理均已保留':'已儲存'):'儲存失敗，請先複製這份推理';
      updateOverall();
    };
    view.addEventListener('input',event=>{
      const form=event.target.closest('[data-reasoning-form]');if(!form)return;
      persist(Number(form.dataset.reasoningForm),form);
    });
    view.addEventListener('submit',event=>{
      const form=event.target.closest('[data-reasoning-form]');if(!form)return;event.preventDefault();
      persist(Number(form.dataset.reasoningForm),form,true);
    });
    view.querySelector('.reasoning-download').addEventListener('click',()=>{const blob=new Blob([starterFor(c.id)],{type:'text/x-python;charset=utf-8'}),url=URL.createObjectURL(blob),a=document.createElement('a');a.href=url;a.download=c.id+'-practice.py';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);});
    updateOverall();document.title=c.title+'｜推理實驗';
  }
  function exportState(){return {version:1,records:readState()};}
  function mergeImportedRecord(current,incoming){
    const incomingNewer=incoming.updatedAt>current.updatedAt;
    const merged={stages:{...current.stages},updatedAt:incomingNewer?incoming.updatedAt:current.updatedAt};
    for(const [index,added] of Object.entries(incoming.stages)){
      const before=current.stages[index];
      if(!before){merged.stages[index]=added;continue;}
      const values={...before.values};
      for(const [field,value] of Object.entries(added.values)){
        const existing=values[field];
        if(existing===undefined||!existing.trim()||(value.trim()&&incomingNewer))values[field]=value;
      }
      // A new combination needs verification; an unchanged verified answer keeps it.
      const matches=stage=>Object.keys({...stage.values,...values}).every(field=>(stage.values[field]??'')===(values[field]??''));
      merged.stages[index]={
        values,reason:mergeReason(before.reason,added.reason),
        checked:Boolean((before.checked&&matches(before))||(added.checked&&matches(added))),
        attempts:Math.max(before.attempts,added.attempts)
      };
    }
    return merged;
  }
  function importState(data){
    if(!data||typeof data!=='object'||data.version!==1||!data.records||typeof data.records!=='object')return 0;
    const state=readState(),known=new Set(cases().map(c=>c.id));let count=0;
    for(const [id,value] of Object.entries(data.records))if(known.has(id)&&value&&typeof value==='object'){
      state[id]=mergeImportedRecord(cleanRecord(state[id]||{}),cleanRecord(value));count++;
    }
    localStorage.setItem(storageKey,JSON.stringify(state));return count;
  }
  const labs={
    'gradient-step':{signature:'solve(w, eta, steps)',doc:'For L(w)=(w-3)**2, return (final_w, final_loss) after SGD steps.',tests:[['solve(0, 0.75, 1)',[4.5,2.25]],['solve(0, 1.2, 2)',[-2.88,34.5744]],['solve(1, 0.25, 2)',[2.5,0.25]]]},
    'pca-units':{signature:'solve(var_x, var_y, point)',doc:'Diagonal centered covariance. Retain its largest-variance axis. Return (retained_fraction, point_squared_reconstruction_error). Variances differ.',tests:[['solve(9, 1, (3, 1))',[0.9,1]],['solve(9, 16, (3, 4))',[0.64,9]],['solve(1, 4, (2, 7))',[0.8,4]]]},
    'attention-mask':{signature:'solve(logits, values, keep)',doc:'Apply boolean keep mask BEFORE softmax. Return the weighted scalar value. At least one position is kept; use stable softmax.',tests:[['solve([0, math.log(3)], [2, 6], [True, True])',5],['solve([0, math.log(3)], [2, 6], [True, False])',2],['solve([1000, 1000], [3, 7], [True, True])',5]]},
    'batch-weighting':{signature:'solve(sizes, mean_gradients, w, eta)',doc:'Combine sample-mean gradients evaluated at the same w. Return (full_batch_mean_gradient, updated_w).',tests:[['solve([3, 1], [2, 8], 10, 0.1)',[3.5,9.65]],['solve([1, 3], [2, 8], 10, 0.1)',[6.5,9.35]],['solve([2, 2, 1], [1, 3, 10], 0, 0.5)',[3.6,-1.8]]]},
    'retrieval-ranking':{signature:'solve(relevance, total_relevant)',doc:'Return (precision, recall, reciprocal_rank) for nonempty unique retrieved items. Use RR=0 when no relevant item was retrieved.',tests:[['solve([0, 1, 0, 1], 4)',[0.5,0.5,0.5]],['solve([1, 1, 0, 0], 4)',[0.5,0.5,1]],['solve([0, 0, 0], 5)',[0,0,0]]]},
    'diffusion-error':{signature:'solve(x0, epsilon, predicted_epsilon, alpha_bar)',doc:'Return (noised_xt, reconstructed_x0). Use the cumulative alpha_bar in (0,1), as in the exercise.',tests:[['solve(2, -1, -0.5, 0.64)',[1,1.625]],['solve(2, -1, -0.5, 0.36)',[0.4,4/3]],['solve(3, 1, 1, 0.25)',[1.5+Math.sqrt(0.75),3]]]},
    'ctc-paths':{signature:'solve(frames, probability_a)',doc:'Enumerate binary CTC paths (A/blank), merge adjacent repeats, then remove blanks. Return probabilities for ("", "A", "AA") in that order. Tests use <=3 frames.',tests:[['solve(2, 0.4)',[0.36,0.64,0]],['solve(3, 0.4)',[0.216,0.688,0.096]],['solve(1, 0.25)',[0.75,0.25,0]]]},
    'terminal-bootstrap':{signature:'solve(q, reward, gamma, next_max_q, terminal, eta)',doc:'Return (TD_target, updated_q). terminal is True only for a genuine terminal state with zero future return.',tests:[['solve(5, 2, 0.9, 8, False, 0.25)',[9.2,6.05]],['solve(5, 2, 0.9, 8, True, 0.25)',[2,4.25]],['solve(0, -1, 0.5, 4, False, 0.1)',[1,0.1]]]},
    'paired-evidence':{signature:'solve(n, improved, worsened)',doc:'Return (paired_mean_difference, sample_standard_error) as fractions, not percent. n>1 independent paired observations. d is +1/-1/0.',tests:[['solve(100, 10, 6)',[0.04,0.04]],['solve(100, 4, 0)',[0.04,Math.sqrt(3.84/9900)]],['solve(4, 2, 2)',[0,Math.sqrt(1/3)]]]},
    'loaded-divider':{signature:'solve(source_v, upper_kohm, lower_kohm, load_kohm=None)',doc:'Return (node_voltage_V, source_current_mA). Optional load is in parallel with lower resistor.',tests:[['solve(12, 2, 4)',[8,2]],['solve(12, 2, 4, 4)',[6,3]],['solve(10, 1, 1, 1)',[10/3,20/3]]]}
  };
  function starterFor(id){
    const lab=labs[id],c=cases().find(c=>c.id===id);if(!lab)return '';
    return '# '+c.title+'\n# Complete solve(), then run: python '+id+'-practice.py\n# No third-party packages required.\nimport math\nimport itertools\n\n\ndef '+lab.signature+':\n    """'+lab.doc+'"""\n    raise NotImplementedError("Replace this line with your implementation")\n\n\ndef close(actual, expected):\n    if isinstance(expected, (tuple, list)):\n        return isinstance(actual, (tuple, list)) and len(actual) == len(expected) and all(close(a, b) for a, b in zip(actual, expected))\n    return math.isclose(actual, expected, rel_tol=1e-7, abs_tol=1e-7)\n\n\nif __name__ == "__main__":\n'+lab.tests.map(([call,expected],i)=>'    result = '+call+'\n    assert close(result, '+JSON.stringify(expected)+'), "Case '+(i+1)+': " + repr(result)').join('\n')+'\n    print("3/3 cases passed. Explain why the changed condition alters the result.")\n';
  }
  window.ReasoningLab={render,exportState,importState,parseNumber,grade,completion,starterFor,cases,storageKey};
})();
