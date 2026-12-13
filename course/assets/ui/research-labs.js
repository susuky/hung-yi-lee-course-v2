
(() => {
  const labs = window.LectureLabs;
  const fmt = (x, digits = 2) => Number.isFinite(x) ? x.toFixed(digits) : '—';
  const pct = x => fmt(100*x, 1) + '%';
  const controls = (root, id, fields, calculate) => {
    root.innerHTML = '<div class="lab-grid">' + fields.map(([name,label,min,max,step,value]) =>
      '<label for="'+id+'-'+name+'">'+label+' <output data-value="'+name+'">'+value+'</output><input id="'+id+'-'+name+'" data-field="'+name+'" type="range" min="'+min+'" max="'+max+'" step="'+step+'" value="'+value+'"></label>').join('') + '</div><div class="lab-result" aria-live="polite"></div>';
    const inputs = Array.from(root.querySelectorAll('input[data-field]'));
    const update = () => {
      const values = Object.fromEntries(inputs.map(el=>[el.dataset.field, Number(el.value)]));
      inputs.forEach(el=>{ root.querySelector('[data-value="'+el.dataset.field+'"]').textContent=el.value; });
      root.querySelector('.lab-result').innerHTML=calculate(values);
    };
    inputs.forEach(el=>el.addEventListener('input', update)); update();
  };
  labs.register('research-decision',(root,id)=>controls(root,id,[
    ['fn','漏報成本',1,100,1,20],['fp','誤報成本',0,100,1,5],['c','處置固定成本',0,50,1,2],['p','事件機率',0,1,.01,.4]
  ],({fn,fp,c,p})=>{
    const threshold=(c+fp)/(fn+fp), action=c+fp*(1-p), no=fn*p;
    return '<p>處置門檻 <strong>'+pct(threshold)+'</strong>　處置損失 '+fmt(action)+'　不處置損失 '+fmt(no)+'</p><p><strong>'+(action<no?'處置':action>no?'不處置':'兩者成本相同')+'</strong>'+(threshold>1?' · 無可達門檻':'')+'</p>';
  }));
  labs.register('research-split',(root,id)=>controls(root,id,[
    ['v','驗證開始日',10,60,1,30],['h','預測 horizon（日）',1,10,1,4]
  ],({v,h})=>{
    const last=v-h-1, first=Math.max(0,last-1);
    const training=last<0?'無可用訓練日':'最後合法訓練日 <strong>'+last+'</strong>';
    return '<p>'+training+' · 第 0 日起算 · 排除 '+Math.min(h,v)+' 筆重疊列</p><div class="table-scroll"><table><thead><tr><th>預測日 t</th><th>標籤最後一日 t+h</th><th>用途</th></tr></thead><tbody>'+Array.from({length:v+2-first},(_,i)=>first+i).map(t=>'<tr><td>'+t+'</td><td>'+(t+h)+'</td><td>'+(t>=v?'驗證':t<=last?'訓練':'排除')+'</td></tr>').join('')+'</tbody></table></div>';
  }));
  labs.register('research-paired',(root,id)=>controls(root,id,[
    ['wins','B 救回的題數',0,50,1,12],['losses','B 新增錯誤題數',0,50,1,7]
  ],({wins,losses})=>{
    if(wins+losses===0) return '<p>100 筆配對樣本 · 共同結果 100 筆</p><p>正確率差 <strong>0.0%</strong></p><p>沒有不一致配對；增加測試樣本後再估計差異區間。</p>';
    const n=100,d=(wins-losses)/n, variance=(wins+losses-n*d*d)/(n-1),se=Math.sqrt(variance/n),lo=d-1.96*se,hi=d+1.96*se;
    return '<p>100 筆配對樣本 · 共同結果 '+(n-wins-losses)+' 筆</p><p>正確率差 <strong>'+pct(d)+'</strong> · 標準誤 '+pct(se)+'</p><p>95% 常態近似區間：['+pct(lo)+', '+pct(hi)+']</p>';
  }));
  labs.register('research-calibration',(root,id)=>controls(root,id,[['T','溫度 T',.1,5,.1,1]],({T})=>{
    const zs=[2,1,0,-1],ys=[1,0,1,0],ps=zs.map(z=>1/(1+Math.exp(-z/T)));
    const b=ps.reduce((s,p,i)=>s+(p-ys[i])**2,0)/ys.length;
    const nll=zs.reduce((s,z,i)=>{const a=z/T;return s+Math.max(a,0)-a*ys[i]+Math.log1p(Math.exp(-Math.abs(a)));},0)/ys.length;
    return '<div class="table-scroll"><table><thead><tr><th>Logit</th><th>真實標籤</th><th>P(y=1)</th></tr></thead><tbody>'+ps.map((p,i)=>'<tr><td>'+zs[i]+'</td><td>'+ys[i]+'</td><td>'+fmt(p,4)+'</td></tr>').join('')+'</tbody></table></div><p>Accuracy 75%（p≥0.5） · NLL <strong>'+fmt(nll,4)+'</strong> · Brier '+fmt(b,4)+'</p>';
  }));
  labs.register('research-roofline',(root,id)=>controls(root,id,[
    ['f','計算量（GFLOPs）',1,1000,1,100],['b','搬運量（GB）',.1,10,.1,2],['p','峰值算力（TFLOP/s）',1,200,1,100],['w','頻寬（GB/s）',100,2000,100,1000]
  ],({f,b,p,w})=>{
    const intensity=f/b,ridge=1000*p/w,compute=f/p,memory=1000*b/w,ms=Math.max(compute,memory);
    return '<p>算術強度 '+fmt(intensity)+' FLOP/byte · ridge point '+fmt(ridge)+' FLOP/byte</p><p>計算 '+fmt(compute)+' ms · 搬運 '+fmt(memory)+' ms</p><p>時間下界 <strong>'+fmt(ms)+' ms</strong> · '+(compute>memory?'Compute-bound':compute<memory?'Memory-bound':'交會點')+'</p>';
  }));
})();
