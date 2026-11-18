(() => {
  'use strict';
  const format = (value, digits = 2) => Number(value).toLocaleString('zh-TW', {maximumFractionDigits: digits});
  const precise = value => Number.isFinite(value) ? (Math.abs(value) >= 1000000 || (Math.abs(value) > 0 && Math.abs(value) < .0001) ? value.toExponential(3) : format(value, 4)) : '超出範圍';
  const escape = value => String(value).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  let serial = 0;
  function field(id, name, label, value, min, max, step = 1, type = 'number') {
    return `<label for="${id}-${name}">${label}<input id="${id}-${name}" data-input="${name}" type="${type}" min="${min}" max="${max}" step="${step}" value="${value}"></label>`;
  }
  const number = (root, name, fallback) => {
    const input = root.querySelector(`[data-input="${name}"]`);
    const value = input?.value === '' ? fallback : Number(input?.value);
    return Number.isFinite(value) ? Math.max(Number(input.min), Math.min(Number(input.max), value)) : fallback;
  };
  function linePlot(values, label = '損失', second = null) {
    const width = 590, height = 240, left = 54, right = 20, top = 18, bottom = 39;
    const all = second ? values.concat(second) : values;
    const max = Math.max(...all, .00001) * 1.1;
    const x = index => left + index / Math.max(1, values.length - 1) * (width - left - right);
    const y = value => top + (1 - value / max) * (height - top - bottom);
    const polyline = (series, color) => `<polyline class="curve" style="${color ? `stroke:${color}` : ''}" points="${series.map((value, i) => `${x(i)},${y(value)}`).join(' ')}"/>`;
    return `<svg class="plot" viewBox="0 0 ${width} ${height}" role="img" aria-label="${label}隨步數變化的計算結果">${[0,.25,.5,.75,1].map(fraction => `<line class="grid" x1="${left}" y1="${y(max * fraction)}" x2="${width-right}" y2="${y(max * fraction)}"/><text x="${left-8}" y="${y(max * fraction)+4}" text-anchor="end">${precise(max*fraction)}</text>`).join('')}<line class="axis" x1="${left}" y1="${top}" x2="${left}" y2="${height-bottom}"/><line class="axis" x1="${left}" y1="${height-bottom}" x2="${width-right}" y2="${height-bottom}"/>${polyline(values)}${second ? polyline(second, '#7b9d89') : ''}${values.map((value,i) => `<circle class="point" cx="${x(i)}" cy="${y(value)}" r="2.4"/>`).join('')}<text x="${left}" y="${height-15}">0</text><text x="${width-right}" y="${height-15}" text-anchor="end">${values.length-1} 步</text><text x="${left+8}" y="${top+5}">${label}</text></svg>`;
  }
  function kvCache(root, id) {
    root.innerHTML = `<h3>試算 KV Cache</h3><div class="lab-grid">${field(id,'layers','層數 L',32,1,256)}${field(id,'heads','KV head 數',8,1,128)}${field(id,'dimension','每個 head 的維度',128,1,512)}${field(id,'tokens','序列長度（token）',8192,1,262144)}${field(id,'batch','同時處理的序列數 B',1,1,64)}<label for="${id}-precision">每個數值的儲存格式<select id="${id}-precision" data-input="bytes"><option value="2">FP16／BF16（2 bytes）</option><option value="1">8-bit（1 byte）</option><option value="4">FP32（4 bytes）</option></select></label></div><div class="lab-controls"><button data-preset="8">8 個 KV heads</button><button data-preset="32">32 個 KV heads</button><button data-double>序列長度 × 2</button></div><div class="lab-result" aria-live="polite"><strong data-output="gib"></strong><span data-output="mib"></span></div><div class="lab-formula" data-output="formula"></div><p class="lab-subresult" data-output="token-cost"></p><div class="lab-grid two">${field(id,'budget','可分配給 KV 的記憶體（GiB）',8,.25,1024,.25)}<label>可容納的總序列長度<output data-output="capacity"></output></label></div><p class="lab-subresult">這裡計算 K、V 張量本身的儲存量。量化格式另有縮放參數時，實際配置會再加上該部分。</p><h3>生成下一個 token</h3><label for="${id}-step">目前生成到第 <output data-output="step-label">4</output> 個 token<input id="${id}-step" data-input="step" type="range" min="1" max="6" value="4"></label><div class="kv-tokens" data-output="tokens"></div><p class="lab-subresult" data-output="reuse"></p>`;
    function update() {
      const layers=number(root,'layers',32), heads=number(root,'heads',8), dimension=number(root,'dimension',128), tokens=number(root,'tokens',8192), batch=number(root,'batch',1);
      const bytes=Number(root.querySelector('[data-input="bytes"]').value);
      const perToken=2*layers*heads*dimension*batch*bytes, total=perToken*tokens;
      root.querySelector('[data-output="gib"]').textContent=`${format(total/2**30,4)} GiB`;
      root.querySelector('[data-output="mib"]').textContent=`${format(total/2**20,2)} MiB`;
      root.querySelector('[data-output="formula"]').textContent=`2（K 與 V）× ${layers} 層 × ${heads} KV heads × ${dimension} 維 × ${tokens} tokens × ${batch} 序列 × ${bytes} bytes = ${format(total,0)} bytes`;
      root.querySelector('[data-output="token-cost"]').textContent=`每條序列再增加 1 個 token，這 ${batch} 條序列合計增加 ${format(perToken/1024,2)} KiB。`;
      const capacity=Math.floor(number(root,'budget',8)*2**30/perToken);
      root.querySelector('[data-output="capacity"]').textContent=`${format(capacity,0)} tokens／序列`;
      const step=number(root,'step',4);
      root.querySelector('[data-output="step-label"]').textContent=step;
      root.querySelector('[data-output="tokens"]').innerHTML=['K','V'].map(kind=>`<span>${kind}</span>${Array.from({length:6},(_,i)=>`<span class="token ${i===step-1?'new':i>=step?'future':''}">${kind}${i+1}</span>`).join('')}`).join('');
      root.querySelector('[data-output="reuse"]').textContent=step===1?'第一個 token 產生 K₁、V₁，存入快取。':`沿用前 ${step-1} 個 token 的 K、V；新增第 ${step} 個 token 的 K、V。新 query 會對目前可見的全部 key 計算注意力。`;
    }
    root.addEventListener('input',update); root.addEventListener('change',update);
    root.querySelectorAll('[data-preset]').forEach(button=>button.addEventListener('click',()=>{root.querySelector('[data-input="heads"]').value=button.dataset.preset;update();}));
    root.querySelector('[data-double]').addEventListener('click',()=>{root.querySelector('[data-input="tokens"]').value=Math.min(262144,number(root,'tokens',8192)*2);update();});
    update();
  }
  function attention(root,id) {
    const keys=[[1,0],[0,1],[1,1]], defaultValues=[[2,0],[0,2],[1,1]];
    let values=defaultValues.map(value=>[...value]);
    root.innerHTML=`<h3>自己算一次注意力</h3><p>先用表中的三組 key 和 value。調整 query 或 value，觀察分數、權重與輸出如何改變。</p><div class="lab-grid">${field(id,'qx','query 第一維',1,-4,4,.25)}${field(id,'qy','query 第二維',0,-4,4,.25)}<label for="${id}-visible">可讀取的 token<select id="${id}-visible" data-input="visible"><option value="3">全部三個</option><option value="2">前兩個（因果遮罩）</option><option value="1">第一個（因果遮罩）</option></select></label></div><div class="table-scroll"><table><thead><tr><th>位置</th><th>key</th><th>value</th><th>q · k / √2</th><th>權重</th></tr></thead><tbody data-output="rows"></tbody></table></div><div class="lab-result" aria-live="polite"><span>輸出向量</span><strong data-output="vector"></strong></div><div class="lab-formula" data-output="formula"></div><p class="lab-subresult" data-output="message"></p><div class="lab-controls"><button data-reset-query>還原 q = [1, 0]</button><button data-uniform>設成 q = [0, 0]</button></div><details><summary>修改 Value</summary><div class="lab-grid">${defaultValues.map((value,index)=>value.map((number,d)=>field(id,`v${index}-${d}`,`Value ${index+1} 的第 ${d+1} 維`,number,-8,8,.25)).join('')).join('')}</div></details>`;
    function update() {
      values=defaultValues.map((value,index)=>value.map((fallback,d)=>number(root,`v${index}-${d}`,fallback)));
      const q=[number(root,'qx',1),number(root,'qy',0)], visible=Number(root.querySelector('[data-input="visible"]').value);
      const scores=keys.map((key,index)=>index<visible?(q[0]*key[0]+q[1]*key[1])/Math.sqrt(2):-Infinity);
      const max=Math.max(...scores), exp=scores.map(score=>Number.isFinite(score)?Math.exp(score-max):0), sum=exp.reduce((a,b)=>a+b,0), weights=exp.map(value=>value/sum);
      const output=[0,1].map(d=>weights.reduce((total,weight,index)=>total+weight*values[index][d],0));
      root.querySelector('[data-output="rows"]').innerHTML=keys.map((key,index)=>`<tr class="${index>=visible?'mask-row':''}"><td>${index+1}</td><td>[${key.join(', ')}]</td><td>[${values[index].join(', ')}]</td><td>${Number.isFinite(scores[index])?format(scores[index],4):'已遮罩'}</td><td>${format(weights[index]*100,2)}%<div class="bar-track"><span style="width:${weights[index]*100}%"></span></div></td></tr>`).join('');
      root.querySelector('[data-output="vector"]').textContent=`[${format(output[0],4)}, ${format(output[1],4)}]`;
      root.querySelector('[data-output="formula"]').textContent=weights.map((weight,index)=>`${format(weight,4)} × [${values[index].join(', ')}]`).join(' + ');
      const top=Math.max(...weights), winners=weights.flatMap((weight,index)=>weight===top?[index+1]:[]);
      root.querySelector('[data-output="message"]').textContent=q.every(value=>value===0)?`可見的 ${visible} 個位置分到相同權重，輸出是這些 value 的平均。`:`位置 ${winners.join('、')} 的權重${winners.length>1?'並列':''}最高（${format(top*100,2)}%）；輸出由所有可見 value 按權重相加。`;
    }
    root.addEventListener('input',update);root.addEventListener('change',update);
    root.querySelector('[data-reset-query]').addEventListener('click',()=>{root.querySelector('[data-input="qx"]').value=1;root.querySelector('[data-input="qy"]').value=0;root.querySelector('[data-input="visible"]').value=3;update();});
    root.querySelector('[data-uniform]').addEventListener('click',()=>{root.querySelector('[data-input="qx"]').value=0;root.querySelector('[data-input="qy"]').value=0;update();});
    update();
  }
  function gradient(root,id) {
    root.innerHTML=`<h3>學習率會怎麼改變更新軌跡</h3><p>損失函數固定為 L(w) = ½(w − 3)²，每一步使用 w ← w − η(w − 3)。最小值在 w = 3。</p><div class="lab-grid">${field(id,'start','起始參數 w₀',-4,-8,10,.5)}${field(id,'rate','學習率 η',.2,0,2.5,.05)}${field(id,'steps','更新步數',12,1,30,1)}</div><div class="lab-controls"><button data-rate=".2">η = 0.2</button><button data-rate="1">η = 1</button><button data-rate="1.5">η = 1.5</button><button data-rate="2.1">η = 2.1</button></div><div data-output="plot"></div><div class="lab-result" aria-live="polite"><span data-output="step"></span><strong data-output="weight"></strong><span data-output="loss"></span></div><p class="lab-message" data-output="message"></p><details><summary>逐步數值</summary><div class="table-scroll"><table><thead><tr><th>步數</th><th>w</th><th>L(w)</th><th>梯度</th></tr></thead><tbody data-output="rows"></tbody></table></div></details>`;
    function update() {
      const start=number(root,'start',-4), rate=number(root,'rate',.2), steps=Math.round(number(root,'steps',12)), weights=[start];
      for(let index=0;index<steps;index++)weights.push(weights[index]-rate*(weights[index]-3));
      const losses=weights.map(weight=>.5*(weight-3)**2), last=weights.at(-1);
      root.querySelector('[data-output="plot"]').innerHTML=linePlot(losses,'L(w)');
      root.querySelector('[data-output="step"]').textContent=`第 ${steps} 步`;
      root.querySelector('[data-output="weight"]').textContent=`w = ${precise(last)}`;
      root.querySelector('[data-output="loss"]').textContent=`L(w) = ${precise(losses.at(-1))}`;
      let message;
      if(start===3)message='起點就在最小值，梯度為 0，參數保持在 3。';
      else if(rate===0)message='學習率為 0，參數沒有移動。';
      else if(rate<1)message='每一步縮短與 3 的距離；學習率越小，接近最小值的速度越慢。';
      else if(rate===1)message='在這個二次函數中，η = 1 一步就走到 w = 3。';
      else if(rate<2)message='參數交替越過 3，但偏離幅度逐步縮小，損失持續下降。';
      else if(rate===2)message='參數在 3 的兩側等距來回移動，損失保持不變。';
      else message='每次越過 3 的距離越來越大，這條更新軌跡正在發散。';
      root.querySelector('[data-output="message"]').textContent=message;
      root.querySelector('[data-output="rows"]').innerHTML=weights.map((weight,index)=>`<tr><td>${index}</td><td>${precise(weight)}</td><td>${precise(losses[index])}</td><td>${precise(weight-3)}</td></tr>`).join('');
    }
    root.addEventListener('input',update);
    root.querySelectorAll('[data-rate]').forEach(button=>button.addEventListener('click',()=>{root.querySelector('[data-input="rate"]').value=button.dataset.rate;update();}));
    update();
  }
  function forgetting(root,id) {
    root.innerHTML=`<h3>新舊任務拉向不同的位置</h3><p>用一個參數 w 表示模型：舊任務 A 希望 w = 0，新任務 B 希望 w = 4。A 的損失是 ½w²，B 的損失是 ½(w − 4)²。</p><label for="${id}-lambda">保留舊參數的強度 λ：<output data-output="lambda"></output><input id="${id}-lambda" data-input="lambda" type="range" min="0" max="20" step=".2" value="1"></label><div class="lab-formula">新的目標：½(w − 4)² + λ × ½(w − 0)²<br>直接解得最佳參數 w* = 4 / (1 + λ)</div><div class="lab-result" aria-live="polite"><span>更新後參數</span><strong data-output="weight"></strong></div><div class="flow-results"><div class="flow-row"><span>舊任務 A 的損失</span><strong data-output="old"></strong></div><div class="flow-row"><span>新任務 B 的損失</span><strong data-output="new"></strong></div></div><p class="lab-message" data-output="message"></p><div class="lab-controls"><button data-lambda="0">完全追新任務</button><button data-lambda="1">λ = 1</button><button data-lambda="10">λ = 10</button></div>`;
    function update() {
      const lambda=number(root,'lambda',1), weight=4/(1+lambda), oldLoss=.5*weight**2,newLoss=.5*(weight-4)**2;
      root.querySelector('[data-output="lambda"]').textContent=format(lambda,1);
      root.querySelector('[data-output="weight"]').textContent=`${format(weight,4)}`;
      root.querySelector('[data-output="old"]').textContent=format(oldLoss,4);
      root.querySelector('[data-output="new"]').textContent=format(newLoss,4);
      root.querySelector('[data-output="message"]').textContent=lambda===0?'參數完全移到新任務的最佳位置 4；舊任務損失從 0 升到 8。':`λ 越大，最佳位置越靠近原來的 0。此時舊任務損失為 ${format(oldLoss,4)}，新任務損失為 ${format(newLoss,4)}。`;
    }
    root.addEventListener('input',update);
    root.querySelectorAll('[data-lambda]').forEach(button=>button.addEventListener('click',()=>{root.querySelector('[data-input="lambda"]').value=button.dataset.lambda;update();}));
    update();
  }
  function selfCorrection(root,id) {
    root.innerHTML=`<h3>多修正一次，總共會答對幾題</h3><div class="lab-grid">${field(id,'a','第一次正確率 a（%）',70,0,100,1)}${field(id,'c','答對後維持正確 c（%）',95,0,100,1)}${field(id,'r','答錯後成功修復 r（%）',40,0,100,1)}</div><div class="lab-result" aria-live="polite"><span>修正後正確率</span><strong data-output="accuracy"></strong><span data-output="difference"></span></div><div class="lab-formula" data-output="formula"></div><p class="lab-subresult">以 100 題計算的期望題數：</p><div class="flow-results"><div class="flow-row good"><span>原本答對 → 保持答對</span><strong data-output="cc"></strong></div><div class="flow-row bad"><span>原本答對 → 改成答錯</span><strong data-output="cw"></strong></div><div class="flow-row good"><span>原本答錯 → 成功修復</span><strong data-output="wc"></strong></div><div class="flow-row"><span>原本答錯 → 仍然答錯</span><strong data-output="ww"></strong></div></div><p class="lab-message" data-output="message"></p><div class="lab-controls"><button data-scenario="help">修正有幫助</button><button data-scenario="harm">改錯比修對多</button><button data-scenario="perfect">初次全對</button></div>`;
    function update() {
      const a=number(root,'a',70)/100,c=number(root,'c',95)/100,r=number(root,'r',40)/100;
      const cc=a*c*100,cw=a*(1-c)*100,wc=(1-a)*r*100,ww=(1-a)*(1-r)*100,after=cc+wc,difference=after-a*100;
      root.querySelector('[data-output="accuracy"]').textContent=`${format(after,2)}%`;
      const diff=root.querySelector('[data-output="difference"]'); diff.textContent=`${difference>=0?'+':''}${format(difference,2)} 個百分點`;diff.className=difference>=0?'positive':'negative';
      root.querySelector('[data-output="formula"]').textContent=`a × c + (1 − a) × r = ${format(a,2)} × ${format(c,2)} + ${format(1-a,2)} × ${format(r,2)} = ${format(after/100,4)}`;
      for(const [name,value] of Object.entries({cc,cw,wc,ww}))root.querySelector(`[data-output="${name}"]`).textContent=`${format(value,2)} 題`;
      root.querySelector('[data-output="message"]').textContent=`修回 ${format(wc,2)} 題、改錯 ${format(cw,2)} 題，淨${difference>=0?'增加':'減少'} ${format(Math.abs(difference),2)} 題。${a===1?'初次已全對，能否保留正確答案決定最後結果。':`改善條件是 (1 − a)r > a(1 − c)。`}`;
    }
    root.addEventListener('input',update);
    root.querySelectorAll('[data-scenario]').forEach(button=>button.addEventListener('click',()=>{
      const settings=button.dataset.scenario==='help'?[70,95,40]:button.dataset.scenario==='harm'?[90,80,30]:[100,95,40];
      ['a','c','r'].forEach((key,index)=>root.querySelector(`[data-input="${key}"]`).value=settings[index]);update();
    }));
    update();
  }
  function agentLoop(root,id) {
    const tests=[{input:[1,2,3],expected:6},{input:[-2,5,1],expected:6},{input:[-3,-1],expected:0},{input:[],expected:0}];
    const patches=[
      {text:'return values.reduce((sum, x) => sum + x, 0);',run:values=>values.reduce((sum,x)=>sum+x,0)},
      {text:'return values.reduce((sum, x) => sum + Math.abs(x), 0);',run:values=>values.reduce((sum,x)=>sum+Math.abs(x),0)},
      {text:'return values.filter(x => x > 0).reduce((sum, x) => sum + x, 0);',run:values=>values.filter(x=>x>0).reduce((sum,x)=>sum+x,0)},
    ];
    let runs=0;
    root.innerHTML=`<h3>把工具回饋接回下一步</h3><p>固定程式案例：<code>sumPositive(values)</code> 應加總所有正數，空陣列回傳 0。選一種實作，再執行測試。</p><div class="patch-options">${patches.map((patch,index)=>`<label><input type="radio" name="${id}-patch" value="${index}" ${index===0?'checked':''}><code>${escape(patch.text)}</code></label>`).join('')}</div><button class="button-primary" data-run>執行測試</button><div data-output="results" aria-live="polite"></div>`;
    root.querySelector('[data-run]').addEventListener('click',()=>{
      const index=Number(root.querySelector('input:checked').value),patch=patches[index];
      const results=tests.map(test=>({...test,actual:patch.run(test.input)})); const passed=results.filter(test=>test.actual===test.expected).length;runs++;
      root.querySelector('[data-output="results"]').innerHTML=`<div class="lab-result"><strong>${passed} / ${tests.length} 通過</strong><span>第 ${runs} 次測試</span></div><div class="table-scroll"><table><thead><tr><th>輸入</th><th>預期</th><th>實際</th><th>結果</th></tr></thead><tbody>${results.map(test=>`<tr><td><code>${JSON.stringify(test.input)}</code></td><td>${test.expected}</td><td>${test.actual}</td><td class="${test.actual===test.expected?'positive':'negative'}">${test.actual===test.expected?'通過':'失敗'}</td></tr>`).join('')}</tbody></table></div><p class="lab-message">${passed===tests.length?'四個測試均通過。這個案例的停止條件已達成。':index===0?'負數也被加進總和。下一步需要把「只加正數」轉成明確的篩選條件。':'負數被轉成正數後加入總和；題目要求略過負數。把失敗案例與預期結果帶回修正步驟。'}</p>`;
    });
  }
  const renderers={'kv-cache':kvCache,attention,gradient,forgetting,'self-correction':selfCorrection,'agent-loop':agentLoop};
  window.LectureLabs={
    register(name,renderer){renderers[name]=renderer;},
    mount(container) {
      container.querySelectorAll('[data-lab]').forEach(root=>{
        if(root.dataset.mounted)return;
        const renderer=renderers[root.dataset.lab];
        if(!renderer){root.innerHTML='<p>這個互動尚在整理。</p>';return;}
        root.classList.add('lab');root.dataset.mounted='true';
        renderer(root,`lab-${++serial}`);
      });
    }
  };
})();
