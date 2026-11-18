(() => {
  'use strict';
  const format=(n,d=4)=>Number(n).toLocaleString('zh-TW',{maximumFractionDigits:d});
  function diffusion(root,id){
    const original=[0,0,1,1,1,1,0,0],noise=[.7,-1.1,.3,1.2,-.8,.4,-.5,.9];
    root.innerHTML=`<h3>噪聲預測差一點，重建會差多少</h3><p>固定原始條紋 x₀ = [0, 0, 1, 1, 1, 1, 0, 0] 與同一組噪聲 ε。預測噪聲的每個分量都加上誤差 δ。</p><div class="lab-grid two"><label for="${id}-alpha">保留訊號比例 ᾱ：<output data-value="alpha"></output><input id="${id}-alpha" data-input="alpha" type="range" min=".05" max=".95" step=".05" value=".5"></label><label for="${id}-delta">噪聲預測誤差 δ：<output data-value="delta"></output><input id="${id}-delta" data-input="delta" type="range" min="-.5" max=".5" step=".05" value=".15"></label></div><div class="table-scroll"><table><thead><tr><th>向量</th>${original.map((_,i)=>`<th>${i+1}</th>`).join('')}</tr></thead><tbody data-output="rows"></tbody></table></div><p class="lab-subresult">色條以 0 為基準：正值為靛藍，負值為棕色；表格保留完整計算範圍。</p><div class="lab-result" aria-live="polite"><span>每一維的重建誤差</span><strong data-output="error"></strong></div><div class="lab-formula" data-output="formula"></div><details><summary>查看固定噪聲與預測值</summary><p>ε = [0.7, −1.1, 0.3, 1.2, −0.8, 0.4, −0.5, 0.9]</p><p data-output="predicted"></p></details><div class="lab-controls"><button data-perfect>把預測誤差設為 0</button><button data-reset>還原</button></div>`;
    function update(){
      const alpha=Number(root.querySelector('[data-input="alpha"]').value),delta=Number(root.querySelector('[data-input="delta"]').value);
      const signalScale=Math.sqrt(alpha),noiseScale=Math.sqrt(1-alpha),noisy=original.map((x,i)=>signalScale*x+noiseScale*noise[i]),predicted=noise.map(x=>x+delta),reconstructed=noisy.map((x,i)=>(x-noiseScale*predicted[i])/signalScale),error=-Math.sqrt((1-alpha)/alpha)*delta;
      for(const [name,value] of Object.entries({alpha,delta}))root.querySelector(`[data-value="${name}"]`).textContent=format(value,2);
      const rows=[['原始 x₀',original],['加噪 xₜ',noisy],['重建 x̂₀',reconstructed]];
      root.querySelector('[data-output="rows"]').innerHTML=rows.map(([name,values],row)=>`<tr data-vector="${row}"><th>${name}</th>${values.map(value=>`<td data-value="${value}" style="border-top:12px solid ${value<0?`rgba(162,116,63,${Math.min(1,Math.abs(value)/4)})`:`rgba(71,84,170,${Math.min(1,value/4)})`}">${format(Math.abs(value)<1e-12?0:value)}</td>`).join('')}</tr>`).join('');
      root.querySelector('[data-output="error"]').textContent=format(Math.abs(error)<1e-12?0:error,6);
      root.querySelector('[data-output="formula"]').innerHTML=`xₜ = √${format(alpha,2)} × x₀ + √${format(1-alpha,2)} × ε<br>ε̂ = ε + ${format(delta,2)}<br>x̂₀ = (xₜ − √${format(1-alpha,2)} × ε̂) / √${format(alpha,2)}<br>x̂₀ − x₀ = −√(${format(1-alpha,2)} / ${format(alpha,2)}) × ${format(delta,2)} = ${format(error,6)}`;
      root.querySelector('[data-output="predicted"]').textContent=`ε̂ = [${predicted.map(x=>format(x,2)).join(', ')}]`;
    }
    root.addEventListener('input',update);
    root.querySelector('[data-perfect]').addEventListener('click',()=>{root.querySelector('[data-input="delta"]').value=0;update();});
    root.querySelector('[data-reset]').addEventListener('click',()=>{root.querySelector('[data-input="alpha"]').value=.5;root.querySelector('[data-input="delta"]').value=.15;update();});
    update();
  }
  function flow(root,id){
    root.innerHTML=`<h3>沿同一個向量場，改變步長</h3><p>已知向量場 v(x, y, t) = (π/2)(−y, x)。從 (1, 0) 出發走到 t = 1，精確路徑是四分之一圓，終點為 (0, 1)。</p><label for="${id}-steps">Euler 步數<select id="${id}-steps" data-input="steps">${[2,4,8,16,32,64].map(n=>`<option value="${n}" ${n===8?'selected':''}>${n} 步</option>`).join('')}</select></label><div data-output="plot"></div><div class="flow-results"><div class="flow-row"><span>Euler 最後位置</span><strong data-output="endpoint"></strong></div><div class="flow-row"><span>精確終點</span><strong>(0, 1)</strong></div><div class="flow-row"><span>距離誤差</span><strong data-output="error"></strong></div></div><div class="lab-formula" data-output="formula"></div><details><summary>逐步座標</summary><div class="table-scroll"><table><thead><tr><th>步</th><th>t</th><th>x</th><th>y</th></tr></thead><tbody data-output="rows"></tbody></table></div></details>`;
    function update(){
      const steps=Number(root.querySelector('[data-input="steps"]').value),dt=1/steps,points=[[1,0]],a=Math.PI/2;
      for(let i=0;i<steps;i++){const [x,y]=points[i];points.push([x-dt*a*y,y+dt*a*x]);}
      const final=points.at(-1),error=Math.hypot(final[0],final[1]-1),px=x=>60+170*x,py=y=>310-170*y;
      const exact=Array.from({length:65},(_,i)=>[Math.cos(a*i/64),Math.sin(a*i/64)]);
      const path=values=>values.map(([x,y])=>`${px(x)},${py(y)}`).join(' ');
      const stride=Math.max(1,Math.floor(steps/8));
      const arrows=points.slice(0,-1).filter((_,i)=>i%stride===0).map(([x,y])=>{const vx=-a*y,vy=a*x,len=Math.hypot(vx,vy),scale=.12/len;return `<line x1="${px(x)}" y1="${py(y)}" x2="${px(x+vx*scale)}" y2="${py(y+vy*scale)}" stroke="#a2743f" stroke-width="1.4" marker-end="url(#${id}-arrow)"/>`;}).join('');
      root.querySelector('[data-output="plot"]').innerHTML=`<svg class="plot" viewBox="0 0 360 360" role="img" aria-label="精確四分之一圓與Euler步進路徑"><defs><marker id="${id}-arrow" markerWidth="5" markerHeight="5" refX="4" refY="2.5" orient="auto"><path d="M0,0 L5,2.5 L0,5" fill="#a2743f"/></marker></defs><line class="axis" x1="40" y1="310" x2="280" y2="310"/><line class="axis" x1="60" y1="330" x2="60" y2="25"/><text x="287" y="314">x</text><text x="64" y="18">y</text><text x="45" y="326">0</text><text x="226" y="330">1</text><text x="40" y="145">1</text><polyline points="${path(exact)}" fill="none" stroke="#939aa7" stroke-width="2.5" stroke-dasharray="6 4"/><polyline points="${path(points)}" fill="none" stroke="#4754aa" stroke-width="2.5"/>${arrows}${points.map(([x,y])=>`<circle cx="${px(x)}" cy="${py(y)}" r="2.5" fill="#4754aa"/>`).join('')}<circle cx="${px(0)}" cy="${py(1)}" r="4" fill="#232833"/><text x="160" y="24" style="fill:#4754aa">實線：Euler 路徑</text><text x="160" y="45">虛線：精確路徑</text></svg>`;
      root.querySelector('[data-output="endpoint"]').textContent=`(${format(final[0],6)}, ${format(final[1],6)})`;
      root.querySelector('[data-output="error"]').textContent=format(error,6);
      root.querySelector('[data-output="formula"]').innerHTML=`Δt = 1 / ${steps} = ${format(dt,6)}<br>x_next = x − Δt × (π/2) × y<br>y_next = y + Δt × (π/2) × x<br>兩個新座標都使用同一步的舊 x、y。`;
      root.querySelector('[data-output="rows"]').innerHTML=points.map(([x,y],i)=>`<tr><td>${i}</td><td>${format(i*dt,4)}</td><td>${format(x,6)}</td><td>${format(y,6)}</td></tr>`).join('');
    }
    root.addEventListener('change',update);update();
  }
  function speech(root,id){
    root.innerHTML=`<h3>一段聲音會變成多少個索引</h3><p>教學設定：每個碼本固定有 1,024 個候選，每個索引理想上使用 log₂(1,024) = 10 bits。每個時間幀依序記錄各量化層的索引。</p><div class="lab-grid"><label for="${id}-duration">音訊長度<select id="${id}-duration" data-input="duration">${Array.from({length:10},(_,i)=>`<option value="${i+1}" ${i===1?'selected':''}>${i+1} 秒</option>`).join('')}</select></label><label for="${id}-rate">每秒幀數<select id="${id}-rate" data-input="rate">${[25,50,100].map(n=>`<option value="${n}" ${n===50?'selected':''}>${n} 幀／秒</option>`).join('')}</select></label><label for="${id}-books">RVQ 碼本數：<output data-value="books">8</output><input id="${id}-books" data-input="books" type="range" min="1" max="8" step="1" value="8"></label></div><div data-output="plot"></div><div class="flow-results"><div class="flow-row"><span>總時間幀數</span><strong data-output="frames"></strong></div><div class="flow-row"><span>攤平後索引數</span><strong data-output="tokens"></strong></div><div class="flow-row"><span>理想索引位元率</span><strong data-output="bitrate"></strong></div></div><div class="lab-formula" data-output="formula"></div><p class="lab-subresult">位元率以 kbps = 1,000 bits/s 計算；每格表示一個索引。</p>`;
    function update(){
      const duration=Number(root.querySelector('[data-input="duration"]').value),rate=Number(root.querySelector('[data-input="rate"]').value),books=Number(root.querySelector('[data-input="books"]').value),frames=duration*rate,tokens=frames*books,bitrate=rate*books*10,shown=Math.min(frames,12);
      root.querySelector('[data-value="books"]').textContent=books;
      root.querySelector('[data-output="frames"]').textContent=`${format(frames,0)} 幀`;
      root.querySelector('[data-output="tokens"]').textContent=`${format(tokens,0)} 個`;
      root.querySelector('[data-output="bitrate"]').textContent=`${format(bitrate/1000,2)} kbps`;
      const cells=Array.from({length:books},(_,b)=>`<text x="20" y="${61+b*24}">第 ${b+1} 層</text>`+Array.from({length:shown},(_,f)=>`<rect x="${96+f*34}" y="${45+b*24}" width="29" height="20" rx="2" fill="${b%2===0?'#c8cee9':'#e2e5f3'}" stroke="#a9b1d1"/>`).join('')).join('');
      root.querySelector('[data-output="plot"]').innerHTML=`<svg class="plot" viewBox="0 0 535 ${80+books*24}" role="img" aria-label="時間幀與量化層的索引矩陣"><text x="20" y="24">前 ${shown} 幀／共 ${frames} 幀</text><text x="388" y="24">時間 →</text>${cells}</svg>`;
      root.querySelector('[data-output="formula"]').innerHTML=`每秒索引 = ${rate} × ${books} = ${format(rate*books,0)}<br>總索引 = ${duration} × ${rate} × ${books} = ${format(tokens,0)}<br>位元率 = ${rate} × ${books} × 10 = ${format(bitrate,0)} bits/s`;
    }
    root.addEventListener('input',update);root.addEventListener('change',update);update();
  }
  function conditionalFid(root,id){
    const z=Array.from({length:65},(_,i)=>-.5+i/64);
    const real=[...z.map(v=>-2+v),...z.map(v=>2+v)];
    const sampleStd=values=>{
      const mean=values.reduce((s,v)=>s+v,0)/values.length;
      return Math.sqrt(values.reduce((s,v)=>s+(v-mean)**2,0)/(values.length-1));
    };
    const realStd=sampleStd(real);
    root.innerHTML='<h3>把兩類移回正確位置</h3><label for="'+id+'-a">生成器係數 a：<output data-value="a"></output><input id="'+id+'-a" data-input="a" type="range" min="-3" max="3" step=".05" value="-2"></label><div class="lab-controls"><button type="button" data-preset="-2">對調</button><button type="button" data-preset="0">重疊</button><button type="button" data-preset="2">對齊</button></div><div data-output="plot"></div><div class="flow-results" aria-live="polite"><div class="flow-row"><span>整體一維 FID</span><strong data-output="global"></strong></div><div class="flow-row"><span>兩類 FID 的平均</span><strong data-output="conditional"></strong></div></div><p data-output="meaning"></p>';
    function update(){
      const a=Number(root.querySelector('[data-input="a"]').value);
      const fake=[...z.map(v=>-a+v),...z.map(v=>a+v)];
      const global=(realStd-sampleStd(fake))**2,conditional=(2-a)**2;
      root.querySelector('[data-value="a"]').textContent=format(a,2);
      root.querySelector('[data-output="global"]').textContent=format(global,6);
      root.querySelector('[data-output="conditional"]').textContent=format(conditional,6);
      const x=v=>70+(v+4)*45;
      const band=(center,y,color,dashed=false)=>'<line x1="'+x(center-.5)+'" x2="'+x(center+.5)+'" y1="'+y+'" y2="'+y+'" stroke="'+color+'" stroke-width="9" stroke-linecap="round"'+(dashed?' stroke-dasharray="4 8"':'')+'/>';
      const ticks=[-4,-2,0,2,4].map(v=>'<line x1="'+x(v)+'" x2="'+x(v)+'" y1="238" y2="244" stroke="#939aa7"/><text x="'+x(v)+'" y="266" text-anchor="middle">'+v+'</text>').join('');
      const svg='<svg class="plot" viewBox="0 0 460 292" role="img" aria-label="生成器係數'+format(a,2)+'：條件負1的生成中心為'+format(-a,2)+'，條件正1的生成中心為'+format(a,2)+'"><g style="font-size:17px"><line x1="72" x2="111" y1="24" y2="24" stroke="#939aa7" stroke-width="6" stroke-dasharray="4 7"/><text x="122" y="30">目標</text><line x1="243" x2="282" y1="24" y2="24" stroke="#4754aa" stroke-width="6"/><text x="293" y="30">生成</text><text x="4" y="104">c = −1</text><text x="4" y="190">c = +1</text><line x1="'+x(0)+'" x2="'+x(0)+'" y1="56" y2="238" stroke="#e0e4eb"/>'+band(-2,86,'#939aa7',true)+band(-a,110,'#4754aa')+band(2,172,'#939aa7',true)+band(a,196,'#a2743f')+'<line x1="70" x2="430" y1="240" y2="240" stroke="#939aa7"/>'+ticks+'<text x="430" y="289" text-anchor="end">數值 y</text></g></svg>';
      root.querySelector('[data-output="plot"]').innerHTML=svg;
      root.querySelector('[data-output="meaning"]').textContent=a===-2?'兩類完全交換；混在一起後，130個數值與目標相同。':a===0?'兩個條件都產生中央的同一群數值。':a===2?'兩類都與各自的目標區間重合。':'c = −1 的生成中心是 '+format(-a,2)+'；c = +1 的生成中心是 '+format(a,2)+'。';
    }
    root.querySelector('[data-input="a"]').addEventListener('input',update);
    for(const button of root.querySelectorAll('[data-preset]'))button.addEventListener('click',()=>{root.querySelector('[data-input="a"]').value=button.dataset.preset;update();});
    update();
  }
  window.LectureLabs.register('conditional-fid',conditionalFid);
  window.LectureLabs.register('diffusion-steps',diffusion);
  window.LectureLabs.register('flow-matching',flow);
  window.LectureLabs.register('speech-token',speech);
})();
