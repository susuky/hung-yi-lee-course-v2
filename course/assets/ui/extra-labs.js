(() => {
  'use strict';
  const format = (value, digits=6) => Number(value).toLocaleString('zh-TW',{maximumFractionDigits:digits});
  function rope(root,id) {
    root.innerHTML=`<h3>旋轉位置，觀察相對距離</h3><p>固定原始 q = k = [1, 0]。位置 m 與 n 分別旋轉 mθ 和 nθ，圖中兩支向量的內積等於 cos((n − m)θ)。</p><div class="lab-grid"><label for="${id}-m">Query 位置 m：<output data-value="m">2</output><input id="${id}-m" data-input="m" type="range" min="0" max="64" step="1" value="2"></label><label for="${id}-n">Key 位置 n：<output data-value="n">5</output><input id="${id}-n" data-input="n" type="range" min="0" max="64" step="1" value="5"></label><label for="${id}-theta">每個位置的角度 θ：<output data-value="theta">0.5</output><input id="${id}-theta" data-input="theta" type="range" min="0" max="3.14" step=".01" value=".5"></label></div><div data-output="plot"></div><div class="table-scroll"><table><thead><tr><th>向量</th><th>旋轉角度</th><th>旋轉後座標</th></tr></thead><tbody data-output="rows"></tbody></table></div><div class="lab-result" aria-live="polite"><span>兩向量內積</span><strong data-output="dot"></strong><span data-output="distance"></span></div><div class="lab-formula" data-output="formula"></div><div class="lab-controls"><button data-shift="1">兩個位置一起 +1</button><button data-shift="10">兩個位置一起 +10</button><button data-reset>還原</button></div>`;
    function update() {
      const m=Number(root.querySelector('[data-input="m"]').value),n=Number(root.querySelector('[data-input="n"]').value),theta=Number(root.querySelector('[data-input="theta"]').value);
      const q=[Math.cos(m*theta),Math.sin(m*theta)],k=[Math.cos(n*theta),Math.sin(n*theta)],dot=q[0]*k[0]+q[1]*k[1];
      for(const [name,value] of Object.entries({m,n,theta}))root.querySelector(`[data-value="${name}"]`).textContent=format(value,2)+(name==='theta'?' rad':'');
      const cx=260,cy=120,r=88;
      const vector=(value,color,label)=>`<line x1="${cx}" y1="${cy}" x2="${cx+r*value[0]}" y2="${cy-r*value[1]}" stroke="${color}" stroke-width="3" marker-end="url(#${id}-${label})"/><circle cx="${cx+r*value[0]}" cy="${cy-r*value[1]}" r="3" fill="${color}"/>`;
      root.querySelector('[data-output="plot"]').innerHTML=`<svg class="plot" viewBox="0 0 550 250" role="img" aria-label="Query與Key在單位圓上的旋轉"><defs><marker id="${id}-q" markerWidth="5" markerHeight="5" refX="4" refY="2.5" orient="auto"><path d="M0,0 L5,2.5 L0,5" fill="#4754aa"/></marker><marker id="${id}-k" markerWidth="5" markerHeight="5" refX="4" refY="2.5" orient="auto"><path d="M0,0 L5,2.5 L0,5" fill="#a2743f"/></marker></defs><circle cx="${cx}" cy="${cy}" r="${r}" fill="none" stroke="#d9dfeb"/><line class="axis" x1="${cx-r-15}" x2="${cx+r+15}" y1="${cy}" y2="${cy}"/><line class="axis" x1="${cx}" x2="${cx}" y1="${cy-r-15}" y2="${cy+r+15}"/>${vector(q,'#4754aa','q')}${vector(k,'#a2743f','k')}<text x="${cx+r+17}" y="${cy+4}">x</text><text x="${cx+5}" y="${cy-r-18}">y</text><text x="20" y="28" style="fill:#4754aa">Query：位置 ${m}</text><text x="20" y="48" style="fill:#a2743f">Key：位置 ${n}</text><text x="${cx-4}" y="${cy+15}" text-anchor="end">0</text></svg>`;
      root.querySelector('[data-output="rows"]').innerHTML=`<tr><td>R(mθ)q</td><td>${format(m*theta,3)} rad</td><td>[${q.map(value=>format(value)).join(', ')}]</td></tr><tr><td>R(nθ)k</td><td>${format(n*theta,3)} rad</td><td>[${k.map(value=>format(value)).join(', ')}]</td></tr>`;
      root.querySelector('[data-output="dot"]').textContent=format(Math.abs(dot)<1e-12?0:dot);
      root.querySelector('[data-output="distance"]').textContent=`相對距離 n − m = ${n-m}`;
      root.querySelector('[data-output="formula"]').textContent=`cos((${n} − ${m}) × ${format(theta,2)}) = cos(${format((n-m)*theta,3)}) = ${format(Math.cos((n-m)*theta))}`;
      root.querySelectorAll('[data-shift]').forEach(button=>button.disabled=Math.max(m,n)+Number(button.dataset.shift)>64);
    }
    root.addEventListener('input',update);
    root.querySelectorAll('[data-shift]').forEach(button=>button.addEventListener('click',()=>{for(const name of ['m','n']){const input=root.querySelector(`[data-input="${name}"]`);input.value=Number(input.value)+Number(button.dataset.shift);}update();}));
    root.querySelector('[data-reset]').addEventListener('click',()=>{root.querySelector('[data-input="m"]').value=2;root.querySelector('[data-input="n"]').value=5;root.querySelector('[data-input="theta"]').value=.5;update();});
    update();
  }
  function streaming(root,id) {
    const scores=[1,2,3,4],values=[2,0,4,1];
    const normalWeights=scores.map(score=>Math.exp(score-4));const normalTotal=normalWeights.reduce((sum,value)=>sum+value,0);
    const reference=normalWeights.reduce((sum,weight,index)=>sum+weight*values[index],0)/normalTotal;
    root.innerHTML=`<h3>把 softmax 分批算完</h3><p>單一 Query 的分數固定為 [1, 2, 3, 4]，對應 Value 為 [2, 0, 4, 1]。每批保留目前最大值 m、分母 l，以及加權分子 u。</p><div class="lab-grid two"><label for="${id}-batch">每批位置數<select id="${id}-batch" data-input="batch"><option value="1">1 個</option><option value="2" selected>2 個</option><option value="4">4 個</option></select></label><label>一次計算的結果<output data-output="reference"></output></label></div><div class="table-scroll"><table><thead><tr><th>批次</th><th>新分數</th><th>m</th><th>l</th><th>u</th><th>u / l</th></tr></thead><tbody data-output="rows"></tbody></table></div><div class="lab-result" aria-live="polite"><span>分批計算的最終輸出</span><strong data-output="result"></strong><span data-output="difference"></span></div><div class="lab-formula">m_new = max(m_old, 這批分數)<br>α = exp(m_old − m_new)<br>l_new = α × l_old + Σ exp(sᵢ − m_new)<br>u_new = α × u_old + Σ exp(sᵢ − m_new) × vᵢ</div><p class="lab-message" data-output="message"></p>`;
    function update() {
      const batch=Number(root.querySelector('[data-input="batch"]').value);let m=-Infinity,l=0,u=0;const rows=[];
      for(let start=0;start<scores.length;start+=batch){
        const chunk=scores.slice(start,start+batch);const nextM=Math.max(m,...chunk);const alpha=Number.isFinite(m)?Math.exp(m-nextM):0;
        l*=alpha;u*=alpha;
        for(let j=0;j<chunk.length;j++){const weight=Math.exp(chunk[j]-nextM);l+=weight;u+=weight*values[start+j];}
        m=nextM;rows.push({chunk,m,l,u});
      }
      const result=u/l;
      root.querySelector('[data-output="reference"]').textContent=format(reference);
      root.querySelector('[data-output="rows"]').innerHTML=rows.map((row,index)=>`<tr><td>${index+1}</td><td>[${row.chunk.join(', ')}]</td><td>${row.m}</td><td>${format(row.l,5)}</td><td>${format(row.u,5)}</td><td>${format(row.u/row.l,5)}</td></tr>`).join('');
      root.querySelector('[data-output="result"]').textContent=format(result);
      root.querySelector('[data-output="difference"]').textContent=`與一次計算差值：${Math.abs(result-reference)<1e-12?'0':Math.abs(result-reference).toExponential(2)}`;
      root.querySelector('[data-output="message"]').textContent=rows.length===1?'所有分數同批處理，直接以最大分數 4 做縮放，再計算加權平均。':`分成 ${rows.length} 批後，每次最大值更新，都用 α 把舊的 l、u 換到新的縮放尺度。最終輸出維持 ${format(reference)}。`;
    }
    root.addEventListener('change',update);update();
  }
  window.LectureLabs.register('rope',rope);
  window.LectureLabs.register('streaming-softmax',streaming);
})();
