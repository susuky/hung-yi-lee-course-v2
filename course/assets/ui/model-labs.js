(() => {
  'use strict';
  const format=(n,d=4)=>Number(n).toLocaleString('zh-TW',{maximumFractionDigits:d});
  const vector=values=>`(${values.map(v=>format(v)).join(', ')})`;
  const dot=(a,b)=>a.reduce((sum,v,i)=>sum+v*b[i],0);
  function rankOne(root,id) {
    root.innerHTML=`<h3>改一個目標向量，觀察其他輸入</h3><p>固定 W = C = I、目標 key = (1, 0)。選擇新的目標輸出 v*，程式會重算 rank-one 更新。</p><div class="lab-grid two"><label for="${id}-vx">目標第一分量：<output data-value="vx"></output><input id="${id}-vx" data-input="vx" type="range" min="-2" max="3" step=".1" value="1"></label><label for="${id}-vy">目標第二分量：<output data-value="vy"></output><input id="${id}-vy" data-input="vy" type="range" min="-2" max="3" step=".1" value="1"></label></div><div class="lab-formula" data-output="formula"></div><div class="table-scroll"><table><thead><tr><th>輸入 key</th><th>原輸出</th><th>更新後輸出</th><th>輸出差</th></tr></thead><tbody data-output="rows"></tbody></table></div><p class="lab-message" data-output="message"></p><div class="lab-controls"><button data-reset>還原 v* = (1, 1)</button><button data-target="2">試 v* = (1, 2)</button></div>`;
    function update(){
      const vx=Number(root.querySelector('[data-input="vx"]').value),vy=Number(root.querySelector('[data-input="vy"]').value);
      for(const [name,value] of Object.entries({vx,vy}))root.querySelector(`[data-value="${name}"]`).textContent=format(value);
      root.querySelector('[data-output="formula"]').innerHTML=`r = (${format(vx-1)}, ${format(vy)})<br>ΔW = [[${format(vx-1)}, 0], [${format(vy)}, 0]]<br>W_new = [[${format(vx)}, 0], [${format(vy)}, 1]]`;
      const inputs=[[1,0],[0,1],[1,1]];
      root.querySelector('[data-output="rows"]').innerHTML=inputs.map((input,i)=>{
        const after=[vx*input[0],vy*input[0]+input[1]],change=after.map((v,j)=>v-input[j]);
        return `<tr data-probe="${i}"><td>${vector(input)}${i===0?'（目標）':''}</td><td>${vector(input)}</td><td data-result>${vector(after)}</td><td>${vector(change)}</td></tr>`;
      }).join('');
      root.querySelector('[data-output="message"]').textContent=`目標輸入得到 ${vector([vx,vy])}；(0, 1) 保留原輸出；混合輸入 (1, 1) 的輸出差為 ${vector([vx-1,vy])}。`;
    }
    root.addEventListener('input',update);
    root.querySelector('[data-reset]').addEventListener('click',()=>{root.querySelector('[data-input="vx"]').value=1;root.querySelector('[data-input="vy"]').value=1;update();});
    root.querySelector('[data-target]').addEventListener('click',()=>{root.querySelector('[data-input="vx"]').value=1;root.querySelector('[data-input="vy"]').value=2;update();});
    update();
  }
  function taskVector(root,id) {
    const inputs=[[2,1,0],[0,2,3]];
    const settings={shared:{a:[1,1,0],b:[0,1,1]},separate:{a:[1,0,0],b:[0,0,1]}};
    root.innerHTML=`<h3>兩個 task vector 合併後的輸出</h3><p>基底 θ = (0, 0, 0)。模型先計算權重與輸入的內積，再取 ReLU：負值設為 0，其餘保留。</p><div class="lab-grid"><label for="${id}-scenario">更新設定<select id="${id}-scenario" data-input="scenario"><option value="shared">共同改動中間權重</option><option value="separate">改動互不影響的方向</option></select></label><label for="${id}-alpha">A 的係數 α：<output data-value="alpha"></output><input id="${id}-alpha" data-input="alpha" type="range" min="0" max="2" step=".01" value="1"></label><label for="${id}-beta">B 的係數 β：<output data-value="beta"></output><input id="${id}-beta" data-input="beta" type="range" min="0" max="2" step=".01" value="1"></label></div><div class="lab-formula" data-output="formula"></div><div class="lab-result" aria-live="polite"><span>合併參數</span><strong data-output="weights"></strong></div><div class="table-scroll"><table><thead><tr><th>測試輸入</th><th>原專家輸出</th><th>合併後加權和</th><th>合併後輸出</th><th>差值</th></tr></thead><tbody data-output="rows"></tbody></table></div><p class="lab-message" data-output="message"></p><div class="lab-controls"><button data-coeff="1">α = β = 1</button><button data-coeff=".5">α = β = 0.5</button></div>`;
    function update(){
      const scenario=root.querySelector('[data-input="scenario"]').value,{a,b}=settings[scenario],alpha=Number(root.querySelector('[data-input="alpha"]').value),beta=Number(root.querySelector('[data-input="beta"]').value);
      const weights=a.map((v,i)=>alpha*v+beta*b[i]);
      for(const [name,value] of Object.entries({alpha,beta}))root.querySelector(`[data-value="${name}"]`).textContent=format(value,2);
      root.querySelector('[data-output="formula"]').textContent=`τA = ${vector(a)}；τB = ${vector(b)}；θ_merge = ${format(alpha,2)} × τA + ${format(beta,2)} × τB`;
      root.querySelector('[data-output="weights"]').textContent=vector(weights);
      root.querySelector('[data-output="rows"]').innerHTML=inputs.map((input,i)=>{
        const expert=Math.max(0,dot(i===0?a:b,input)),sum=dot(weights,input),output=Math.max(0,sum);
        return `<tr data-task="${i}"><td>${i===0?'A':'B'}：${vector(input)}</td><td>${format(expert)}</td><td>${format(sum)}</td><td data-result>${format(output)}</td><td>${format(output-expert)}</td></tr>`;
      }).join('');
      root.querySelector('[data-output="message"]').textContent=scenario==='shared'?'A 的輸出為 3α + β，B 的輸出為 2α + 5β；兩邊的係數都會影響兩個任務。':'A 的輸出為 2α，B 的輸出為 3β；這兩個測試輸入各自不使用另一任務改動的方向。';
    }
    root.addEventListener('input',update);root.addEventListener('change',update);
    root.querySelectorAll('[data-coeff]').forEach(button=>button.addEventListener('click',()=>{for(const name of ['alpha','beta'])root.querySelector(`[data-input="${name}"]`).value=button.dataset.coeff;update();}));
    update();
  }
  window.LectureLabs.register('rank-one-edit',rankOne);
  window.LectureLabs.register('task-vector',taskVector);
})();
