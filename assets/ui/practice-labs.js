(() => {
  'use strict';
  const esc = value => String(value).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  const fmt = (value, digits = 3) => Number(value).toLocaleString('zh-TW', {maximumFractionDigits: digits});
  const inputNumber = (root, name, fallback, min, max, integer = false) => {
    const raw = root.querySelector('[data-input="'+name+'"]').value;
    let value = raw.trim() === '' ? fallback : Number(raw);
    value = Number.isFinite(value) ? Math.max(min, Math.min(max, value)) : fallback;
    return integer ? Math.round(value) : value;
  };
  function zeroMemory(root, id) {
    root.innerHTML = '<h3>把訓練狀態分到 GPU</h3><div class="lab-grid"><label for="'+id+'-params">參數量（十億）<input id="'+id+'-params" data-input="params" type="number" min=".1" max="405" step=".1" value="8"></label><label for="'+id+'-gpus">資料平行 GPU 數<input id="'+id+'-gpus" data-input="gpus" type="number" min="1" max="128" step="1" value="4"></label></div><div class="table-scroll"><table><thead><tr><th>每卡</th><th>16-bit 權重</th><th>梯度</th><th>主權重＋Adam</th><th>狀態合計</th></tr></thead><tbody data-output="rows"></tbody></table></div><p class="lab-formula" data-output="formula"></p><p class="lab-subresult">單位為十進位 GB。實際峰值再加上 activations、通訊 buffer 與暫時聚合的權重。</p>';
    function update() {
      const n = inputNumber(root, 'params', 8, .1, 405);
      const d = inputNumber(root, 'gpus', 4, 1, 128, true);
      const rows = [['完整副本',2*n,2*n,12*n],['ZeRO-1',2*n,2*n,12*n/d],['ZeRO-2',2*n,2*n/d,12*n/d],['ZeRO-3',2*n/d,2*n/d,12*n/d]];
      root.querySelector('[data-output="rows"]').innerHTML = rows.map((r,i) => '<tr data-stage="'+i+'"><th>'+r[0]+'</th>'+r.slice(1).map(x=>'<td>'+fmt(x)+'</td>').join('')+'<td data-total="'+r.slice(1).reduce((a,b)=>a+b,0)+'"><strong>'+fmt(r.slice(1).reduce((a,b)=>a+b,0))+' GB</strong></td></tr>').join('');
      root.querySelector('[data-output="formula"]').textContent = fmt(n)+'B 參數 × 16 bytes／參數 = '+fmt(16*n)+' GB；ZeRO-3 均分 '+d+' 份，常駐狀態每卡 '+fmt(16*n/d)+' GB。';
    }
    root.addEventListener('input', update); root.addEventListener('change', update); update();
  }
  function rrf(root,id) {
    root.innerHTML='<h3>兩份排名如何合併</h3><div class="lab-grid two"><label for="'+id+'-sparse">BM25 排名<input id="'+id+'-sparse" data-input="sparse" value="c1,c4,c3,c5,c2" maxlength="120"></label><label for="'+id+'-dense">Embedding 排名<input id="'+id+'-dense" data-input="dense" value="c5,c1,c3,c4,c2" maxlength="120"></label><label for="'+id+'-k">RRF 常數 k<input id="'+id+'-k" data-input="k" type="number" min="0" max="1000" value="60"></label><label for="'+id+'-top">送給模型的前幾段<input id="'+id+'-top" data-input="top" type="number" min="1" max="20" value="3"></label></div><p data-output="error" role="status"></p><div class="table-scroll"><table><thead><tr><th>順序</th><th>片段</th><th>BM25</th><th>Embedding</th><th>RRF</th></tr></thead><tbody data-output="rows"></tbody></table></div><p class="lab-result" data-output="selected" aria-live="polite"></p>';
    const parse = name => root.querySelector('[data-input="'+name+'"]').value.split(/[,，、\s]+/).map(x=>x.trim()).filter(Boolean);
    function update() {
      const a=parse('sparse'),b=parse('dense'),error=root.querySelector('[data-output="error"]');
      if (!a.length || !b.length || a.length>20 || b.length>20 || new Set(a).size!==a.length || new Set(b).size!==b.length) {
        error.textContent='每份排名填 1–20 個不重複的片段名稱，以逗號分隔。';
        root.querySelector('[data-output="rows"]').innerHTML='';
        root.querySelector('[data-output="selected"]').textContent='';
        return;
      }
      error.textContent='';
      const k=inputNumber(root,'k',60,0,1000),top=inputNumber(root,'top',3,1,20,true);
      const rows=[...new Set([...a,...b])].map(doc=>{
        const ar=a.indexOf(doc)+1,br=b.indexOf(doc)+1;
        return {doc,ar,br,score:(ar?1/(k+ar):0)+(br?1/(k+br):0)};
      }).sort((x,y)=>y.score-x.score || x.doc.localeCompare(y.doc));
      root.querySelector('[data-output="rows"]').innerHTML=rows.map((r,i)=>'<tr><td>'+(i+1)+'</td><th>'+esc(r.doc)+'</th><td>'+(r.ar?'1/('+fmt(k)+'+'+r.ar+')':'未入選，0')+'</td><td>'+(r.br?'1/('+fmt(k)+'+'+r.br+')':'未入選，0')+'</td><td data-score="'+r.score+'">'+r.score.toFixed(6)+'</td></tr>').join('');
      root.querySelector('[data-output="selected"]').textContent='送入 context：'+rows.slice(0,top).map(r=>r.doc).join(' → ');
    }
    root.addEventListener('input',update);root.addEventListener('change',update);update();
  }
  function tensorShape(root,id) {
    root.innerHTML='<h3>追一次 tensor 的形狀</h3><div class="lab-grid"><label for="'+id+'-batch">Batch 大小 B<input id="'+id+'-batch" data-input="batch" type="number" min="1" max="8" value="2"></label><label for="'+id+'-op">對 x 套用的運算<select id="'+id+'-op" data-input="op"><option value="transpose">x.transpose(1, 2)</option><option value="unsqueeze">x.unsqueeze(1)</option><option value="squeeze">x.squeeze(0)</option><option value="flatten">x.flatten(start_dim=1)</option><option value="linear">Linear(4, 2)(x)</option><option value="cat">torch.cat([x, x], dim=1)</option></select></label></div><p class="lab-formula" data-output="input"></p><div class="lab-result" aria-live="polite"><span>輸出形狀</span><strong data-output="shape"></strong></div><p data-output="meaning"></p><p class="lab-subresult" data-output="elements"></p>';
    function update() {
      const b=inputNumber(root,'batch',2,1,8,true),op=root.querySelector('[data-input="op"]').value;
      let shape,meaning;
      switch(op) {
        case 'unsqueeze':shape=[b,1,3,4];meaning='在 axis 1 插入長度 1 的維度，原來的資料不變。';break;
        case 'squeeze':shape=b===1?[3,4]:[b,3,4];meaning=b===1?'axis 0 長度為 1，這一維被移除。':'axis 0 長度為 '+b+'，squeeze(0) 保留原來的形狀。';break;
        case 'flatten':shape=[b,12];meaning='保留 batch 維，將後面 3×4 個數值展成 12 個特徵。';break;
        case 'linear':shape=[b,3,2];meaning='每個位置的最後 4 個特徵經同一組 Linear 權重映射成 2 個輸出；前面的 batch 與序列維保持。';break;
        case 'cat':shape=[b,6,4];meaning='在 axis 1 拼接兩份 x，該維長度由 3+3 變成 6。';break;
        default:shape=[b,4,3];meaning='axis 1 與 axis 2 交換。每個數值改了索引位置，元素總數保持。';
      }
      const total=shape.reduce((a,c)=>a*c,1);
      root.querySelector('[data-output="input"]').textContent='x.shape = ('+[b,3,4].join(', ')+')；每筆 3 個位置，每個位置 4 個特徵。';
      root.querySelector('[data-output="shape"]').textContent='('+shape.join(', ')+')';
      root.querySelector('[data-output="meaning"]').textContent=meaning;
      root.querySelector('[data-output="elements"]').textContent='輸入 '+(b*12)+' 個元素 → 輸出 '+total+' 個元素。'+(op==='linear'?'Linear 的參數有 2×4 個權重與 2 個 bias，共 10 個。':'');
    }
    root.addEventListener('input',update);root.addEventListener('change',update);update();
  }

  function projection(root,id) {
    root.innerHTML='<h3>把向量投影到直線</h3><div class="lab-grid two"><label for="'+id+'-ux">方向 u 的 x<input id="'+id+'-ux" data-input="ux" type="number" min="-6" max="6" step=".1" value="2"></label><label for="'+id+'-uy">方向 u 的 y<input id="'+id+'-uy" data-input="uy" type="number" min="-6" max="6" step=".1" value="1"></label><label for="'+id+'-vx">向量 v 的 x<input id="'+id+'-vx" data-input="vx" type="number" min="-6" max="6" step=".1" value="4"></label><label for="'+id+'-vy">向量 v 的 y<input id="'+id+'-vy" data-input="vy" type="number" min="-6" max="6" step=".1" value="1"></label></div><p data-output="error" role="status"></p><svg data-output="plot" viewBox="0 0 360 360" style="display:block;width:100%;max-width:460px;margin:0 auto;touch-action:none" aria-label="橘色向量 v、藍色投影 w，以及兩者間的垂直殘差"></svg><p class="lab-subresult">拖動橘點，或改座標。橘點也可用方向鍵移動。</p><div class="table-scroll"><table><tbody data-output="values"></tbody></table></div><p class="lab-formula" data-output="check" aria-live="polite"></p>';
    const plot=root.querySelector('[data-output="plot"]'),origin=180,scale=18;
    const xy=(x,y)=>[origin+scale*x,origin-scale*y];
    const pair=(x,y)=>'('+fmt(x,4)+', '+fmt(y,4)+')';
    let drag=false;
    function update() {
      const ux=inputNumber(root,'ux',2,-6,6),uy=inputNumber(root,'uy',1,-6,6);
      const vx=inputNumber(root,'vx',4,-6,6),vy=inputNumber(root,'vy',1,-6,6),norm=ux*ux+uy*uy;
      const err=root.querySelector('[data-output="error"]');
      const restoreFocus=plot.contains(document.activeElement)&&document.activeElement.matches('[data-drag="v"]');
      const invalid=['ux','uy','vx','vy'].some(key=>{
        const value=root.querySelector('[data-input="'+key+'"]').value;
        return value.trim()===''||!Number.isFinite(Number(value))||Number(value)<-6||Number(value)>6;
      });
      if(invalid) {
        err.textContent='座標請輸入 −6 到 6 的數值。';
        plot.innerHTML='';root.querySelector('[data-output="values"]').innerHTML='';
        root.querySelector('[data-output="check"]').textContent='';return;
      }
      if(norm<1e-12) {
        err.textContent='u=(0, 0) 沒有方向；請改其中一個座標。';
        plot.innerHTML='';root.querySelector('[data-output="values"]').innerHTML='';
        root.querySelector('[data-output="check"]').textContent='';return;
      }
      err.textContent='';
      const c=(vx*ux+vy*uy)/norm,wx=c*ux,wy=c*uy,rx=vx-wx,ry=vy-wy;
      const V=xy(vx,vy),W=xy(wx,wy),du=12/Math.sqrt(norm),A=xy(-du*ux,-du*uy),B=xy(du*ux,du*uy);
      const residualPx=Math.hypot(V[0]-W[0],V[1]-W[1]);
      const labelW=residualPx>1?[W[0]-(V[0]-W[0])*18/residualPx,W[1]-(V[1]-W[1])*18/residualPx+5]:[W[0]-15,W[1]-15];
      let grid='';
      for(let n=-8;n<=8;n+=2) {
        const p=xy(n,n);
        grid+='<path d="M '+p[0]+' 18 V342 M18 '+p[1]+' H342" stroke="#ddd8cd" stroke-width=".6"/>';
        if(n)grid+='<text x="'+p[0]+'" y="194" font-size="10" text-anchor="middle" fill="#64645c">'+n+'</text><text x="166" y="'+(p[1]+3)+'" font-size="10" text-anchor="middle" fill="#64645c">'+n+'</text>';
      }
      plot.innerHTML='<title>v='+pair(vx,vy)+' 投影到 span(u)，w='+pair(wx,wy)+'</title><defs><clipPath id="'+id+'-clip"><rect x="18" y="18" width="324" height="324"/></clipPath></defs><rect x="18" y="18" width="324" height="324" rx="10" fill="#fbfaf6"/>'+grid+'<path d="M18 180 H342 M180 18 V342" stroke="#928f85" stroke-width="1"/><text x="338" y="172" font-size="12">x</text><text x="188" y="28" font-size="12">y</text><g clip-path="url(#'+id+'-clip)"><line x1="'+A[0]+'" y1="'+A[1]+'" x2="'+B[0]+'" y2="'+B[1]+'" stroke="#73968a" stroke-width="2"/><line x1="180" y1="180" x2="'+V[0]+'" y2="'+V[1]+'" stroke="#c6532d" stroke-width="3"/><line x1="180" y1="180" x2="'+W[0]+'" y2="'+W[1]+'" stroke="#246d99" stroke-width="4"/><line x1="'+W[0]+'" y1="'+W[1]+'" x2="'+V[0]+'" y2="'+V[1]+'" stroke="#57534e" stroke-width="2" stroke-dasharray="5 4"/><circle cx="'+W[0]+'" cy="'+W[1]+'" r="4" fill="#246d99"/><circle cx="'+V[0]+'" cy="'+V[1]+'" r="6" fill="#c6532d" stroke="#fff" stroke-width="2" pointer-events="none"/><circle data-drag="v" cx="'+V[0]+'" cy="'+V[1]+'" r="28" fill="transparent" tabindex="0" role="button" aria-label="向量 v。方向鍵移動，每次0.1；目前'+pair(vx,vy)+'" style="cursor:grab"/><text x="'+(V[0]+13)+'" y="'+(V[1]-9)+'" font-size="15" fill="#a13e1d">v</text><text x="'+labelW[0]+'" y="'+labelW[1]+'" text-anchor="middle" font-size="15" fill="#246d99">w</text></g>';
      root.querySelector('[data-output="values"]').innerHTML='<tr><th>沿 u 的係數</th><td data-value="coefficient">'+fmt(c,4)+'</td></tr><tr><th>投影 w</th><td data-value="projection">'+pair(wx,wy)+'</td></tr><tr><th>殘差 v − w</th><td data-value="residual">'+pair(rx,ry)+'</td></tr><tr><th>到直線的距離</th><td data-value="distance">'+fmt(Math.hypot(rx,ry),4)+'</td></tr>';
      const dot=Math.abs(rx*ux+ry*uy)<1e-10?0:rx*ux+ry*uy;
      root.querySelector('[data-output="check"]').textContent='殘差 · u = '+fmt(dot,8)+'，所以殘差與直線垂直。';
      if(restoreFocus)plot.querySelector('[data-drag="v"]').focus({preventScroll:true});
    }
    function setV(vx,vy) {
      root.querySelector('[data-input="vx"]').value=Math.max(-6,Math.min(6,Math.round(vx*10)/10));
      root.querySelector('[data-input="vy"]').value=Math.max(-6,Math.min(6,Math.round(vy*10)/10));
      update();
    }
    function pointer(e) {
      const rect=plot.getBoundingClientRect();
      setV(((e.clientX-rect.left)*360/rect.width-origin)/scale,(origin-(e.clientY-rect.top)*360/rect.height)/scale);
    }
    plot.addEventListener('pointerdown',e=>{if(e.target.closest('[data-drag="v"]')){drag=true;plot.setPointerCapture(e.pointerId);e.preventDefault();pointer(e);plot.querySelector('[data-drag="v"]').focus({preventScroll:true});}});
    plot.addEventListener('pointermove',e=>{if(drag)pointer(e);});
    const stop=()=>{drag=false;};plot.addEventListener('pointerup',stop);plot.addEventListener('pointercancel',stop);
    plot.addEventListener('keydown',e=>{
      const delta={ArrowRight:[.1,0],ArrowLeft:[-.1,0],ArrowUp:[0,.1],ArrowDown:[0,-.1]}[e.key];
      if(delta&&e.target.matches('[data-drag="v"]')) {
        e.preventDefault();setV(inputNumber(root,'vx',4,-6,6)+delta[0],inputNumber(root,'vy',1,-6,6)+delta[1]);
        plot.querySelector('[data-drag="v"]').focus();
      }
    });
    root.addEventListener('input',update);update();
  }

  window.LectureLabs.register('projection',projection);
  window.LectureLabs.register('zero-memory',zeroMemory);
  window.LectureLabs.register('rrf',rrf);
  window.LectureLabs.register('tensor-shape',tensorShape);
})();
