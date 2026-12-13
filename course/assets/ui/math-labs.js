(() => {
  'use strict';
  const fmt=(n,d=3)=>Number(n).toLocaleString('zh-TW',{maximumFractionDigits:d});
  const point=(x,y)=>[200+48*x,200-48*y];
  function pcaDirection(root,id) {
    const rows=[[2,1],[1,2],[-1,-2],[-2,-1]];
    root.innerHTML='<h3>轉動投影方向</h3><label for="'+id+'-angle">方向角度 <output data-out="angle">45°</output><input id="'+id+'-angle" data-input="angle" type="range" min="0" max="180" step="1" value="45"></label><div class="lab-presets"><button type="button" data-angle="0">0°</button><button type="button" data-angle="45">45°</button><button type="button" data-angle="90">90°</button><button type="button" data-angle="135">135°</button></div><svg data-out="plot" viewBox="0 0 400 400" style="display:block;width:100%;max-width:460px;margin:auto" role="img" aria-label="四個資料點、投影直線、投影點與垂直重建誤差"></svg><div class="table-scroll"><table><thead><tr><th>原資料 x</th><th>一維座標 z</th><th>重建 x̂</th></tr></thead><tbody data-out="rows"></tbody></table></div><div class="lab-result" aria-live="polite"><span>保留變異</span><strong data-out="retained"></strong></div><p data-out="error" class="lab-formula"></p><p>藍點是原資料，橘點是重建結果；兩點間的虛線越短，重建誤差越小。</p>';
    const angle=root.querySelector('[data-input="angle"]');
    function update() {
      const degrees=Number(angle.value),radians=degrees*Math.PI/180,c=Math.cos(radians),s=Math.sin(radians);
      root.querySelector('[data-out="angle"]').textContent=degrees+'°';
      let variance=0,error=0,plot='';
      for(let n=-3;n<=3;n++) {
        const p=point(n,n);
        plot+='<path d="M'+p[0]+' 32 V368 M32 '+p[1]+' H368" stroke="#dedbd2" stroke-width=".6"/>';
        if(n)plot+='<text x="'+p[0]+'" y="216" font-size="11" text-anchor="middle" fill="#616159">'+n+'</text><text x="184" y="'+(p[1]+4)+'" font-size="11" text-anchor="middle" fill="#616159">'+n+'</text>';
      }
      plot+='<path d="M24 200 H376 M200 24 V376" stroke="#77776d" stroke-width="1.2"/><text x="379" y="194" font-size="13">x₁</text><text x="208" y="24" font-size="13">x₂</text>';
      const a=point(-3.4*c,-3.4*s),b=point(3.4*c,3.4*s);
      plot+='<path d="M'+a.join(' ')+' L'+b.join(' ')+'" stroke="#297768" stroke-width="2.5"/>';
      const table=rows.map((x,i)=>{
        const z=x[0]*c+x[1]*s,hat=[z*c,z*s],p=point(...x),q=point(...hat);
        variance+=z*z/rows.length;error+=(x[0]-hat[0])**2+(x[1]-hat[1])**2;
        plot+='<path d="M'+p.join(' ')+' L'+q.join(' ')+'" stroke="#9b8f74" stroke-dasharray="4 3" stroke-width="1.6"/><circle cx="'+q[0]+'" cy="'+q[1]+'" r="6" fill="#c57c2b"/><circle cx="'+p[0]+'" cy="'+p[1]+'" r="6" fill="#255985"/><text x="'+(p[0]+10)+'" y="'+(p[1]-8)+'" font-size="12" fill="#25384b">'+(i+1)+'</text>';
        return '<tr><td>('+x.join(', ')+')</td><td>'+fmt(z)+'</td><td>('+hat.map(v=>fmt(v)).join(', ')+')</td></tr>';
      }).join('');
      const retained=100*variance/5;
      root.querySelector('[data-out="plot"]').innerHTML=plot;
      root.querySelector('[data-out="rows"]').innerHTML=table;
      const out=root.querySelector('[data-out="retained"]');out.textContent=fmt(variance)+' / 5 = '+fmt(retained,1)+'%';out.dataset.variance=variance;out.dataset.ratio=retained/100;
      const err=root.querySelector('[data-out="error"]');err.textContent='四筆資料的重建平方誤差總和 = '+fmt(error)+'；20 − 4 × '+fmt(variance)+' = '+fmt(error)+'。';err.dataset.sse=error;
    }
    root.addEventListener('input',update);
    root.querySelectorAll('[data-angle]').forEach(button=>button.addEventListener('click',()=>{angle.value=button.dataset.angle;update();}));
    update();
  }
  function svdRank(root,id) {
    root.innerHTML='<h3>留下多少個奇異值</h3><div class="lab-grid two"><label for="'+id+'-spectrum">奇異值<select id="'+id+'-spectrum" data-input="spectrum"><option value="decay">5、2、1</option><option value="flat">3、2.9、2.8</option></select></label><label for="'+id+'-rank">保留 rank：<output data-out="rank">1</output><input id="'+id+'-rank" data-input="rank" type="range" min="0" max="3" step="1" value="1"></label></div><div class="table-scroll"><table><thead><tr><th>奇異值</th><th>σ²</th><th>狀態</th></tr></thead><tbody data-out="components"></tbody></table></div><div class="lab-grid two"><div><h4>原矩陣 A</h4><div data-out="original"></div></div><div><h4>重建 Aₖ</h4><div data-out="reconstructed"></div></div></div><div class="lab-result" aria-live="polite"><span>保留平方能量</span><strong data-out="energy"></strong></div><p class="lab-formula" data-out="error"></p>';
    function matrixTable(a) {
      return '<table aria-label="3乘3矩陣"><tbody>'+a.map(row=>'<tr>'+row.map(x=>'<td style="padding:.5em;text-align:right">'+fmt(x)+'</td>').join('')+'</tr>').join('')+'</tbody></table>';
    }
    const fromValues=s=>[[(s[0]+s[1])/2,(s[0]-s[1])/2,0],[(s[0]-s[1])/2,(s[0]+s[1])/2,0],[0,0,s[2]]];
    function update() {
      const sigmas=root.querySelector('[data-input="spectrum"]').value==='flat'?[3,2.9,2.8]:[5,2,1],k=Number(root.querySelector('[data-input="rank"]').value);
      const total=sigmas.reduce((a,x)=>a+x*x,0),error=sigmas.slice(k).reduce((a,x)=>a+x*x,0),kept=sigmas.map((x,i)=>i<k?x:0),ratio=1-error/total;
      root.querySelector('[data-out="rank"]').textContent=k;
      root.querySelector('[data-out="components"]').innerHTML=sigmas.map((x,i)=>'<tr><th>σ'+(i+1)+' = '+fmt(x)+'</th><td>'+fmt(x*x)+'</td><td>'+(i<k?'保留':'捨去')+'</td></tr>').join('');
      root.querySelector('[data-out="original"]').innerHTML=matrixTable(fromValues(sigmas));
      root.querySelector('[data-out="reconstructed"]').innerHTML=matrixTable(fromValues(kept));
      const energy=root.querySelector('[data-out="energy"]');energy.textContent=fmt(total-error)+' / '+fmt(total)+' = '+fmt(ratio*100,2)+'%';energy.dataset.ratio=ratio;
      const out=root.querySelector('[data-out="error"]');out.textContent='重建平方誤差 ‖A − Aₖ‖²F = '+fmt(error)+'；Frobenius 距離 = '+fmt(Math.sqrt(error))+'。';out.dataset.sse=error;
    }
    root.addEventListener('input',update);root.addEventListener('change',update);update();
  }
  window.LectureLabs.register('pca-direction',pcaDirection);
  window.LectureLabs.register('svd-rank',svdRank);
})();
