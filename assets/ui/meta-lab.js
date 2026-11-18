(() => {
  'use strict';
  const fmt = (n, digits = 4) => (Math.abs(n) < 1e-10 ? 0 : n).toLocaleString('zh-TW', {maximumFractionDigits: digits});

  function metaInitialization(root, id) {
    root.innerHTML = '<h3>同一個起點，先各學一步</h3>'
      + '<div class="lab-grid two"><label for="' + id + '-phi">共同起點 φ：<output data-out="phi">0</output><input id="' + id + '-phi" data-input="phi" type="range" min="-1" max="5" step="0.01" value="0"></label>'
      + '<label for="' + id + '-alpha">內層步長 α：<output data-out="alpha">0.2</output><input id="' + id + '-alpha" data-input="alpha" type="range" min="0" max="0.45" step="0.01" value="0.2"></label></div>'
      + '<label for="' + id + '-curvature">任務 B 曲率<select id="' + id + '-curvature" data-input="curvature"><option value="4">4（A 的四倍）</option><option value="1">1（和 A 相同）</option></select></label>'
      + '<div class="lab-presets"><button type="button" data-preset="meta">起點 0.8</button><button type="button" data-preset="joint">起點 3.2</button><button type="button" data-preset="overshoot">看一步跨過目標</button></div>'
      + '<svg data-out="plot" viewBox="0 0 440 185" style="display:block;width:100%;max-width:600px;margin:auto" role="img" aria-label="兩個任務從共同起點移動到適應後參數的位置"></svg>'
      + '<p>空心圓是共同起點，實心圓是學一步後的位置；菱形是各任務的目標。</p>'
      + '<div class="table-scroll"><table><thead><tr><th>任務</th><th>更新後參數</th><th>更新後損失</th></tr></thead><tbody data-out="tasks"></tbody></table></div>'
      + '<div aria-live="polite"><div class="lab-result"><span>兩任務損失總和</span><strong data-out="loss"></strong></div>'
      + '<div class="lab-grid two"><p>完整外層梯度<br><strong data-out="exact"></strong></p><p>一階近似梯度<br><strong data-out="first-order"></strong></p></div>'
      + '<p data-out="best"></p></div>';

    const phiInput = root.querySelector('[data-input="phi"]');
    const alphaInput = root.querySelector('[data-input="alpha"]');
    const curvatureInput = root.querySelector('[data-input="curvature"]');

    function update() {
      const phi = Number(phiInput.value);
      const alpha = Number(alphaInput.value);
      const curvatureB = Number(curvatureInput.value);
      const tasks = [{name: 'A', target: 0, curvature: 1, color: '#255985'}, {name: 'B', target: 4, curvature: curvatureB, color: '#9c5620'}];
      let total = 0, exact = 0, firstOrder = 0, numerator = 0, denominator = 0;
      for (const t of tasks) {
        t.factor = 1 - alpha * t.curvature;
        t.adapted = t.target + t.factor * (phi - t.target);
        t.queryLoss = 0.5 * t.curvature * (t.adapted - t.target) ** 2;
        total += t.queryLoss;
        exact += t.curvature * t.factor ** 2 * (phi - t.target);
        firstOrder += t.curvature * (t.adapted - t.target);
        const weight = t.curvature * t.factor ** 2;
        numerator += weight * t.target;
        denominator += weight;
      }
      const values = [phi, 0, 4, ...tasks.map(t => t.adapted)];
      const minimum = Math.floor(Math.min(...values) - 0.5);
      const maximum = Math.ceil(Math.max(...values) + 0.5);
      const x = value => 58 + (value - minimum) / (maximum - minimum) * 355;
      let plot = '';
      for (let value = minimum; value <= maximum; value++) {
        const px = x(value);
        plot += '<path d="M' + px + ' 32 V142" stroke="#dedbd2" stroke-width="0.7"/><text x="' + px + '" y="166" text-anchor="middle" font-size="12" fill="currentColor">' + value + '</text>';
      }
      tasks.forEach((t, i) => {
        const y = 60 + i * 64, start = x(phi), end = x(t.adapted), target = x(t.target);
        plot += '<text x="14" y="' + (y + 5) + '" font-size="16" fill="' + t.color + '">' + t.name + '</text>'
          + '<path d="M48 ' + y + ' H424" stroke="#77776d" stroke-width="1"/>'
          + '<path d="M' + start + ' ' + y + ' H' + end + '" stroke="' + t.color + '" stroke-width="3"/>'
          + '<path d="M' + target + ' ' + (y - 8) + ' l8 8 -8 8 -8 -8 Z" fill="#fff" stroke="#232e36" stroke-width="1.6"/>'
          + '<circle cx="' + start + '" cy="' + y + '" r="6" fill="#fff" stroke="' + t.color + '" stroke-width="2"/>'
          + '<circle cx="' + end + '" cy="' + y + '" r="5" fill="' + t.color + '"/>'
          + '<text x="' + target + '" y="' + (y - 16) + '" font-size="11" text-anchor="middle" fill="currentColor">目標 ' + t.target + '</text>';
      });
      root.querySelector('[data-out="plot"]').innerHTML = plot;
      root.querySelector('[data-out="phi"]').textContent = fmt(phi, 2);
      root.querySelector('[data-out="alpha"]').textContent = fmt(alpha, 2);
      root.querySelector('[data-out="tasks"]').innerHTML = tasks.map(t => '<tr><th>' + t.name + '</th><td>' + fmt(t.adapted) + '</td><td>' + fmt(t.queryLoss) + '</td></tr>').join('');
      for (const [name, value] of [['loss', total], ['exact', exact], ['first-order', firstOrder]]) {
        const output = root.querySelector('[data-out="' + name + '"]');
        output.textContent = fmt(value);
        output.dataset.value = value;
      }
      const best = numerator / denominator;
      const joint = 4 * curvatureB / (1 + curvatureB);
      root.querySelector('[data-out="best"]').textContent = '固定目前步長，最佳共同起點為 ' + fmt(best) + '；直接合併兩任務損失的最佳值為 ' + fmt(joint) + '。';
    }

    root.addEventListener('input', update);
    root.addEventListener('change', update);
    root.querySelectorAll('[data-preset]').forEach(button => button.addEventListener('click', () => {
      curvatureInput.value = '4';
      alphaInput.value = button.dataset.preset === 'overshoot' ? '0.4' : '0.2';
      phiInput.value = button.dataset.preset === 'meta' ? '0.8' : button.dataset.preset === 'joint' ? '3.2' : '0';
      update();
    }));
    update();
  }
  window.LectureLabs.register('meta-initialization', metaInitialization);
})();
