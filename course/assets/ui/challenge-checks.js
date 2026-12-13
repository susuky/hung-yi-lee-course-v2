(function (root, factory) {
  const api = factory();
  if (typeof module === 'object' && module.exports) module.exports = api;
  else root.ChallengeChecks = api;
})(typeof window !== 'undefined' ? window : globalThis, function () {
  'use strict';

  const VARIANTS = 3;
  const keys = {
    'foundations-regression': 'regression-gradient',
    'linear-algebra-pagerank': 'pagerank-step',
    'local-llm-memory': 'memory-budget',
    'training-regularization': 'validation-selection',
    'agent-repair-loop': 'contract-boundaries',
    'generation-noise': 'diffusion-error',
    'speech-ctc': 'ctc-paths',
    'reinforcement-bellman': 'terminal-target',
    'circuits-thevenin': 'thevenin-load',
    'research-shortcut': 'paired-experiment'
  };
  const esc = value => String(value == null ? '' : value).replace(/[&<>"']/g, char => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[char]));
  const number = (id, label, answer, hint) => ({id, label, answer, hint, kind: 'number', tolerance: 0.000051});
  const integer = (id, label, answer, hint) => ({id, label, answer: String(answer), hint, kind: 'integer'});
  const output = (id, label, answer, hint) => ({id, label, answer, hint, kind: 'text'});
  const average = values => values.reduce((sum, value) => sum + value, 0) / values.length;
  const table = (columns, rows) => ({columns, rows});

  const generators = {
    'regression-gradient'(variant) {
      const p = [
        {x: [-1, 1, 2], y: [-1, 3, 5], w: 1, b: 0, lr: 0.1},
        {x: [0, 1, 3], y: [2, 1, -1], w: 0.5, b: 1, lr: 0.05},
        {x: [-2, 0, 2], y: [-5, 1, 7], w: 2, b: -1, lr: 0.125}
      ][variant];
      const errors = p.x.map((x, i) => p.w * x + p.b - p.y[i]);
      const dw = 2 * average(errors.map((e, i) => e * p.x[i]));
      const db = 2 * average(errors);
      return {
        title: '同一步梯度更新', parameters: p,
        instructions: [`模型 ŷ = wx + b，L = mean((ŷ − y)²)。起點 w = ${p.w}、b = ${p.b}，learning rate = ${p.lr}。`, '請用同一個起點計算兩個梯度，再同時更新 w 與 b。'],
        table: table(['x', 'y'], p.x.map((x, i) => [x, p.y[i]])),
        fields: [
          number('dw', '∂L/∂w', dw, '先算每筆 ŷ − y，乘以 x，再取平均乘 2。'),
          number('db', '∂L/∂b', db, '對 b 微分後是 2 × mean(ŷ − y)；不乘 x。'),
          number('w', '更新後 w', p.w - p.lr * dw, 'w_new = w_old − learning rate × ∂L/∂w。'),
          number('b', '更新後 b', p.b - p.lr * db, 'b 的梯度必須使用更新前的 w、b。')
        ],
        explanation: '兩個參數共用更新前的梯度；先改 w 再重新算 b 的梯度，會變成另一種演算法。'
      };
    },
    'pagerank-step'(variant) {
      const p = [
        {rank: [0.2, 0.5, 0.3], damping: 0.85},
        {rank: [0.6, 0.1, 0.3], damping: 0.5},
        {rank: [0.1, 0.2, 0.7], damping: 0.9}
      ][variant];
      // Columns are source nodes. C has no outlinks and redistributes uniformly.
      const moved = [p.rank[1] + p.rank[2] / 3, p.rank[0] / 2 + p.rank[2] / 3, p.rank[0] / 2 + p.rank[2] / 3];
      const next = moved.map(value => p.damping * value + (1 - p.damping) / 3);
      return {
        title: 'Dangling node 的一次傳遞', parameters: p,
        instructions: ['有向圖：A → B、C；B → A；C 沒有出邊。每個節點均分流量；C 的流量均分給 A、B、C。', `起始 p = (${p.rank.join(', ')})，damping d = ${p.damping}。每一步再加入均勻 teleport：(1 − d)/3。請計算 p′ = dMp + (1 − d)/3。`],
        fields: [
          number('a', '下一步 p′(A)', next[0], 'A 收到 B 的全部流量，以及 C 的 1/3；之後才乘 damping 並加 teleport。'),
          number('b', '下一步 p′(B)', next[1], 'B 收到 A 的 1/2 與 C 的 1/3。'),
          number('c', '下一步 p′(C)', next[2], 'C 收到 A 的 1/2 與自己重新分配的 1/3。'),
          number('delta', '本步 L1 變化 Σ|p′ − p|', next.reduce((sum, value, i) => sum + Math.abs(value - p.rank[i]), 0), '逐節點取差的絕對值再相加；不要先把有正有負的差相加。')
        ],
        explanation: '三個新機率相加為 1。C 的流量若直接消失，這個守恆檢查就會失敗。'
      };
    },
    'memory-budget'(variant) {
      const p = [
        {parameters: 2000000000, bits: 4, layers: 24, heads: 4, dimension: 128, bytes: 2, batch: 2, capacity: 6, reserved: 1},
        {parameters: 4000000000, bits: 8, layers: 32, heads: 8, dimension: 128, bytes: 2, batch: 1, capacity: 12, reserved: 2},
        {parameters: 1500000000, bits: 4, layers: 28, heads: 4, dimension: 128, bytes: 1, batch: 3, capacity: 5, reserved: 1.25}
      ][variant];
      const weights = p.parameters * p.bits / 8;
      const cache = 2 * p.layers * p.heads * p.dimension * p.bytes * p.batch;
      const available = (p.capacity - p.reserved) * 2 ** 30 - weights;
      return {
        title: '換模型後重算記憶體', parameters: p,
        instructions: [`${p.parameters.toLocaleString('en-US')} 個參數、${p.bits}-bit 權重；${p.layers} 層、${p.heads} KV heads、head dimension ${p.dimension}、每個 KV 元素 ${p.bytes} byte、batch ${p.batch}。`, `總容量 ${p.capacity} GiB，預留 ${p.reserved} GiB。1 GiB = 2³⁰ bytes；每個 token 同時儲存 K 與 V。只計權重、KV 與預留空間。`],
        fields: [
          number('weights', '權重大小（GiB）', weights / 2 ** 30, '參數量 × bit 數 ÷ 8，再除以 2³⁰。'),
          integer('cache', '每增加一個 context token，整個 batch 的 KV bytes', cache, '2 × 層數 × KV heads × head dimension × 每元素 bytes × batch。'),
          integer('context', '可容納的最大整數 context', Math.floor(available / cache), '先從總 bytes 扣除預留與權重，再除以每 token 的 KV bytes，最後向下取整。'),
          integer('double_batch', '只把 batch 加倍後的最大 context', Math.floor(available / (2 * cache)), '從尚未取整的可用 bytes 重算；不要先四捨五入權重 GiB。')
        ],
        explanation: '權重只存一份，KV 隨 batch 線性增加。先用 bytes 完成運算，最後才把 context 向下取整。'
      };
    },
    'validation-selection'(variant) {
      const p = [
        {rows: [[0, 0.12, 0.44, 0.46, 0.48], [0.01, 0.2, 0.32, 0.34, 0.36], [1, 0.45, 0.48, 0.5, 0.52]], threshold: 0.05},
        {rows: [[0, 0.1, 0.37, 0.39, 0.41], [0.01, 0.17, 0.34, 0.36, 0.38], [1, 0.29, 0.28, 0.3, 0.32]], threshold: 0.07},
        {rows: [[0, 0.18, 0.29, 0.31, 0.33], [0.01, 0.23, 0.3, 0.32, 0.34], [1, 0.42, 0.43, 0.45, 0.47]], threshold: 0.01}
      ][variant];
      const selected = p.rows.reduce((best, row) => average(row.slice(2)) < average(best.slice(2)) ? row : best);
      const baseline = p.rows[0];
      const improvements = baseline.slice(2).map((value, i) => value - selected[i + 2]);
      return {
        title: '用相同 seeds 選 regularization', parameters: p,
        instructions: ['以下是同一份 train/validation split。每個 λ 跑相同的 3 個 seeds；log loss 越低越好。依 3 個 validation loss 的平均選 λ。', `穩定改善定義：同一 seed 的 validation loss 比 λ = 0 至少低 ${p.threshold}。請先選模型，再計算改善。`],
        table: table(['λ', '平均 train loss', 'validation seed 1', 'validation seed 2', 'validation seed 3'], p.rows),
        fields: [
          number('lambda', '選中的 λ', selected[0], '比較 validation 的 3-seed 平均；train loss 最低的模型未必被選中。'),
          number('validation', '選中模型的平均 validation loss', average(selected.slice(2)), '將選中那一列的 3 個 validation loss 相加後除以 3。'),
          number('gain', '相對 λ = 0 的平均 validation 改善', average(improvements), '每個 seed 先算 baseline loss − selected loss，再平均；改善為正。'),
          integer('stable', `改善至少 ${p.threshold} 的 seeds 數`, improvements.filter(value => value + 1e-12 >= p.threshold).length, '使用同 seed 配對比較；若選中 λ = 0，與自己的改善量是 0。')
        ],
        explanation: '選擇依據是固定 validation split 上的跨 seed 表現；最終 test set 留到模型與規則確定後使用。'
      };
    },
    'contract-boundaries'(variant) {
      const p = [
        {threshold: 10000, shipping: 500, divisor: 10, huge: '100000000000000009'},
        {threshold: 12000, shipping: 600, divisor: 8, huge: '100000000000000023'},
        {threshold: 8000, shipping: 300, divisor: 5, huge: '100000000000000017'}
      ][variant];
      const huge = BigInt(p.huge);
      return {
        title: '折扣函式的邊界輸出', parameters: p,
        instructions: [`金額單位為整數分。先累加 price × quantity；折扣前 subtotal ≥ ${p.threshold} 時，折扣額為 subtotal // ${p.divisor} 且免運；否則運費 ${p.shipping}。空購物車或全部數量為 0 時總價 0。任何負價格或負數量都先拋出 ValueError。`, '這組參數只用於本頁驗證。請按契約預測正確函式的回傳值；超大整數請用 Python 整數運算，避免 float 捨入。'],
        fields: [
          integer('below', `quote([(${p.threshold - 1}, 1)])`, p.threshold - 1 + p.shipping, '門檻看折扣前 subtotal；差 1 分尚未達標，必須加運費。'),
          integer('exact', `quote([(${p.threshold}, 1)])`, p.threshold - Math.floor(p.threshold / p.divisor), '使用 ≥；剛好達門檻時已享折扣與免運。'),
          integer('huge', `quote([(${p.huge}, 1)])`, (huge - huge / BigInt(p.divisor)).toString(), '先做整數 // 算折扣額，再從 subtotal 扣除；float 乘折扣率會丟失尾數。'),
          output('invalid', 'quote([(-1, 0)]) 的結果（填例外名稱）', ['ValueError'], '契約要求先檢查每個 price 與 quantity；數量 0 不會讓負價格合法。')
        ],
        explanation: '門檻、取整位置與輸入檢查都屬於契約。把折扣後金額拿去判定運費，會讓邊界案例失敗。'
      };
    },
    'diffusion-error'(variant) {
      const p = [
        {alpha: 0.64, x0: 2, epsilon: -1, delta: 0.2, variance: 0.04},
        {alpha: 0.36, x0: -1, epsilon: 0.5, delta: -0.3, variance: 0.09},
        {alpha: 0.25, x0: 1.5, epsilon: -0.5, delta: 0.1, variance: 0.01}
      ][variant];
      const xt = Math.sqrt(p.alpha) * p.x0 + Math.sqrt(1 - p.alpha) * p.epsilon;
      const error = -Math.sqrt((1 - p.alpha) / p.alpha) * p.delta;
      return {
        title: '噪聲估計誤差如何放大', parameters: p,
        instructions: [`x_t = √ᾱ x₀ + √(1 − ᾱ) ε；x̂₀ = (x_t − √(1 − ᾱ) ε̂)/√ᾱ。ᾱ = ${p.alpha}、x₀ = ${p.x0}、ε = ${p.epsilon}、ε̂ = ε + δ、這次 δ = ${p.delta}。`, `另一個重複實驗中，δ 的平均為 0、variance = ${p.variance}。請推導重建誤差，而後判讀這個重複實驗的 MSE。`],
        fields: [
          number('xt', '正向過程 x_t', xt, '兩項分別乘 √ᾱ 與 √(1 − ᾱ)，保留 ε 的正負號。'),
          number('error', '這次重建誤差 x̂₀ − x₀', error, '代回重建式可得 −√((1 − ᾱ)/ᾱ) × δ；注意負號。'),
          number('mse', '重複實驗的理論 MSE', (1 - p.alpha) / p.alpha * p.variance, '零均值時 E[δ²] = variance，MSE = (1 − ᾱ)/ᾱ × variance。'),
          integer('ratio', '只把 δ 的標準差加倍，MSE 變成原本幾倍？', 4, 'MSE 隨 variance 變化；variance 是標準差的平方。')
        ],
        explanation: '相同的噪聲估計誤差，在較小 ᾱ 時會被放大。比較 schedule 時要固定模型誤差的設定。'
      };
    },
    'ctc-paths'(variant) {
      const p = {a: [[0.4, 0.4, 0.4], [0.7, 0.2, 0.8], [0.3, 0.8, 0.6]][variant]};
      const empty = p.a.reduce((value, prob) => value * (1 - prob), 1);
      const aa = p.a[0] * (1 - p.a[1]) * p.a[2];
      const a = 1 - empty - aa;
      const path = p.a.map(prob => prob > 0.5 ? 'a' : '_');
      const greedy = path.filter((symbol, i) => symbol !== '_' && (i === 0 || symbol !== path[i - 1])).join('') || '∅';
      const best = [['∅', empty], ['a', a], ['aa', aa]].sort((left, right) => right[1] - left[1])[0][0];
      return {
        title: 'CTC：路徑機率與字串機率', parameters: p,
        instructions: ['每個 frame 只有 a 與 blank（_）；各 frame 的路徑機率相乘。CTC 先合併相鄰重複，再刪除 blank；例如 a_a → aa、aaa → a。', '請合計所有 collapse 成同一字串的路徑。空字串填 ∅。'],
        table: table(['frame', 'P(a)', 'P(blank)'], p.a.map((prob, i) => [i + 1, prob, Number((1 - prob).toFixed(2))])),
        fields: [
          number('a', 'P(輸出 a)', a, '3 frames 共 8 條路徑。只有 ___ 輸出空字串，只有 a_a 輸出 aa，其餘輸出 a。'),
          number('aa', 'P(輸出 aa)', aa, 'aa 需要中間 blank 分隔，因此只有 a_a 這條路徑。'),
          output('greedy', '逐 frame argmax 後 collapse 的字串', [greedy], '先獨立選每個 frame 機率最高的 symbol，再按照 CTC 次序 collapse。'),
          output('best', '總機率最高的輸出字串', [best], '比較字串的所有路徑機率總和；不要只比較單一路徑。')
        ],
        explanation: 'Decoder 應合計對應同一字串的路徑；逐 frame argmax 的結果可能不同於最可能的字串。'
      };
    },
    'terminal-target'(variant) {
      const p = [
        {prob: 0.25, rewardEnd: 8, rewardLive: -1, next: 5, terminalEstimate: 99, gamma: 0.9, old: 2, lr: 0.2, other: 4},
        {prob: 0.4, rewardEnd: 5, rewardLive: -2, next: 6, terminalEstimate: 50, gamma: 0.8, old: 1, lr: 0.5, other: 2},
        {prob: 0.1, rewardEnd: 10, rewardLive: 0, next: 3, terminalEstimate: -20, gamma: 0.95, old: 2.5, lr: 0.4, other: 3.2}
      ][variant];
      const target = p.prob * p.rewardEnd + (1 - p.prob) * (p.rewardLive + p.gamma * p.next);
      const updated = p.old + p.lr * (target - p.old);
      return {
        title: '終止轉移與 Bellman target', parameters: p,
        instructions: [`Q(s, A) 的目前估計為 ${p.old}；γ = ${p.gamma}、learning rate = ${p.lr}。A 有下表兩種結果。請使用整個轉移分布的期望做一次更新。`, `終止狀態在資料中帶有舊估計 ${p.terminalEstimate}，但 done = true 後不再有未來回饋。Q(s, B) = ${p.other}，B 在這一步不更新。`],
        table: table(['機率', 'reward', 'done', '下一狀態 max Q'], [[p.prob, p.rewardEnd, 'true', p.terminalEstimate], [Number((1 - p.prob).toFixed(2)), p.rewardLive, 'false', p.next]]),
        fields: [
          number('target', 'A 的期望 Bellman target', target, '每列使用 r + γ(1 − done)max Q，再按機率加權。終止列只留下 reward。'),
          number('updated', '更新後 Q(s, A)', updated, 'Q_new = Q_old + learning rate × (target − Q_old)。'),
          number('value', '更新後 max(Q(s,A), Q(s,B))', Math.max(updated, p.other), '先完成 A 的更新，再與未更新的 B 比較。'),
          output('action', '更新後 greedy action（A 或 B）', [updated > p.other ? 'A' : 'B'], 'greedy 依更新後的 Q 值選動作，不能直接拿 target 與 B 比較。')
        ],
        explanation: 'done 只取消未來回饋，當步 reward 仍保留；target 與更新後 Q 是不同的數值。'
      };
    },
    'thevenin-load'(variant) {
      const p = [
        {vs: 10, r1: 1000, r2: 1000, r3: 500, load: 2000},
        {vs: 9, r1: 2000, r2: 1000, r3: 1000, load: 1000},
        {vs: 15, r1: 1000, r2: 3000, r3: 750, load: 1500}
      ][variant];
      const vth = p.vs * p.r2 / (p.r1 + p.r2);
      const rth = p.r3 + p.r1 * p.r2 / (p.r1 + p.r2);
      return {
        title: '換電阻後驗證 Thevenin 等效', parameters: p,
        instructions: [`電路：電壓源 +${p.vs} V 經 R1 接 A，R2 由 A 接地，R3 由 A 接 B；負載 RL 由 B 接地，電壓源負端接地。`, `R1 = ${p.r1} Ω、R2 = ${p.r2} Ω、R3 = ${p.r3} Ω、RL = ${p.load} Ω。Vth 與 Rth 是由 B 對地看進去的等效。最後一題允許自由調整正電阻 RL。`],
        fields: [
          number('vth', '開路電壓 Vth（V）', vth, '移除 RL 後 R3 無電流，B 與 A 同電位；使用 R1、R2 分壓。'),
          number('rth', '等效電阻 Rth（Ω）', rth, '將理想電壓源短路：R1 與 R2 並聯，再與 R3 串聯。'),
          number('loaded', '接上指定 RL 後的 V(B)（V）', vth * p.load / (rth + p.load), '用 Thevenin 的 Vth、Rth 與 RL 做串聯分壓。'),
          number('power', '可達到的最大負載功率（mW）', 1000 * vth ** 2 / (4 * rth), '最大功率發生在 RL = Rth；Vth²/(4Rth) 是 W，請換成 mW。')
        ],
        explanation: '同一個 Vth、Rth 應能預測不同 RL 的結果。最大功率的負載由等效電阻決定。'
      };
    },
    'paired-experiment'(variant) {
      const p = [
        {rows: [[11, 0.93, 0.91, 0.61, 0.78], [22, 0.92, 0.89, 0.58, 0.76], [33, 0.94, 0.9, 0.63, 0.75], [44, 0.91, 0.9, 0.6, 0.79]], minimum: 0.1, iidLimit: 0.03},
        {rows: [[11, 0.94, 0.86, 0.66, 0.78], [22, 0.92, 0.88, 0.67, 0.76], [33, 0.93, 0.87, 0.65, 0.77], [44, 0.95, 0.89, 0.68, 0.8]], minimum: 0.1, iidLimit: 0.04},
        {rows: [[11, 0.91, 0.9, 0.7, 0.77], [22, 0.94, 0.92, 0.65, 0.79], [33, 0.93, 0.9, 0.68, 0.76], [44, 0.92, 0.91, 0.66, 0.78]], minimum: 0.08, iidLimit: 0.03}
      ][variant];
      const gains = p.rows.map(row => row[4] - row[3]);
      const cost = average(p.rows.map(row => row[1] - row[2]));
      const deploy = Math.min(...gains) + 1e-12 >= p.minimum && cost <= p.iidLimit + 1e-12 ? 'stable' : 'all';
      return {
        title: '配對實驗與事前部署規則', parameters: p,
        instructions: ['all 使用全部特徵，stable 移除可疑捷徑；兩者使用相同的 4 個 seeds，表中均為 accuracy（越高越好）。每列是一個配對實驗單位。', `事前規則：每個 seed 的 shift 改善皆 ≥ ${p.minimum}，且平均 IID 損失 ≤ ${p.iidLimit}，才部署 stable；其餘選 all。改善 = stable − all；IID 損失 = all − stable。`],
        table: table(['seed', 'all IID', 'stable IID', 'all shift', 'stable shift'], p.rows),
        fields: [
          number('gain', '平均 paired shift 改善', average(gains), '每個 seed 先算 stable shift − all shift，再對 4 個差值平均。'),
          number('worst', '最差 seed 的 shift 改善', Math.min(...gains), '找 4 個配對差值的最小值；不要用兩欄各自的最小值相減。'),
          number('cost', '平均 IID 損失', cost, '逐 seed 算 all IID − stable IID；這裡的正值是代價。'),
          output('deploy', '依事前規則部署哪個模型（stable 或 all）', [deploy], '規則要求每個 seed 的 shift 改善達標，並同時符合平均 IID 損失上限。')
        ],
        explanation: '事前規則把可接受的取捨寫成可檢查條件。配對 bootstrap 應一起抽同一 seed 的兩個模型結果。'
      };
    }
  };

  function variantIndex(value) {
    return Number.isInteger(value) && value >= 0 && value < VARIANTS ? value : 0;
  }

  function scenario(challenge, variant = 0) {
    const factory = generators[challenge && (challenge.objectiveCheck || keys[challenge.id])];
    return factory ? {variant: variantIndex(variant), ...factory(variantIndex(variant))} : null;
  }

  function normalized(value) {
    return String(value == null ? '' : value).normalize('NFKC').trim().replace(/[−–]/g, '-');
  }

  function numeric(value) {
    const parts = normalized(value).replace(/,/g, '').split('/').map(part => part.trim());
    if (parts.length > 2 || parts.some(part => !/^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?$/i.test(part))) return null;
    const result = parts.length === 2 ? Number(parts[0]) / Number(parts[1]) : Number(parts[0]);
    return Number.isFinite(result) ? result : null;
  }

  function integerText(value) {
    const text = normalized(value).replace(/,/g, '');
    return /^[+-]?\d+$/.test(text) ? BigInt(text).toString() : null;
  }

  function grade(challenge, values = {}, variant = 0) {
    const task = scenario(challenge, variant);
    if (!task) return null;
    const results = task.fields.map(field => {
      const raw = values[field.id] == null ? '' : String(values[field.id]);
      let correct;
      if (field.kind === 'integer') correct = integerText(raw) === field.answer;
      else if (field.kind === 'text') {
        const text = normalized(raw).replace(/^['"`](.*)['"`]$/, '$1');
        correct = field.answer.some(answer => answer.toLowerCase() === text.toLowerCase());
      } else {
        const value = numeric(raw);
        correct = value !== null && Math.abs(value - field.answer) <= field.tolerance;
      }
      return {id: field.id, label: field.label, correct, hint: field.hint};
    });
    const count = results.filter(result => result.correct).length;
    return {variant: task.variant, count, total: results.length, passed: count === results.length, results};
  }

  function current(record = {}) {
    const saved = record.transferCheck || {};
    const variant = variantIndex(saved.variant);
    return {saved, variant, run: (saved.cases || {})[variant] || {values: {}, checked: false, attempts: 0, results: {}}};
  }

  function passedCount(record = {}) {
    return Object.entries(record.transferCheck?.cases || {}).filter(([key, run]) => Number(key) >= 0 && Number(key) < VARIANTS && run?.checked && Object.keys(run.results || {}).length === 4 && Object.values(run.results).every(Boolean)).length;
  }

  function summary(challenge, record = {}) {
    if (!scenario(challenge)) return '';
    return `客觀驗證 ${passedCount(record)}/${VARIANTS} 組`;
  }

  function feedback(challenge, record) {
    const {variant, run} = current(record);
    if (!run.checked) return `<p>${run.attempts ? '答案已變更，請重新核對。' : '填寫後核對本組答案。'}</p>`;
    const result = grade(challenge, run.values, variant);
    if (result.passed) {
      const first = run.firstPassAttempt || run.attempts;
      return `<p class="challenge-transfer-success">本組 ${result.count}/${result.total} 正確；首次在第 ${first} 次核對通過。</p><p>${esc(scenario(challenge, variant).explanation)}</p>`;
    }
    return `<p>本組 ${result.count}/${result.total} 正確。請修正以下欄位：</p><ul>${result.results.filter(item => !item.correct).map(item => `<li><strong>${esc(item.label)}</strong>：${esc(item.hint)}</li>`).join('')}</ul>`;
  }

  function render(challenge, record = {}) {
    const {variant, run} = current(record);
    const task = scenario(challenge, variant);
    if (!task) return '';
    const result = run.checked ? grade(challenge, run.values, variant) : null;
    const grid = task.table ? `<div class="challenge-transfer-table"><table><thead><tr>${task.table.columns.map(value => `<th scope="col">${esc(value)}</th>`).join('')}</tr></thead><tbody>${task.table.rows.map(row => `<tr>${row.map(value => `<td>${esc(value)}</td>`).join('')}</tr>`).join('')}</tbody></table></div>` : '';
    return `<section class="challenge-transfer" data-transfer-check data-transfer-variant="${variant}">
      <div class="challenge-transfer-heading"><h3>換題驗證 <span>${variant + 1}/${VARIANTS}</span></h3><button type="button" class="button button-small" data-transfer-next>換一組</button></div>
      <h4>${esc(task.title)}</h4>${task.instructions.map(text => `<p>${esc(text)}</p>`).join('')}${grid}
      <p class="challenge-transfer-format">小數可取 4 位或填分數；整數欄位請填完整整數。</p>
      <div class="challenge-transfer-fields">${task.fields.map((field, index) => {
        const id = `transfer-${challenge.id}-${field.id}`;
        return `<label for="${esc(id)}"><span>${esc(field.label)}</span><input id="${esc(id)}" type="text" inputmode="${field.kind === 'text' ? 'text' : 'decimal'}" autocomplete="off" spellcheck="false" data-transfer-input="${esc(field.id)}" aria-invalid="${result && !result.results[index].correct ? 'true' : 'false'}" value="${esc((run.values || {})[field.id] || '')}"></label>`;
      }).join('')}</div>
      <div class="challenge-transfer-actions"><button type="button" class="button button-primary" data-transfer-verify>核對答案</button><span data-transfer-summary>${esc(summary(challenge, record))}</span></div>
      <div class="challenge-transfer-feedback" data-transfer-feedback role="status" aria-live="polite">${feedback(challenge, record)}</div>
    </section>`;
  }

  function save(challenge, record = {}, container, verify = false) {
    if (!container) return record;
    const section = container.querySelector('[data-transfer-check]');
    if (!section) return record;
    const saved = record.transferCheck || {};
    const variant = variantIndex(Number(section.dataset.transferVariant));
    const run = (saved.cases || {})[variant] || {values: {}, checked: false, attempts: 0, results: {}};
    const task = scenario(challenge, variant);
    if (!task) return record;
    const values = {};
    for (const input of section.querySelectorAll('[data-transfer-input]')) {
      const id = input.dataset.transferInput, savedValue = String(run.values?.[id] ?? '');
      const displayedValue = typeof input.defaultValue === 'string' ? input.defaultValue : savedValue;
      values[id] = input.value === displayedValue ? savedValue : input.value;
      input.value = values[id];
      input.defaultValue = values[id];
    }
    const changedFields = task.fields.filter(field => (values[field.id] || '') !== ((run.values || {})[field.id] || ''));
    const changed = changedFields.length > 0;
    const updated = {...run, values, checked: verify || (!changed && !!run.checked), attempts: (run.attempts || 0) + (verify ? 1 : 0)};
    if (changed || verify) {
      updated.at = record.at || new Date().toISOString();
      updated.valueUpdated = Object.fromEntries(task.fields.map(field => [field.id,
        run.valueUpdated?.[field.id] ?? ((run.values?.[field.id] || '') !== '' || run.attempts ? run.at || '' : '')]));
      for (const field of changedFields) updated.valueUpdated[field.id] = updated.at;
    }
    if (verify) {
      const result = grade(challenge, values, variant);
      updated.results = Object.fromEntries(result.results.map(item => [item.id, item.correct]));
      if (result.passed && !updated.firstPassAttempt) updated.firstPassAttempt = updated.attempts;
    } else if (changed) updated.results = {};
    const nextRecord = {...record, transferCheck: {...saved, variant, cases: {...saved.cases, [variant]: updated}}};
    const status = section.querySelector('[data-transfer-feedback]');
    if (status) status.innerHTML = feedback(challenge, nextRecord);
    const count = section.querySelector('[data-transfer-summary]');
    if (count) count.textContent = summary(challenge, nextRecord);
    const result = updated.checked ? grade(challenge, values, variant) : null;
    for (const input of section.querySelectorAll('[data-transfer-input]')) {
      const field = result?.results.find(item => item.id === input.dataset.transferInput);
      input.setAttribute('aria-invalid', field && !field.correct ? 'true' : 'false');
    }
    return nextRecord;
  }

  function next(challenge, record = {}) {
    if (!scenario(challenge)) return record;
    const {saved, variant} = current(record);
    return {...record, transferCheck: {...saved, variant: (variant + 1) % VARIANTS, cases: {...saved.cases}}};
  }

  return {VARIANTS, scenario, grade, render, save, next, summary, passedCount};
});
