(() => {
  'use strict';
  const moduleSource = document.currentScript && document.currentScript.src;
  const release = (moduleSource && new URL(moduleSource).searchParams.get('v')) || 'study-v2';
  const normalize = value => String(value || '').normalize('NFKC').toLowerCase().replace(/\s+/g, ' ').trim();
  const metadata = new Map((window.LESSONS || []).map(lesson => [lesson.id, lesson]));
  const metadataText = new Map([...metadata].map(([id, lesson]) => [id, normalize([lesson.title, lesson.summary, ...(lesson.keywords || [])].join(' '))]));
  const loading = new Map();
  const textCache = new Map();
  const textLoads = new Map();
  const postingCache = new Map();
  const termCache = new Map();
  const termLoads = new Map();
  const sessions = new Map();
  let index;
  let availableTermShards;
  let lessonPositions;
  let overviewDocuments;
  let indexPromise;
  window.LECTURE_SEARCH_TEXT = window.LECTURE_SEARCH_TEXT || Object.create(null);
  window.LECTURE_SEARCH_TERMS = window.LECTURE_SEARCH_TERMS || Object.create(null);

  function script(path) {
    if (!loading.has(path)) {
      loading.set(path, new Promise((resolve, reject) => {
        const element = document.createElement('script');
        element.src = path + '?v=' + encodeURIComponent(release);
        element.onload = () => { element.remove(); resolve(); };
        element.onerror = () => { element.remove(); reject(new Error('搜尋資料載入失敗')); };
        document.head.appendChild(element);
      }).finally(() => loading.delete(path)));
    }
    return loading.get(path);
  }
  async function unpack(encoded) {
    const binary = atob(encoded);
    const bytes = new Uint8Array(binary.length);
    for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
    return JSON.parse(await new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'))).text());
  }
  async function ensureIndex() {
    if (index) return index;
    if (!indexPromise) indexPromise = (async () => {
      await script('data/search-index.js');
      index = await unpack(window.LECTURE_SEARCH_INDEX);
      availableTermShards = new Set(index.shards);
      lessonPositions = new Map(index.lessons.map((id, position) => [id, position]));
      overviewDocuments = index.documents.map((row, id) => row[1] === '' ? id : -1).filter(id => id >= 0);
      delete window.LECTURE_SEARCH_INDEX;
      return index;
    })().catch(error => { indexPromise = null; throw error; });
    return indexPromise;
  }
  async function lessonText(id) {
    const grouped = Boolean(index.textGroupSize);
    const key = grouped ? 'pack-' + String(Math.floor(lessonPositions.get(id) / index.textGroupSize)).padStart(3, '0') : id;
    if (textCache.has(key)) {
      const value = textCache.get(key);
      textCache.delete(key); textCache.set(key, value);
      return grouped ? value[id] : value;
    }
    if (!textLoads.has(key)) textLoads.set(key, (async () => {
      await script('data/search-text/' + encodeURIComponent(key) + '.js');
      const value = await unpack(window.LECTURE_SEARCH_TEXT[key]);
      delete window.LECTURE_SEARCH_TEXT[key];
      textCache.set(key, value);
      while (textCache.size > (grouped ? 8 : 40)) textCache.delete(textCache.keys().next().value);
      return value;
    })().finally(() => textLoads.delete(key)));
    const value = await textLoads.get(key);
    return grouped ? value[id] : value;
  }

  function termShard(term) {
    const first = term[0];
    if (/[a-z_]/.test(first)) return 'latin-' + first;
    if (/[0-9]/.test(first)) return 'number-' + term.slice(0, 2);
    return 'unicode-' + Math.floor(term.charCodeAt(0) / 256).toString(16);
  }
  async function termGroup(name) {
    if (termCache.has(name)) {
      const value = termCache.get(name);
      termCache.delete(name); termCache.set(name, value);
      return value;
    }
    if (!termLoads.has(name)) termLoads.set(name, (async () => {
      await script('data/search-terms/' + name + '.js');
      const terms = await unpack(window.LECTURE_SEARCH_TERMS[name]);
      delete window.LECTURE_SEARCH_TERMS[name];
      const value = {terms, vocabulary: name.startsWith('latin-') ? Object.keys(terms) : []};
      termCache.set(name, value);
      while (termCache.size > 24) termCache.delete(termCache.keys().next().value);
      return value;
    })().finally(() => termLoads.delete(name)));
    return termLoads.get(name);
  }
  async function queryGroups(queryTokens) {
    const names = [...new Set(queryTokens.filter(term => !postingCache.has(term)).map(termShard))]
      .filter(name => availableTermShards.has(name));
    const groups = new Map();
    for (let i = 0; i < names.length; i += 6) {
      await Promise.all(names.slice(i, i + 6).map(async name => groups.set(name, await termGroup(name))));
    }
    return groups;
  }

  function tokens(query) {
    const result = new Set(query.match(/[a-z0-9_]+|[α-ω∇∂∑∏∫∞]/g) || []);
    for (const run of query.match(/[\u3400-\u9fff]+/g) || []) {
      if (run.length === 1) result.add(run);
      for (let i = 0; i < run.length - 1; i++) result.add(run.slice(i, i + 2));
    }
    return [...result];
  }
  function decode(value) {
    let current = 0;
    return value.split('.').map(part => current += parseInt(part, 36));
  }
  function posting(term, groups) {
    if (postingCache.has(term)) return postingCache.get(term);
    const {terms, vocabulary} = groups.get(termShard(term)) || {terms: {}, vocabulary: []};
    const exact = Object.hasOwn(terms, term) ? terms[term] : undefined;
    let result = exact === undefined ? [] : decode(exact);
    if (/^[a-z_][a-z0-9_]{2,}$/.test(term)) {
      let low = 0, high = vocabulary.length;
      while (low < high) {
        const middle = Math.floor((low + high) / 2);
        if (vocabulary[middle] < term) low = middle + 1;
        else high = middle;
      }
      const matches = new Set(result);
      for (let i = low; i < vocabulary.length && vocabulary[i].startsWith(term); i++) {
        if (vocabulary[i] !== term) for (const id of decode(terms[vocabulary[i]])) matches.add(id);
      }
      result = [...matches].sort((a, b) => a - b);
    }
    postingCache.set(term, result);
    if (postingCache.size > 200) postingCache.delete(postingCache.keys().next().value);
    return result;
  }
  function intersection(left, right) {
    const values = [];
    let i = 0, j = 0;
    while (i < left.length && j < right.length) {
      if (left[i] === right[j]) { values.push(left[i]); i++; j++; }
      else if (left[i] < right[j]) i++;
      else j++;
    }
    return values;
  }
  function snippetProse(text) {
    const symbols = {alpha:'α', beta:'β', gamma:'γ', delta:'δ', epsilon:'ε', theta:'θ', lambda:'λ', mu:'μ', pi:'π', sigma:'σ', tau:'τ', phi:'φ', omega:'ω', infty:'∞', times:'×', cdot:'·', approx:'≈', neq:'≠', le:'≤', leq:'≤', ge:'≥', geq:'≥', to:'→', ldots:'…', dots:'…', top:'ᵀ', partial:'∂', nabla:'∇', mid:'|', sim:'∼', log:'log', exp:'exp', tanh:'tanh', sin:'sin', cos:'cos'};
    return String(text || '')
      // Remove complete display blocks before selecting the excerpt. The full
      // equation remains in the indexed section and at the linked destination.
      .replace(/\\+\[[\s\S]*?\\+\]|\$\$[\s\S]*?\$\$/g, ' … ')
      .replace(/\\+\(([\s\S]*?)\\+\)/g, (_, expression) => {
        let plain = expression.replace(/\\+/g, '\\').trim();
        if (/\\(?:begin|frac|sum|prod|int)\b/.test(plain)) return '公式';
        plain = plain.replace(/\\(?:mathrm|mathbf|mathsf|operatorname|text)\{([^{}]*)\}/g, '$1')
          .replace(/\\(hat|bar|tilde)\s*(?:\{([a-zA-Z])\}|([a-zA-Z]))/g, (_, accent, grouped, letter) => (grouped || letter) + {hat:'\u0302',bar:'\u0304',tilde:'\u0303'}[accent])
          .replace(/\\sqrt\s*(?:\{([^{}]+)\}|([a-zA-Z0-9]))/g, (_, grouped, atom) => '√(' + (grouped || atom) + ')')
          .replace(/\\(?:left|right)\b/g, '')
          .replace(/\\([a-zA-Z]+)/g, (command, name) => symbols[name] || command)
          .replace(/([_^])\{([^{}]+)\}/g, '$1($2)')
          .replace(/\\[,;! ]/g, ' ');
        return /\\/.test(plain) ? '公式' : plain.replace(/[{}]/g, '');
      })
      .replace(/\s+/g, ' ').trim();
  }
  function snippets(text, pieces) {
    text = snippetProse(text);
    if (!/[\p{L}\p{N}]/u.test(text)) return '';
    const normalized = normalize(text);
    let at = pieces.reduce((best, part) => {
      const found = normalized.indexOf(part);
      return found < 0 ? best : Math.min(best, found);
    }, Infinity);
    if (!Number.isFinite(at)) at = 0;
    // NFKC can expand one original character (for example ﬃ) into several.
    // Locate the original character with prefix lengths before slicing it.
    let low = 0, high = text.length;
    while (low < high) {
      const middle = Math.floor((low + high) / 2);
      if (normalize(text.slice(0, middle)).length > at) high = middle;
      else low = middle + 1;
    }
    const originalAt = Math.max(0, low - 1);
    const start = Math.max(0, originalAt - 55);
    const end = Math.min(text.length, start + 220);
    return (start ? '…' : '') + text.slice(start, end).trim() + (end < text.length ? '…' : '');
  }
  // Prefer the concept named by a heading, then its applications and mentions.
  // Hyphenated English concept names and their space-separated form are equivalent.
  const conceptText = value => normalize(value).replace(/[-‐‑‒–—]+/g, ' ').replace(/\s+/g, ' ');
  function headingScore(value, query, pieces) {
    const text = conceptText(value), phrase = conceptText(query);
    const lead = text.split(/[：:]/, 1)[0];
    let score = pieces.reduce((sum, part) => sum + (normalize(value).includes(part) ? 12 : 0), 0);
    if (text === phrase) score += 90;
    else if (text.includes(phrase)) score += 45 * phrase.length / text.length;
    if (lead.includes(phrase)) score += 60 * phrase.length / lead.length;
    if (lead.includes(phrase) && /\b(?:19|20)\d{2}\b/.test(lead) && !/\b(?:19|20)\d{2}\b/.test(phrase)) score -= 8;
    return score;
  }
  function overviewScore(lesson, query, pieces) {
    const title = normalize(lesson.title);
    const alias = (lesson.keywords || []).some(keyword => conceptText(keyword) === conceptText(query));
    const titleMatches = pieces.every(part => title.includes(part));
    return headingScore(lesson.title, query, pieces) + (titleMatches ? 120 : alias ? 45 : 0)
      + (titleMatches && lesson.level === '入門' && pieces.length <= 2 ? 8 : 0);
  }
  function preview(query, options = {}) {
    const normalized = normalize(query);
    const pieces = normalized.split(' ').filter(Boolean);
    if (!pieces.length || (options.type && options.type !== 'all' && options.type !== 'text')) return [];
    return [...metadata.values()].filter(lesson => pieces.every(part => metadataText.get(lesson.id).includes(part)))
      .map(lesson => ({lessonId: lesson.id, sectionId: '', title: lesson.title, sectionTitle: '',
        snippet: snippets(lesson.summary || '', pieces), type: 'text', score: overviewScore(lesson, normalized, pieces)}))
      .sort((a, b) => b.score - a.score).slice(0, options.limit || 8);
  }
  function makeSession(normalized, type, pieces, queryTokens, groups) {
    const lists = queryTokens.map(term => posting(term, groups)).sort((a, b) => a.length - b.length);
    let ids = lists.length ? lists[0] : index.documents.map((_, i) => i);
    for (let i = 1; i < lists.length && ids.length; i++) ids = intersection(ids, lists[i]);
    // Metadata preview also matches inside compound names such as FlashAttention.
    // Include those overview documents so the full index retains the same matches.
    const overviewIds = overviewDocuments.filter(id => {
      const text = metadataText.get(index.lessons[index.documents[id][0]]) || '';
      return pieces.every(part => text.includes(part));
    });
    ids = [...new Set([...ids, ...overviewIds])];
    const bit = {text: 1, formula: 2, code: 4, source: 8}[type];
    const candidates = ids.map(id => {
      const [lessonIndex, sectionId, sectionTitle, flags, length] = index.documents[id];
      const lessonId = index.lessons[lessonIndex];
      const lesson = metadata.get(lessonId) || {title: lessonId};
      const score = sectionId === '' ? overviewScore(lesson, normalized, pieces)
        : headingScore(sectionTitle, normalized, pieces) + headingScore(lesson.title, normalized, pieces) / 4
          - Math.min(length, 16000) / 16000;
      return {id, lessonId, lesson, sectionId, sectionTitle, flags, score};
    }).filter(item => !bit || (item.flags & bit)).sort((a, b) => b.score - a.score || a.id - b.id);
    return {normalized, type, pieces, candidates, results: [], scanned: 0, pending: Promise.resolve()};
  }
  async function fillSession(session, wanted) {
    const {candidates, results, pieces, type} = session;
    // Process bounded batches so a broad query does not download every lesson.
    while (session.scanned < candidates.length && results.length < wanted) {
      const batch = candidates.slice(session.scanned, session.scanned + Math.min(24, wanted - results.length + 5));
      const texts = new Map();
      const lessonIds = [...new Set(batch.filter(item => item.sectionId !== '').map(item => item.lessonId))];
      for (let i = 0; i < lessonIds.length; i += 6) {
        await Promise.all(lessonIds.slice(i, i + 6).map(async id => texts.set(id, await lessonText(id))));
      }
      for (const item of batch) {
        const text = item.sectionId === '' ? (item.lesson.summary || '') : (texts.get(item.lessonId)[item.sectionId] || '');
        const searchable = normalize((item.sectionId === ''
          ? [item.lesson.title, ...(item.lesson.keywords || []), text]
          : [item.sectionTitle, text]).join(' '));
        if (!pieces.every(part => searchable.includes(part))) continue;
        const kind = type !== 'all' ? type : (item.flags & 8 ? 'source' : item.flags & 4 ? 'code' : item.flags & 2 ? 'formula' : 'text');
        results.push({lessonId: item.lessonId, sectionId: item.flags & 8 ? 'sources' : item.sectionId, title: item.lesson.title,
          sectionTitle: item.sectionTitle, snippet: snippets(text, pieces) || snippets(item.lesson.summary || item.sectionTitle, pieces), type: kind, score: item.score,
          anchorId: item.flags & 8 ? 'lesson-sources' : item.sectionId ? 'section-' + item.sectionId : ''});
      }
      session.scanned += batch.length;
    }
  }
  async function search(query, options = {}) {
    const normalized = normalize(query);
    const pieces = normalized.split(' ').filter(Boolean);
    const queryTokens = tokens(normalized);
    const offset = Math.max(0, Math.floor(Number(options.offset) || 0));
    const limit = Math.max(1, Math.min(200, Math.floor(Number(options.limit) || 40)));
    if (!pieces.length || !queryTokens.length) return {results: [], hasMore: false, nextOffset: offset, candidateCount: 0};
    await ensureIndex();
    const type = options.type || 'all';
    const key = JSON.stringify([normalized, type]);
    let session = sessions.get(key);
    if (!session) {
      const groups = await queryGroups(queryTokens);
      session = sessions.get(key) || makeSession(normalized, type, pieces, queryTokens, groups);
    }
    sessions.delete(key); sessions.set(key, session);
    while (sessions.size > 6) sessions.delete(sessions.keys().next().value);
    // Serialize the same query's requests so parallel pagination never repeats a batch.
    const work = session.pending.then(() => fillSession(session, offset + limit + 1));
    session.pending = work.catch(() => {});
    await work;
    const results = session.results.slice(offset, offset + limit);
    return {results, hasMore: session.results.length > offset + limit,
      nextOffset: offset + results.length, candidateCount: session.candidates.length};
  }
  window.LectureSearch = {search, preview, ensureIndex};
})();
