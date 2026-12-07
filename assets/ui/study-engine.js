(function (root, factory) {
  const api = factory();
  if (typeof module === 'object' && module.exports) module.exports = api;
  if (root) root.StudyEngine = api;
})(typeof window === 'object' ? window : globalThis, function () {
  'use strict';

  const object = value => value && typeof value === 'object' && !Array.isArray(value);
  const own = (value, key) => Object.prototype.hasOwnProperty.call(value, key);
  const clone = value => JSON.parse(JSON.stringify(value));
  const intervals = [1, 3, 7, 14, 30, 60];
  const mapFields = ['completed', 'notes', 'positions', 'attempts', 'units', 'sectionNotes',
    'bookmarks', 'highlights', 'sectionLabels', 'noteVersions', 'sectionNoteVersions', 'challenges', 'completionUpdated', 'noteUpdated', 'sectionNoteUpdated', 'positionUpdated'];

  function normalize(value) {
    const state = object(value) ? value : {};
    for (const field of mapFields) if (!object(state[field])) state[field] = {};
    for (const record of Object.values(state.challenges)) stampChallenge(record);
    if (!Array.isArray(state.noteConflicts)) state.noteConflicts = [];
    if (!object(state.preferences)) state.preferences = {};
    if (![15, 30, 60].includes(Number(state.preferences.minutes))) state.preferences.minutes = 30;
    if (typeof state.preferences.route !== 'string') state.preferences.route = '';
    if (typeof state.lastLesson !== 'string') state.lastLesson = '';
    if (typeof state.lastRoute !== 'string') state.lastRoute = '';
    if (typeof state.lastUnit !== 'string') state.lastUnit = '';
    state.version = 2;
    return state;
  }

  function timestamp(value = Date.now()) {
    const date = value instanceof Date ? value : new Date(value);
    if (!Number.isFinite(date.getTime())) throw new Error('日期無效。');
    return date.toISOString();
  }

  function day(value = Date.now()) {
    if (typeof value === 'string' && /^\d{4}-\d{2}-\d{2}$/.test(value)) return value;
    const date = value instanceof Date ? value : new Date(value);
    if (!Number.isFinite(date.getTime())) throw new Error('日期無效。');
    return [date.getFullYear(), String(date.getMonth() + 1).padStart(2, '0'),
      String(date.getDate()).padStart(2, '0')].join('-');
  }

  function addDays(value, amount) {
    const date = new Date(day(value) + 'T12:00:00Z');
    date.setUTCDate(date.getUTCDate() + amount);
    return date.toISOString().slice(0, 10);
  }

  const sectionKey = (lessonId, sectionId) => `${lessonId}::${sectionId}`;
  function quizKey(lessonId, exercise) {
    return `${lessonId}::${exercise.id ? `id:${exercise.id}` :
      `question:${exercise.section_id || exercise.section || ''}:${exercise.question || ''}`}`;
  }

  function schedule(history) {
    const sessions = new Map();
    for (const attempt of history) {
      const date = attempt.day || day(attempt.at);
      if (!sessions.has(date)) sessions.set(date, []);
      sessions.get(date).push(attempt);
    }
    let streak = 0, interval = 0, due = '', firstAttemptCorrect = false;
    for (const [date, attempts] of [...sessions].sort((a, b) => a[0].localeCompare(b[0]))) {
      attempts.sort((a, b) => a.at.localeCompare(b.at));
      firstAttemptCorrect = attempts[0].correct === true;
      // Extra practice before the due date does not turn one recall into several reviews.
      const scheduled = !due || date >= due;
      if (attempts.some(item => item.correct !== true)) {
        streak = 0;
        interval = 1;
        due = addDays(date, 1);
      } else if (scheduled) {
        streak += 1;
        interval = intervals[Math.min(streak - 1, intervals.length - 1)];
        due = addDays(date, interval);
      }
    }
    return {streak, interval, due, firstAttemptCorrect};
  }

  function recordAnswer(rawState, lesson, exercise, selected, now = Date.now()) {
    const state = normalize(rawState);
    const choice = Number(selected);
    if (!Number.isInteger(choice) || choice < 0 || choice >= (exercise.options || []).length)
      throw new Error('請先選擇答案。');
    const key = quizKey(lesson.id, exercise);
    const previous = state.attempts[key];
    const history = Array.isArray(previous?.history) ? previous.history.slice() : [];
    const at = timestamp(now), date = day(now);
    const correct = choice === Number(exercise.answer);
    history.push({at, day: date, selected: choice, correct});
    const result = {
      key, lessonId: lesson.id, exerciseId: exercise.id || '', question: exercise.question,
      sectionId: exercise.section_id || exercise.section || '',
      exerciseIndex: (lesson.exercises || []).indexOf(exercise),
      selected: choice, correct, lastAnsweredAt: at, history, ...schedule(history)
    };
    state.attempts[key] = result;
    return result;
  }

  function dueReviews(rawState, lessons = [], now = Date.now()) {
    const state = normalize(rawState), today = day(now);
    const byId = new Map(lessons.map(lesson => [lesson.id, lesson]));
    return Object.entries(state.attempts).filter(([, record]) => record.due && record.due <= today)
      .filter(([, record]) => !lessons.length || byId.has(record.lessonId))
      .map(([key, record]) => {
        const lesson = byId.get(record.lessonId);
        const exercise = lesson?.exercises?.find(item => quizKey(lesson.id, item) === key);
        return {...record, key, exercise, title: record.question || lesson?.title || record.lessonId};
      }).sort((a, b) => a.due.localeCompare(b.due) || Number(a.correct) - Number(b.correct)
        || a.lastAnsweredAt.localeCompare(b.lastAnsweredAt));
  }

  function lessonMastery(rawState, lesson, now = Date.now()) {
    const state = normalize(rawState);
    const records = (lesson.exercises || []).length
      ? lesson.exercises.map(exercise => state.attempts[quizKey(lesson.id, exercise)]).filter(Boolean)
      : Object.values(state.attempts).filter(record => record.lessonId === lesson.id);
    return {total: lesson.exercises?.length ?? lesson.exerciseCount ?? records.length,
      answered: records.length, correct: records.filter(record => record.correct).length,
      mastered: records.filter(record => record.correct && record.streak >= 2).length,
      due: records.filter(record => record.due <= day(now)).length};
  }

  function unitsFor(lesson, targetMinutes = 25) {
    const supplied = lesson.studyUnits || lesson.units;
    if (Array.isArray(supplied) && supplied.length) return supplied.map(unit => ({...unit,
      sectionIds: unit.sectionIds || [], exerciseIndices: unit.exerciseIndices || [],
      exerciseKeys: unit.exerciseKeys || (unit.exerciseIndices || []).map(index =>
        lesson.exercises?.[index] ? quizKey(lesson.id, lesson.exercises[index]) : null).filter(Boolean),
      objective: unit.objective || (unit.objectives || []).join('；') || unit.title}));
    if (!lesson.sections?.length) return lesson.firstUnit ? [{...lesson.firstUnit,
      exerciseIndices: lesson.firstUnit.exerciseIndices || [],
      objective: (lesson.firstUnit.objectives || []).join('；') || lesson.firstUnit.title}] : [];
    const count = Math.max(1, Math.ceil((Number(lesson.minutes) || lesson.sections.length * 4) / targetMinutes));
    const size = Math.max(1, Math.ceil(lesson.sections.length / count));
    const result = [];
    for (let index = 0; index < lesson.sections.length; index += size) {
      const sections = lesson.sections.slice(index, index + size);
      const sectionIds = sections.map(section => section.id);
      const exerciseIndices = (lesson.exercises || []).map((exercise, i) =>
        sectionIds.includes(exercise.section_id || exercise.section) ? i : -1).filter(i => i >= 0);
      const minutes = Math.max(1, Math.round((Number(lesson.minutes) || lesson.sections.length * 4)
        * sections.length / lesson.sections.length));
      result.push({id: sections[0].id, title: sections[0].title, sectionIds, exerciseIndices,
        exerciseKeys: exerciseIndices.map(i => quizKey(lesson.id, lesson.exercises[i])), minutes,
        objectives: sections.map(section => section.title), objective: sections.map(section => section.title).join('；')});
    }
    return result;
  }

  function completeUnit(rawState, lessonId, unitId, now = Date.now(), completed = true) {
    const state = normalize(rawState);
    if (!object(state.units[lessonId])) state.units[lessonId] = {};
    state.units[lessonId][unitId] = {completed: Boolean(completed), at: timestamp(now)};
    return state.units[lessonId][unitId];
  }

  const unitDone = (state, lessonId, unitId) => state.units[lessonId]?.[unitId] === true
    || state.units[lessonId]?.[unitId]?.completed === true;

  function lessonRead(state, lesson) {
    if (state.completed[lesson.id]) return true;
    const units = unitsFor(lesson);
    const count = lesson.unitCount || units.length;
    return Boolean(count && Object.values(state.units[lesson.id] || {}).filter(value =>
      value === true || value?.completed === true).length >= count);
  }

  function prerequisiteOrder(lessons, ids) {
    const byId = new Map(lessons.map(lesson => [lesson.id, lesson]));
    const active = new Set(), visited = new Set(), ordered = [], cycles = [];
    function visit(id, path) {
      if (!byId.has(id)) return;
      if (active.has(id)) { cycles.push([...path.slice(path.indexOf(id)), id]); return; }
      if (visited.has(id)) return;
      active.add(id);
      for (const parent of byId.get(id).prerequisites || []) visit(parent, [...path, id]);
      active.delete(id); visited.add(id); ordered.push(id);
    }
    ids.forEach(id => visit(id, []));
    return {ids: ordered, cycles};
  }

  function dailyPlan(rawState, lessons, routeIds = [], options = {}) {
    const state = normalize(rawState);
    const now = options.now ?? Date.now();
    const budget = Math.max(5, Number(options.minutes || state.preferences.minutes) || 30);
    const tasks = [], byId = new Map(lessons.map(lesson => [lesson.id, lesson]));
    let used = 0;
    for (const review of dueReviews(state, lessons, now)) {
      if (used + 3 > budget) break;
      tasks.push({kind: 'review', lessonId: review.lessonId, key: review.key,
        exerciseIndex: review.exerciseIndex, question: review.question, sectionId: review.sectionId,
        title: review.title, minutes: 3, due: review.due});
      used += 3;
    }
    let ids = routeIds.length ? routeIds : lessons.filter(lesson => lesson.status !== 'draft').map(lesson => lesson.id);
    const ordered = prerequisiteOrder(lessons, ids);
    function addUnit(lesson,unit) {
      const remaining=budget-used;
      if(remaining<5)return false;
      const duration=unit?.minutes||Math.min(25,Number(lesson.minutes)||25);
      const minutes=Math.min(duration,remaining);
      tasks.push({kind:'study',lessonId:lesson.id,unitId:unit?.id||null,
        title:unit?.title||lesson.title,minutes,fullMinutes:duration,partial:minutes<duration,
        sectionId:unit?.sectionIds?.[0]||'',objective:unit?.objective||'',needsLesson:!unit});
      used+=minutes;return true;
    }
    for(const id of ordered.ids) {
      if(budget-used<5)break;
      const lesson=byId.get(id);
      if(lessonRead(state,lesson))continue;
      const units=unitsFor(lesson);
      for(const unit of units) {
        if(!unitDone(state,id,unit.id)&&!addUnit(lesson,unit))break;
      }
      if(budget-used<5)break;
      if(!lesson.sections?.length&&(lesson.unitCount||1)>units.length) {
        addUnit(lesson,null);break;
      }
      if(!units.length) {addUnit(lesson,null);break;}
    }
    return {tasks, minutes: used, budget, dueCount: dueReviews(state, lessons, now).length,
      cycles: ordered.cycles, date: day(now)};
  }

  function setLessonComplete(rawState, lessonId, completed, now = Date.now()) {
    const state = normalize(rawState);
    state.completed[lessonId] = Boolean(completed);
    state.completionUpdated[lessonId] = timestamp(now);
    return state.completed[lessonId];
  }
  function compareVersions(left={},right={}) {
    let ahead=false,behind=false;
    for(const writer of new Set([...Object.keys(left),...Object.keys(right)])) {
      if((left[writer]||0)>(right[writer]||0))ahead=true;
      if((left[writer]||0)<(right[writer]||0))behind=true;
    }
    return ahead&&behind?null:ahead?1:behind?-1:0;
  }
  function joinVersions(left={},right={}) {
    const version={...left};
    for(const [writer,count] of Object.entries(right))version[writer]=Math.max(version[writer]||0,count);
    return version;
  }
  function editVersion(state,field,key,writer='local') {
    const map=field==='notes'?'noteVersions':'sectionNoteVersions';
    const version={...(state[map][key]||{})};version[writer]=(version[writer]||0)+1;state[map][key]=version;
  }
  function setLessonNote(rawState, lessonId, text, now = Date.now(), writer = 'local') {
    const state = normalize(rawState);
    if(state.notes[lessonId]===String(text))return text;
    state.notes[lessonId] = String(text);
    state.noteUpdated[lessonId] = timestamp(now);
    editVersion(state,'notes',lessonId,writer);
    return text;
  }
  function setReadingPosition(rawState, lessonId, position, routeId = '', now = Date.now()) {
    const state = normalize(rawState);
    state.positions[lessonId] = Math.max(0, Math.round(Number(position) || 0));
    state.positionUpdated[lessonId] = timestamp(now);
    state.lastLesson = lessonId;
    state.lastRoute = routeId;
    state.lastReadingAt = timestamp(now);
    return state.positions[lessonId];
  }
  function setPreferences(rawState, values, now = Date.now()) {
    const state = normalize(rawState);
    state.preferences = {...state.preferences, ...values};
    state.preferencesUpdated = timestamp(now);
    normalize(state);
    return state.preferences;
  }
  function setSectionNote(rawState, lessonId, sectionId, text, now = Date.now(), writer = 'local') {
    const state = normalize(rawState), key = sectionKey(lessonId, sectionId);
    if(state.sectionNotes[key]===String(text))return text;
    state.sectionNotes[key] = String(text);
    state.sectionNoteUpdated[key] = timestamp(now);
    editVersion(state,'sectionNotes',key,writer);
    return text;
  }
  function toggleBookmark(rawState, lessonId, sectionId = '', title = '', now = Date.now()) {
    const state = normalize(rawState), key = sectionKey(lessonId, sectionId);
    const active = !state.bookmarks[key]?.active;
    state.bookmarks[key] = {lessonId, sectionId, title, active, at: timestamp(now)};
    return active;
  }
  function addHighlight(rawState, lessonId, sectionId, text, now = Date.now()) {
    const state = normalize(rawState), key = sectionKey(lessonId, sectionId);
    if (!Array.isArray(state.highlights[key])) state.highlights[key] = [];
    const quote = String(text).trim();
    const previous = state.highlights[key].find(value => value.text === quote);
    if (quote && !previous)
      state.highlights[key].push({lessonId, sectionId, text: quote, deleted: false, at: timestamp(now)});
    else if (previous?.deleted) { previous.deleted = false; previous.at = timestamp(now); }
    return state.highlights[key];
  }
  function removeHighlight(rawState, lessonId, sectionId, text, now = Date.now()) {
    const state = normalize(rawState), key = sectionKey(lessonId, sectionId);
    if (!Array.isArray(state.highlights[key])) state.highlights[key] = [];
    const quote = String(text).trim();
    const previous = state.highlights[key].find(value => value.text === quote);
    if (previous) { previous.deleted = true; previous.at = timestamp(now); }
    else if (quote) state.highlights[key].push({lessonId, sectionId, text: quote, deleted: true, at: timestamp(now)});
    return state.highlights[key];
  }

  function stampChallenge(record) {
    if (!object(record)) return;
    for (const run of Object.values(record.transferCheck?.cases || {})) {
      if (!object(run)) continue;
      const values = object(run.values) ? run.values : {};
      const active = run.at || run.checked || Number(run.attempts) > 0
        || Object.values(values).some(value => String(value ?? '') !== '');
      if (!active) continue;
      if (!run.at) run.at = record.at || '';
      if (!object(run.valueUpdated)) run.valueUpdated = Object.fromEntries(
        Object.entries(values).map(([key, value]) => [key,
          String(value ?? '') !== '' || Number(run.attempts) > 0 ? run.at : '']));
    }
  }

  function mergeChallengeRun(before, incoming) {
    if (!object(before)) return incoming;
    if (!object(incoming)) return before;
    const latest = (incoming.at || '') > (before.at || '') ? incoming : before;
    const values = {}, valueUpdated = {};
    const fields = new Set([...Object.keys(before.values || {}), ...Object.keys(incoming.values || {})]);
    for (const key of fields) {
      const left = String(before.values?.[key] ?? ''), right = String(incoming.values?.[key] ?? '');
      const leftAt = before.valueUpdated?.[key] || '', rightAt = incoming.valueUpdated?.[key] || '';
      const useIncoming = rightAt > leftAt || (!leftAt && !rightAt && !left && !!right);
      values[key] = useIncoming ? right : left;
      valueUpdated[key] = useIncoming ? rightAt : leftAt;
    }
    // A combined answer needs verification unless it is exactly the latest verified answer.
    const checked = !!latest.checked && [...fields].every(key =>
      values[key] === String(latest.values?.[key] ?? ''));
    const result = {...before, ...latest, values, valueUpdated, checked,
      results: checked ? {...latest.results} : {},
      attempts: Math.max(Number(before.attempts) || 0, Number(incoming.attempts) || 0)};
    const passes = [before.firstPassAttempt, incoming.firstPassAttempt].filter(value => Number(value) > 0);
    if (passes.length) result.firstPassAttempt = Math.min(...passes.map(Number));
    return result;
  }

  function mergeChallenge(before, incoming) {
    if (!object(before)) return incoming;
    if (!object(incoming)) return before;
    const newer = (incoming.at || '') > (before.at || '') ? incoming : before;
    const older = newer === incoming ? before : incoming;
    const result = {...older, ...newer};
    if (object(before.transferCheck) || object(incoming.transferCheck)) {
      const cases = {}, left = before.transferCheck?.cases || {}, right = incoming.transferCheck?.cases || {};
      for (const key of new Set([...Object.keys(left), ...Object.keys(right)]))
        cases[key] = mergeChallengeRun(left[key], right[key]);
      result.transferCheck = {...older.transferCheck, ...newer.transferCheck, cases};
    }
    return result;
  }

  function mergeState(current, incoming) {
    const state = normalize(clone(current || {}));
    const other = normalize(clone(incoming || {}));
    const newConflicts = [];
    const sameConflict = (a,b) => a.kind === b.kind && a.key === b.key &&
      ((a.local === b.local && a.incoming === b.incoming) || (a.local === b.incoming && a.incoming === b.local));
    const variants = conflict => [conflict.local,conflict.incoming,
      [conflict.local,conflict.incoming].filter(Boolean).join('\n\n—— 匯入筆記 ——\n\n'),
      [conflict.incoming,conflict.local].filter(Boolean).join('\n\n—— 匯入筆記 ——\n\n')];
    const resolvedBy = (snapshot,conflict) => {
      const updated = conflict.kind === 'notes' ? 'noteUpdated' : 'sectionNoteUpdated';
      const stamp = snapshot[updated]?.[conflict.key] || '';
      return stamp > (conflict.localAt || '') && stamp > (conflict.incomingAt || '') &&
        !snapshot.noteConflicts.some(item => sameConflict(item,conflict)) &&
        variants(conflict).includes(snapshot[conflict.kind]?.[conflict.key]);
    };
    const allConflicts = [...state.noteConflicts,...other.noteConflicts];
    const resolved = allConflicts.map(conflict => ({conflict,
      local:resolvedBy(state,conflict),incoming:resolvedBy(other,conflict)})).filter(item => item.local || item.incoming);
    state.noteConflicts = [];
    for (const conflict of allConflicts) {
      if (!resolved.some(item => sameConflict(item.conflict,conflict)) &&
          !state.noteConflicts.some(item => sameConflict(item,conflict))) state.noteConflicts.push(conflict);
    }
    for (const [field, updated] of [['notes', 'noteUpdated'], ['sectionNotes', 'sectionNoteUpdated']]) {
      const versions=field==='notes'?'noteVersions':'sectionNoteVersions';
      for (const [key, value] of Object.entries(other[field])) {
        if (typeof value !== 'string') continue;
        const cleared = resolved.filter(item => item.conflict.kind === field && item.conflict.key === key);
        if (cleared.some(item => item.incoming) && (other[updated][key] || '') >= (state[updated][key] || '')) {
          state[field][key] = value; state[updated][key] = other[updated][key] || ''; state[versions][key]=other[versions][key]||{}; continue;
        }
        if (cleared.some(item => item.local && variants(item.conflict).includes(value)) &&
            (other[updated][key] || '') <= (state[updated][key] || '')) continue;
        const left=state[versions][key]||{},right=other[versions][key]||{};
        if(Object.keys(left).length&&Object.keys(right).length) {
          const relation=compareVersions(left,right);
          if(relation===-1) {
            state[field][key]=value;state[updated][key]=other[updated][key]||'';state[versions][key]={...right};continue;
          }
          if(relation===1)continue;
        }
        if(state[field][key]===value) {
          state[versions][key]=joinVersions(left,right);
          state[updated][key]=[state[updated][key]||'',other[updated][key]||''].sort().pop();continue;
        }
        if (!own(state[field], key)) { state[field][key] = value; state[updated][key] = other[updated][key] || ''; state[versions][key]={...right}; }
        else if (state[field][key] !== value && !state.noteConflicts.some(conflict =>
          sameConflict(conflict,{kind:field,key,local:state[field][key],incoming:value}))) {
          const conflict = {kind: field, key, local: state[field][key], incoming: value,
            localAt: state[updated][key] || '', incomingAt: other[updated][key] || '',localVersion:{...left},incomingVersion:{...right}};
          state.noteConflicts.push(conflict); newConflicts.push(conflict);
        }
      }
    }
    for (const [key, value] of Object.entries(other.completed)) {
      if (typeof value !== 'boolean') continue;
      if (!own(state.completed, key) || (other.completionUpdated[key] || '') > (state.completionUpdated[key] || '')) {
        state.completed[key] = value;
        state.completionUpdated[key] = other.completionUpdated[key] || '';
      }
    }
    for (const [key, value] of Object.entries(other.positions)) {
      if (Number.isFinite(value) && value >= 0 && (!own(state.positions, key)
          || (other.positionUpdated[key] || '') > (state.positionUpdated[key] || ''))) {
        state.positions[key] = value;
        state.positionUpdated[key] = other.positionUpdated[key] || '';
      }
    }
    for (const [lessonId, entries] of Object.entries(other.units)) {
      if (!object(entries)) continue;
      if (!object(state.units[lessonId])) state.units[lessonId] = {};
      for (const [id, value] of Object.entries(entries)) {
        const before = state.units[lessonId][id];
        if (!before || (value?.at || '') > (before?.at || '')) state.units[lessonId][id] = value;
      }
    }
    for (const [key, value] of Object.entries(other.attempts)) {
      if (!Array.isArray(value.history)) continue;
      const before = state.attempts[key];
      if (!before) { state.attempts[key] = value; continue; }
      const history = [...(before.history || [])];
      for (const attempt of value.history) {
        if (!history.some(item => item.at === attempt.at && item.selected === attempt.selected && item.correct === attempt.correct))
          history.push(attempt);
      }
      history.sort((a, b) => a.at.localeCompare(b.at));
      const latest = history[history.length - 1];
      state.attempts[key] = {...before, ...((value.lastAnsweredAt || '') > (before.lastAnsweredAt || '') ? value : {}),
        history, selected: latest.selected, correct: latest.correct, lastAnsweredAt: latest.at, ...schedule(history)};
    }
    for (const [key, value] of Object.entries(other.bookmarks))
      if (!state.bookmarks[key] || (value?.at || '') > (state.bookmarks[key]?.at || '')) state.bookmarks[key] = value;
    for (const [key, value] of Object.entries(other.challenges))
      state.challenges[key] = mergeChallenge(state.challenges[key], value);
    for (const [key, values] of Object.entries(other.highlights)) {
      if (!Array.isArray(values)) continue;
      if (!Array.isArray(state.highlights[key])) state.highlights[key] = [];
      for (const value of values) {
        const index = state.highlights[key].findIndex(item => item.text === value.text);
        if (index === -1) state.highlights[key].push(value);
        else if ((value.at || '') > (state.highlights[key][index].at || '')) state.highlights[key][index] = value;
      }
    }
    for (const [key,value] of Object.entries(other.sectionLabels))
      if (typeof value === 'string' && !state.sectionLabels[key]) state.sectionLabels[key] = value;
    if (!state.lastLesson || (other.lastReadingAt || '') > (state.lastReadingAt || '')) {
      state.lastLesson = other.lastLesson;
      state.lastRoute = other.lastRoute;
      state.lastUnit = other.lastUnit;
      state.lastReadingAt = other.lastReadingAt || '';
    }
    if ((other.preferencesUpdated || '') > (state.preferencesUpdated || '')) {
      state.preferences = other.preferences;
      state.preferencesUpdated = other.preferencesUpdated;
    }
    return {state, conflicts: newConflicts};
  }

  function resolveConflict(rawState, index, choice, now = Date.now(), writer = 'local') {
    const state = normalize(rawState), conflict = state.noteConflicts[index];
    if (!conflict) return false;
    if (!['local', 'incoming', 'both'].includes(choice)) throw new Error('請選擇要保留的筆記版本。');
    const value = choice === 'both'
      ? [conflict.local, conflict.incoming].filter(Boolean).join('\n\n—— 匯入筆記 ——\n\n') : conflict[choice];
    const versions=conflict.kind==='notes'?'noteVersions':'sectionNoteVersions';
    state[versions][conflict.key]=joinVersions(joinVersions(state[versions][conflict.key],conflict.localVersion),conflict.incomingVersion);
    editVersion(state,conflict.kind,conflict.key,writer);
    state[conflict.kind][conflict.key] = value;
    state[conflict.kind === 'notes' ? 'noteUpdated' : 'sectionNoteUpdated'][conflict.key] = timestamp(now);
    state.noteConflicts.splice(index, 1);
    return true;
  }

  function exportState(rawState, now = Date.now()) {
    return {...clone(normalize(rawState)), version: 2, exportedAt: timestamp(now)};
  }
  function importState(current, payload) {
    let imported;
    try { imported = typeof payload === 'string' ? JSON.parse(payload) : payload; }
    catch { throw new Error('JSON 格式不正確。請選擇「我的筆記」匯出的完整檔案。'); }
    if (!object(imported) || ![1, 2].includes(imported.version) || !object(imported.notes))
      throw new Error('請選擇講義匯出的筆記 JSON。');
    const result = mergeState(current, imported);
    if (object(imported.preferences) && !result.state.preferencesUpdated)
      result.state.preferences = {...result.state.preferences, ...imported.preferences};
    return result;
  }

  return {normalize, day, addDays, sectionKey, quizKey, recordAnswer, dueReviews, lessonMastery,
    unitsFor, unitDone, lessonRead, prerequisiteOrder, dailyPlan, completeUnit, setLessonComplete,
    setLessonNote, setReadingPosition, setPreferences, setSectionNote, toggleBookmark, addHighlight, removeHighlight, mergeState, resolveConflict,
    exportState, importState, compareVersions};
});
