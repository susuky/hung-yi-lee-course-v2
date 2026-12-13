'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const Engine = require('../../course/assets/ui/study-engine.js');
const ROOT = path.resolve(__dirname, '..', '..', 'course');
const source = fs.readFileSync(process.argv[2] || path.join(ROOT, 'app.js'), 'utf8').replace(/\r\n?/g, '\n');
function functionSource(name) {
  const start = source.search(new RegExp('^  (?:async )?function ' + name + '\\(', 'm'));
  assert.ok(start >= 0, name);
  const end = source.indexOf('\n  }\n', start);
  assert.ok(end > start, 'function boundary: ' + name);
  return source.slice(start, end + 5);
}
const data = {window: {LESSON_PAGES: {}}};
vm.runInNewContext(fs.readFileSync(path.join(ROOT, 'data/lessons.js'), 'utf8'), data);
vm.runInNewContext(fs.readFileSync(path.join(ROOT, 'data/lesson-pages/ml-problem.js'), 'utf8'), data);
const lesson = {...data.window.LESSONS.find(item => item.id === 'ml-problem'), ...data.window.LESSON_PAGES['ml-problem']};
const units = Engine.unitsFor(lesson);
assert.equal(lesson.exercises.length, 67);
assert.equal(units[0].exerciseIndices.length, 4);
const storage = new Map(), nodes = new Map(), raf = [], scrolls = [];
const meta = {innerHTML: ''}, pager = {innerHTML: '', setAttribute() {}};
const header = {additions: '', querySelector() { return meta; }, insertAdjacentHTML(_, html) { this.additions += html; }};
const main = {
  html: '',
  set innerHTML(value) { this.html = value; header.additions = ''; meta.innerHTML = ''; },
  get innerHTML() { return this.html; },
  querySelector(selector) { return selector === '.reader-header' ? header : selector === '.lesson-pagination' ? pager : null; },
  querySelectorAll() { return []; },
  insertAdjacentHTML() {}
};
function element(id) {
  if (!nodes.has(id)) nodes.set(id, {addEventListener() {}, scrollIntoView() {}, open: false});
  return nodes.get(id);
}
let queue = [];
const context = {
  engine: Engine, state: Engine.normalize({}), main,
  byId: new Map(data.window.LESSONS.map(item => [item.id, item])),
  ready: data.window.LESSONS, lessons: data.window.LESSONS,
  routeDefs: [{id: 'foundations', lessonIds: ['ml-problem']}, {id: 'train-small-model', lessonIds: ['ml-problem']}],
  currentLesson: lesson, currentUnitId: units[0].id, currentRouteId: 'foundations', isReading: true,
  observer: null, renderRevision: 1, noteTimer: null, editorId: 'test', currentReaderUrl: '',
  location: {hash: '#/lesson/ml-problem'},
  history: {state: null, replaceState(value) { this.state = value; }},
  href: (kind, id) => '#/' + kind + '/' + encodeURIComponent(id),
  esc: value => String(value ?? '').replace(/[&<>"']/g, char => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[char])),
  icon: () => '', displayDate: String,
  external: (url, label) => '<a href="' + url + '">' + label + '</a>',
  renderNavigation() {}, setBreadcrumbs() {}, mathIn() {}, focusScrollableContent() {}, updateReadingProgress() {}, saveState: () => true,
  reviewRecords: () => queue, coreLessons: () => [lesson], routeLessons: () => [lesson], subjectLessons: () => [lesson],
  subjectOf: item => item.topic, lessonCard: () => '', sectionHtml: section => '<p>' + section.id + '</p>',
  document: {title: '', getElementById: element},
  window: {scrollY: 0, scrollTo: (x, y) => { context.window.scrollY = y; scrolls.push([x, y]); }, LectureGallery: {list: () => ''}},
  sessionStorage: {getItem: key => storage.get(key) || null, setItem: (key, value) => storage.set(key, value)},
  requestAnimationFrame: callback => raf.push(callback), clearTimeout() {}, setTimeout() {},
  URLSearchParams, Math, JSON, Date
};
context.byId.set(lesson.id, lesson);
vm.createContext(context);
vm.runInContext(source.match(/^  const unitHref = .+$/m)[0] + '\nglobalThis.unitHref = unitHref;', context);
for (const name of ['lessonHref', 'practiceHref', 'sourceLinks', 'masteryText', 'practiceLesson', 'quizOptionOrder', 'quizHistoryItems', 'quizMarkup', 'answerMarkup', 'installReaderTools', 'renderPractice', 'renderLesson', 'flushReading']) {
  vm.runInContext(functionSource(name), context);
}
const checks = [];

const forecastUnit = units.find(unit => unit.id === 'forecast-run');
const pokemonUnit = units.find(unit => unit.id === 'pokemon2016-task');
assert.deepEqual(Array.from(forecastUnit.sectionIds), ['forecast-run','calendar-experiment','calendar-run']);
assert.deepEqual(Array.from(forecastUnit.exerciseIndices), [0,11]);
assert.equal(forecastUnit.minutes, 13);
assert.deepEqual(Array.from(pokemonUnit.sectionIds), ['pokemon2016-task','pokemon2016-polynomials']);
assert.deepEqual(Array.from(pokemonUnit.exerciseIndices), [35,36,37,38]);
assert.equal(pokemonUnit.minutes, 10);
assert.ok(units.find(unit => unit.id === 'pokemon2016-split').exerciseIndices.includes(52));
assert.deepEqual(Array.from(units.flatMap(unit => unit.sectionIds)), Array.from(lesson.sections.map(section => section.id)));
assert.equal(data.window.LESSONS.find(item => item.id === lesson.id).unitCount, units.length);
assert.equal(units.reduce((sum, unit) => sum + unit.minutes, 0), lesson.minutes);
checks.push('time-series implementation and Pokemon complexity have separate sections and matching exercises without dropping content');
function links(html) {
  return Array.from(html.matchAll(/<a\b[^>]*href="([^"]+)"[^>]*>([\s\S]*?)<\/a>/g), match => ({href: match[1].replace(/&amp;/g, '&'), text: match[2].replace(/<[^>]*>/g, '').trim()}));
}
function parseHref(href) {
  const [pathname, search = ''] = href.slice(1).split('?');
  return {pathname, parameters: new URLSearchParams(search)};
}
function finishRender() { while (raf.length) raf.shift()(); }

Engine.recordAnswer(context.state, lesson, lesson.exercises[0], lesson.exercises[0].answer);
assert.match(context.masteryText(lesson), /^本單元已答 0\/4 /, 'an answer outside this unit must not count');
const firstExercise = lesson.exercises[units[0].exerciseIndices[0]];
Engine.recordAnswer(context.state, lesson, firstExercise, firstExercise.answer);
assert.match(context.masteryText(lesson), /^本單元已答 1\/4 /);
assert.match(context.masteryText(lesson, ''), /^全篇已答 2\/67 /);
checks.push('unit mastery counts only its four exercises; full lesson retains 67');

const visited = [];
for (const unit of units) {
  let address = context.practiceHref(lesson.id, unit.exerciseIndices[0], 'new', {unitId: unit.id, routeId: 'foundations'});
  for (let position = 0; position < unit.exerciseIndices.length; position++) {
    const requested = parseHref(address);
    context.renderPractice(lesson.id, requested.parameters);
    const index = unit.exerciseIndices[position];
    assert.match(main.innerHTML, new RegExp('data-quiz="' + index + '"'));
    assert.ok(main.innerHTML.includes('本單元 ' + (position + 1) + ' / ' + unit.exerciseIndices.length));
    assert.ok(main.innerHTML.includes('class="practice-question">' + (position + 1) + '. '), 'displayed ordinal is local, stored index stays original');
    assert.equal(context.currentUnitId, unit.id);
    assert.equal(context.currentRouteId, 'foundations');
    const next = links(main.innerHTML).find(link => /^(下一題|完成單元練習)/.test(link.text));
    assert.ok(next, 'unit navigation exists');
    const destination = parseHref(next.href);
    assert.equal(destination.parameters.get('unit'), unit.id);
    assert.equal(destination.parameters.get('route'), 'foundations');
    if (position + 1 < unit.exerciseIndices.length) {
      assert.equal(destination.pathname, '/practice/' + lesson.id);
      assert.equal(Number(destination.parameters.get('exercise')), unit.exerciseIndices[position + 1]);
    } else {
      assert.equal(destination.pathname, '/lesson/' + lesson.id);
      assert.equal(destination.parameters.has('section'), false, 'completion returns to saved reading position');
    }
    visited.push(index);
    address = next.href;
  }
}
assert.deepEqual(visited.slice().sort((a, b) => a - b), Array.from({length: 67}, (_, index) => index));
context.renderPractice(lesson.id, new URLSearchParams({exercise: '0', view: 'new', unit: units[0].id, route: 'foundations'}));
assert.match(main.innerHTML, /data-quiz="1"/, 'out-of-unit index restarts at the first unit exercise');
checks.push(`all ${units.length} units traverse their exact nonconsecutive exercise indices and finish back in the same unit`);

context.renderLesson(lesson.id, '', 'foundations', units[0].id);
finishRender();
assert.ok(meta.innerHTML.includes('本單元約 25 分鐘'));
assert.ok(meta.innerHTML.includes('本單元已答 1/4'));
assert.match(meta.innerHTML, /<details class="reader-sources"><summary>原始教材<\/summary><div class="source-links">/);
assert.ok(!/<details[^>]*\bopen(?:\s|>)/.test(meta.innerHTML), 'original materials start collapsed');
assert.ok(!main.innerHTML.match(/<header class="reader-header">([\s\S]*?)<\/header>/)[1].includes('source-links'), 'source links no longer occupy a separate header block');
const practice = links(header.additions).find(link => link.text === '練習');
assert.ok(practice);
context.window.scrollY = 913;
context.flushReading();
context.renderPractice(lesson.id, parseHref(practice.href).parameters);
context.window.scrollY = 0;
context.flushReading();
assert.equal(context.state.positions['ml-problem::task'], 913, 'practice navigation must not overwrite the reading position');
const back = parseHref(links(main.innerHTML)[0].href);
assert.equal(back.parameters.get('unit'), units[0].id);
assert.equal(back.parameters.get('route'), 'foundations');
context.renderLesson(lesson.id, back.parameters.get('section') || '', back.parameters.get('route') || '', back.parameters.get('unit') || '');
finishRender();
assert.deepEqual(scrolls.at(-1), [0, 913]);
checks.push('reader toolbar, practice return link and saved scroll position preserve unit and route');
checks.push('original materials are collapsed inside reading metadata');

// Most curated ml-problem questions have no section_id; exercise the optional section-link contract explicitly.
const exerciseWithSection = {...firstExercise, section_id: units[0].sectionIds[0]};
const record = Engine.recordAnswer(context.state, lesson, exerciseWithSection, exerciseWithSection.answer);
const feedback = links(context.answerMarkup(lesson, exerciseWithSection, record))[0];
const feedbackTarget = parseHref(feedback.href);
assert.equal(feedbackTarget.parameters.get('unit'), units[0].id);
assert.equal(feedbackTarget.parameters.get('route'), 'foundations');
assert.equal(feedbackTarget.parameters.get('section'), exerciseWithSection.section_id || exerciseWithSection.section);
checks.push('answer feedback opens the relevant section in the same reading unit');

const other = {id: 'review-next', title: 'Next due lesson', status: 'ready', sections: [], exercises: [{id: 'next', question: 'Next question', options: ['A', 'B'], answer: 0}]};
context.byId.set(other.id, other);
queue = [{key: Engine.quizKey(lesson.id, firstExercise), lessonId: lesson.id, exerciseIndex: units[0].exerciseIndices[0]}, {key: Engine.quizKey(other.id, other.exercises[0]), lessonId: other.id, exerciseIndex: 0}];
context.renderPractice(lesson.id, new URLSearchParams({exercise: String(units[0].exerciseIndices[0]), view: 'weak', unit: units[0].id, route: 'foundations'}));
const nextReview = parseHref(links(main.innerHTML).find(link => link.text === '下一題').href);
assert.equal(nextReview.pathname, '/practice/' + other.id);
assert.equal(nextReview.parameters.get('view'), 'weak');
assert.equal(nextReview.parameters.has('unit'), false);
assert.equal(context.currentUnitId, '');
assert.equal(context.currentRouteId, '');
context.renderPractice(other.id, nextReview.parameters);
assert.equal(links(main.innerHTML).find(link => link.text === '完成這輪複習').href, '#/review');
context.renderPractice(lesson.id, new URLSearchParams({exercise: '0', view: 'new'}));
assert.ok(main.innerHTML.includes('<span>1 / 67</span>'));
checks.push('weak review still crosses lessons and full-lesson practice retains its original scope');

const empty = {...lesson, id: 'reading-only', studyUnits: [{id: 'read', title: 'Reading activity', sectionIds: ['task'], exerciseIndices: [], minutes: 5}]};
context.byId.set(empty.id, empty);
assert.match(context.masteryText(empty, 'read'), /^本單元已答 0\/0 /);
context.renderPractice(empty.id, new URLSearchParams({unit: 'read', view: 'new'}));
assert.ok(main.innerHTML.includes('本單元為閱讀活動'));
assert.ok(!main.innerHTML.includes('data-quiz='));
assert.equal(parseHref(links(main.innerHTML)[0].href).parameters.get('unit'), 'read');
checks.push('units with no exercises remain reading activities and do not fall through to full-lesson questions');

context.state.positions['ml-problem::forecast-run'] = 5142;
context.window.scrollY = 0;
const savedScrollTo = context.window.scrollTo;
context.window.scrollTo = (x, y) => { context.window.scrollY = y; savedScrollTo(x, y); };
context.renderLesson(lesson.id, '', 'foundations', 'forecast-run');
assert.equal(context.state.positions['ml-problem::forecast-run'], 5142);
finishRender();
assert.deepEqual(scrolls.at(-1), [0,5142]);
context.flushReading();
assert.equal(context.state.positions['ml-problem::forecast-run'], 5142);
checks.push('returning to forecast-run restores its saved calendar-run reading offset before saving scroll progress');


// A selected route also owns prerequisite reading reached from its actual daily plan.
const guideStart = source.indexOf('  const routeGuides =');
const guideEnd = source.indexOf('\n  };', guideStart);
const guideContext = {};
vm.runInNewContext(source.slice(guideStart, guideEnd + 5) + '\nglobalThis.guides=routeGuides;',guideContext);
vm.runInContext(source.match(/^  const taskHref = .+$/m)[0]+'\nglobalThis.taskHref=taskHref;',context);
let breadcrumbs=[];
context.setBreadcrumbs=items=>{breadcrumbs=items;};
context.coreLessons=id=>(guideContext.guides[id]?.steps||[]).flatMap(step=>step[1]).map(id=>context.byId.get(id)).filter(Boolean);
context.routeLessons=id=>(context.routeDefs.find(route=>route.id===id)?.lessonIds||[]).map(id=>context.byId.get(id)).filter(Boolean);
for(const routeId of ['research-engineering','generation','reinforcement']) {
  const guide=guideContext.guides[routeId];
  const ids=Array.from(guide.steps.flatMap(step=>step[1]));
  assert.ok(!ids.includes('ml-problem'),'fixture begins outside the selected core route');
  context.routeDefs.push({id:routeId,title:guide.title,lessonIds:ids});
  const plan=Engine.dailyPlan(Engine.normalize({}),context.lessons,ids,{minutes:30});
  const task=plan.tasks.find(item=>item.kind==='study');
  assert.equal(task.lessonId,'ml-problem');
  const address=parseHref(context.taskHref(task,routeId));
  assert.equal(address.parameters.get('route'),routeId,'daily-plan prerequisite keeps the selected route');
  context.renderLesson(task.lessonId,'',routeId,task.unitId);
  finishRender();
  assert.equal(context.currentRouteId,routeId);
  assert.equal(context.state.lastRoute,routeId);
  assert.ok(breadcrumbs.some(item=>item.url==='#/route/'+routeId));
  assert.ok(links(main.innerHTML).some(link=>link.href==='#/route/'+routeId&&link.text==='回到路線'));
  const practiceLink=links(header.additions).find(link=>link.text==='練習');
  assert.equal(parseHref(practiceLink.href).parameters.get('route'),routeId);
  context.renderPractice(task.lessonId,parseHref(practiceLink.href).parameters);
  assert.equal(context.currentRouteId,routeId);
  const practiceBack=parseHref(links(main.innerHTML)[0].href);
  assert.equal(practiceBack.parameters.get('route'),routeId);
  assert.equal(practiceBack.parameters.get('unit'),task.unitId);
  const next=links(main.innerHTML).find(link=>/^(下一題|完成單元練習)/.test(link.text));
  assert.equal(parseHref(next.href).parameters.get('route'),routeId);
  context.renderLesson(task.lessonId,'',routeId,task.unitId);
  finishRender();
  assert.ok(parseHref(context.lessonHref(task.lessonId,routeId,units[0].sectionIds[0])).parameters.get('route')===routeId);
}
context.byId.set('unrelated-fixture',{id:'unrelated-fixture',status:'ready'});
assert.equal(parseHref(context.lessonHref('unrelated-fixture','research-engineering')).parameters.has('route'),false);
assert.equal(parseHref(context.lessonHref('ml-problem','unknown-route')).parameters.has('route'),false);
checks.push('research, generation and reinforcement prerequisites keep their selected route through daily plan, reader, practice, next question, saved state and return links');

console.log(JSON.stringify({ok: true, checks}, null, 2));
