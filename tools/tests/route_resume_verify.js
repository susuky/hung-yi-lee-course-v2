'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const Engine = require('../../course/assets/ui/study-engine.js');
const ROOT = path.resolve(__dirname, '..', '..', 'course');
const source = fs.readFileSync(path.join(ROOT, 'app.js'), 'utf8').replace(/\r\n?/g, '\n');
function functionSource(name) {
  const start = source.search(new RegExp('^ *(?:async )?function ' + name + '\\(', 'm'));
  assert.ok(start >= 0, name);
  const end = source.indexOf('\n  }\n', start);
  assert.ok(end > start, 'function boundary: ' + name);
  return source.slice(start, end + 5);
}
const data = {window: {}};
vm.runInNewContext(fs.readFileSync(path.join(ROOT, 'data/lessons.js'), 'utf8'), data);
const guideStart = source.indexOf('  const routeGuides =');
const guideEnd = source.indexOf('\n  };', guideStart);
assert.ok(guideStart >= 0 && guideEnd > guideStart);
const guideContext = {};
vm.runInNewContext(source.slice(guideStart, guideEnd + 5) + '\nglobalThis.guides = routeGuides;', guideContext);
const guide = guideContext.guides.foundations;
const coreIds = Array.from(guide.steps.flatMap(step => step[1]));
assert.equal(coreIds.length, 11);
const checks = [];
function routeContext(rawState = {}) {
  const cards = [], loads = [], activities = [];
  const main = {
    innerHTML: '',
    querySelector(selector) {
      if (selector === '.route-start') return this.innerHTML.includes('route-start') ? {before() {}} : null;
      if (selector === '.route-page .discovery-header') return {insertAdjacentHTML(_, html) { activities.push(html); }};
      return null;
    }
  };
  const context = {
    engine: Engine, state: Engine.normalize(rawState), main, cards, loads, activities,
    byId: new Map(data.window.LESSONS.map(lesson => [lesson.id, {...lesson}])),
    routeDefs: [{id: 'foundations', title: guide.title, lessonIds: coreIds}],
    routeGuides: {foundations: guide}, topics: [],
    href: (kind, id) => '#/' + kind + '/' + encodeURIComponent(id),
    esc: value => String(value ?? ''), icon: () => '',
    subjectOf: lesson => lesson.topic,
    renderNavigation() {}, setBreadcrumbs() {}, syncSidebar() {}, flushReading() {}, renderMap() {},
    clearTimeout() {}, searchTimer: null, filterTimer: null, noteTimer: null, observer: null,
    renderRevision: 0, currentLesson: null, currentRouteId: '', currentUnitId: '', isReading: false, noteSelection: null,
    location: {hash: '#/route/foundations'}, URLSearchParams,
    document: {title: '', body: {classList: {remove() {}}},
      createElement() { return {append() {}, insertAdjacentHTML(_, html) { activities.push(html); }}; }},
    window: {scrollTo() {}, LectureGallery: {
      card(item) { cards.push(item); return '<li><a class="gallery-card" href="' + item.href + '">' + item.title + '</a></li>'; },
      list(items) { return '<ul>' + items.join('') + '</ul>'; }
    }}
  };
  context.ensureLesson = async id => {
    loads.push(id);
    const pages = {window: {LESSON_PAGES: {}}};
    vm.runInNewContext(fs.readFileSync(path.join(ROOT, 'data/lesson-pages', id + '.js'), 'utf8'), pages);
    Object.assign(context.byId.get(id), pages.window.LESSON_PAGES[id]);
  };
  vm.createContext(context);
  vm.runInContext(source.match(/^  const coreLessons = .+$/m)[0] + '\nglobalThis.coreLessons = coreLessons;', context);
  vm.runInContext(source.match(/^  const unitHref = .+$/m)[0] + '\nglobalThis.unitHref = unitHref;', context);
  context.routeLessons = id => context.coreLessons(id);
  for (const name of ['lessonHref', 'lessonCard', 'listLessons', 'routeUnitProgress', 'routeCard', 'renderRoutePage', 'route']) {
    vm.runInContext(functionSource(name), context);
  }
  return context;
}
function startLink(context) {
  const match = context.main.innerHTML.match(/class="button-link button-primary route-start" href="([^"]+)">([^<]+)/);
  return match ? {href: match[1], label: match[2].trim(), parameters: new URLSearchParams(match[1].split('?')[1] || '')} : null;
}
function twoUnitsDone() {
  const state = Engine.normalize({});
  Engine.completeUnit(state, 'ml-problem', 'task');
  Engine.completeUnit(state, 'ml-problem', 'linear-run');
  return state;
}
(async () => {
  const resumed = routeContext(twoUnitsDone());
  const totalUnits = resumed.coreLessons('foundations').reduce((total, lesson) => total + lesson.unitCount, 0);
  resumed.routeCard('foundations');
  const mapCard = resumed.cards.at(-1);
  assert.equal(mapCard.progress.value, 2);
  assert.equal(mapCard.progress.max, totalUnits);
  assert.ok(mapCard.meta.includes('11 篇核心 · 已讀 0 篇'));
  assert.ok(mapCard.meta.includes('已讀 2/' + totalUnits + ' 單元'));
  assert.equal(resumed.loads.length, 0, 'map progress uses metadata and existing state only');
  await resumed.route();
  const continuation = startLink(resumed);
  assert.equal(continuation.parameters.get('unit'), 'forecast-run');
  assert.equal(continuation.parameters.get('route'), 'foundations');
  assert.equal(continuation.label, '接著讀');
  assert.deepEqual(resumed.loads, ['ml-problem'], 'only the next lesson is loaded');
  assert.ok(resumed.main.innerHTML.includes('已讀 0 篇 · 已讀 2/' + totalUnits + ' 單元'));
  const fullLessonCard = resumed.cards.find(item => item.id === 'ml-problem' && !item.progress);
  assert.equal(fullLessonCard.href, '#/lesson/ml-problem?route=foundations', 'gallery still offers the complete lecture');
  checks.push('two completed ml-problem units resume forecast-run; map and route show 2 units and 0 complete lectures');

  const fresh = routeContext();
  await fresh.route();
  assert.equal(startLink(fresh).parameters.get('unit'), 'task');
  assert.equal(startLink(fresh).label, '開始閱讀');
  assert.equal(fresh.loads.length, 0, 'the known first unit needs no full-lesson fetch');
  checks.push('a new route starts at its first unit using existing metadata');

  const completeFirst = routeContext({completed: {'ml-problem': true}});
  await completeFirst.route();
  const nextLesson = completeFirst.byId.get(coreIds[1]);
  assert.equal(startLink(completeFirst).href, completeFirst.unitHref(nextLesson.id, nextLesson.firstUnit.id, 'foundations'));
  assert.ok(completeFirst.main.innerHTML.includes('已讀 1 篇'));
  const progress = completeFirst.routeUnitProgress(completeFirst.coreLessons('foundations'));
  assert.equal(progress.done, completeFirst.byId.get('ml-problem').unitCount);
  checks.push('a completed lecture contributes its units and advances to the next lecture');

  const allComplete = routeContext({completed: Object.fromEntries(coreIds.map(id => [id, true]))});
  await allComplete.route();
  assert.equal(startLink(allComplete), null);
  assert.ok(allComplete.activities.some(html => html.includes('核心課已讀完')));
  assert.equal(allComplete.loads.length, 0);
  checks.push('a completed core route retains its challenge action without looping to lecture one');

  const abandoned = routeContext(twoUnitsDone());
  let release;
  abandoned.ensureLesson = () => new Promise(resolve => { release = resolve; });
  const pending = abandoned.route();
  assert.equal(typeof release, 'function');
  abandoned.renderRevision++;
  abandoned.main.innerHTML = 'new page';
  release();
  await pending;
  assert.equal(abandoned.main.innerHTML, 'new page');
  assert.equal(abandoned.activities.length, 0);
  checks.push('leaving while unit data loads cannot replace the next page');

  const elements = new Map(), ordered = [];
  function element(id) {
    if (!elements.has(id)) elements.set(id, {value: '', isConnected: true, innerHTML: '', textContent: '', addEventListener() {}});
    return elements.get(id);
  }
  const courses = [
    {id: 'spring-2025', year: 2025, term: 'spring', family: 'ML', title: '2025 Spring'},
    {id: 'fall-2024', year: 2024, term: 'fall', family: 'ML', title: '2024 Fall'},
    {id: 'fall-2025', year: 2025, term: 'fall', family: 'ML', title: '2025 Fall'},
    {id: 'spring-2026', year: 2026, term: 'spring', family: 'ML', title: '2026 Spring'}
  ];
  const courseContext = {
    renderNavigation() {}, setBreadcrumbs() {}, main: {innerHTML: ''},
    document: {title: '', getElementById: element}, catalog: {courses},
    getYear: course => course.year, unique: values => [...new Set(values)], familyLabels: {},
    courseName: course => course.title, rowsForCourse: () => [], lessonsForRows: () => [], categoriesForRow: () => [],
    esc: String, href: (kind, id) => '#/' + kind + '/' + id, renderRevision: 1, filterTimer: null,
    history: {replaceState() {}}, URLSearchParams, setTimeout() {}, clearTimeout() {},
    window: {LectureGallery: {card(item) { ordered.push(item.href); return '<li></li>'; }}}
  };
  vm.createContext(courseContext);
  vm.runInContext(source.match(/^  const compareCourses = .+$/m)[0], courseContext);
  vm.runInContext(functionSource('renderCourses'), courseContext);
  courseContext.renderCourses();
  assert.deepEqual(ordered, ['#/course/spring-2026', '#/course/fall-2025', '#/course/spring-2025', '#/course/fall-2024']);
  ordered.length = 0;
  courseContext.renderCourses(new URLSearchParams({year: '2025'}));
  assert.deepEqual(ordered, ['#/course/fall-2025', '#/course/spring-2025']);
  checks.push('course galleries sort newest year first and fall before spring, including a filtered year');
  console.log(JSON.stringify({ok: true, totalCoreUnits: totalUnits, checks}, null, 2));
})().catch(error => { console.error(error); process.exitCode = 1; });
