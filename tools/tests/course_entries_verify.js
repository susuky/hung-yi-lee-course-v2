'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const ROOT = path.resolve(__dirname, '..', '..', 'course');
const source = fs.readFileSync(path.join(ROOT, 'app.js'), 'utf8').replace(/\r\n?/g, '\n');
function functionSource(name) {
  const start = source.search(new RegExp('  (?:async )?function ' + name + '\\('));
  const end = source.indexOf('\n  }\n', start);
  assert.ok(start >= 0 && end > start, name);
  return source.slice(start, end + 5);
}
const data = {window: {}};
vm.runInNewContext(fs.readFileSync(path.join(ROOT, 'data/lessons.js'), 'utf8'), data);
const production = JSON.parse(fs.readFileSync(path.join(ROOT, 'data/production.json'), 'utf8'));
const lessons = data.window.LESSONS;
const elements = new Map();
const element = id => {
  if (!elements.has(id)) elements.set(id, {value:'', isConnected:true, listeners:{},
    addEventListener(type, listener) { this.listeners[type] = listener; },
    setAttribute(name, value) { this[name] = value; }});
  return elements.get(id);
};
let buttons = [], cards = [], latestUrl = '';
const course = {id:'ml2019-spring', title:'機器學習 2019 春', url:'https://speech.ee.ntu.edu.tw/~hylee/ml/2019-spring.php'};
const context = {
  production, byId:new Map(lessons.map(lesson => [lesson.id, lesson])),
  unique:values => [...new Set(values)], URLSearchParams,
  courseById:new Map([[course.id, course]]), courseName:item => item.title,
  renderNavigation() {}, setBreadcrumbs() {}, renderCourses() {},
  esc:value => String(value || ''), external:() => '', icon:() => '',
  href:(kind, id) => '#/' + kind + '/' + id,
  lessonHref:(id, route, section) => '#/lesson/' + id + (section ? '?section=' + section : ''),
  state:{completed:{}}, renderRevision:1, filterTimer:null,
  clearTimeout() {}, setTimeout(callback) { callback(); return 1; },
  history:{replaceState(a,b,url) { latestUrl = url; }},
  document:{getElementById:element, querySelectorAll:() => buttons},
  main:{
    set innerHTML(markup) {
      this.markup = markup;
      const initialQuery = markup.match(/id="course-row-query"[^>]*value="([^"]*)"/);
      if (initialQuery) element('course-row-query').value = initialQuery[1];
      buttons = [...markup.matchAll(/data-course-kind="([^"]*)"/g)].map(match => ({
        dataset:{courseKind:match[1]}, listeners:{},
        addEventListener(type, listener) { this.listeners[type] = listener; },
        setAttribute(name, value) { this[name] = value; }
      }));
    }
  },
  window:{LectureGallery:{
    card(options) { cards.push(options); return '<li>' + options.title + '</li>'; },
    sourceCover:() => ({}), coverMarkup:() => ''
  }}
};
vm.createContext(context);
const helperStart = source.indexOf('  const categoriesForRow =');
const helperEnd = source.indexOf('  const compareCourses =', helperStart);
vm.runInContext(source.slice(helperStart, helperEnd), context);
vm.runInContext(functionSource('renderCourse'), context);
const rows = production.items.filter(row => (row.courses || []).includes(course.id));
const entries = Array.from(context.courseEntriesForRows(rows));
const checks = [];
const queryIds = query => Array.from(entries.filter(entry => context.courseEntryMatches(entry, query)).map(entry => entry.lesson?.id));
for (const query of ['HW1', 'hw 1', 'Homework 1', 'ＨＷ１', 'HW01']) {
  assert.deepEqual(queryIds(query), ['ml2019-hw1-pm25'], 'specific homework query: ' + query);
}
assert.deepEqual(queryIds('HW1 PM2.5'), ['ml2019-hw1-pm25']);
assert.deepEqual(queryIds('HW10'), []);
assert.deepEqual(queryIds('HW1 GAN'), []);
checks.push('2019 HW1 resolves only to HW1, including spaced/fullwidth aliases and exact number boundaries');
for (const id of ['ml2019-hw1-pm25','income-classification-workshop-2019','facial-expression-workshop-2019','ml2019-hw4-explainable-cnn','ml2019-hw7-unsupervised']) {
  assert.equal(entries.find(entry => entry.lesson?.id === id).kind, 'assignment', id);
}
assert.equal(entries.find(entry => entry.lesson?.id === 'ml2019-course-rules').kind, 'course-information');
assert.equal(entries.find(entry => entry.lesson?.id === 'gan-quick-review-2019').kind, 'tutorial');
checks.push('mixed syllabus rows retain individual homework, course-information and tutorial categories');

assert.deepEqual(queryIds('HW5'), ['ml2019-hw5-adversarial']);
const autoencoder = entries.find(entry => entry.lesson?.id === 'autoencoder-2016');
assert.equal(autoencoder.kind, 'lecture');
assert.equal(context.courseEntryMatches(autoencoder, 'HW7'), false);
const assignmentEntries = entries.filter(entry => entry.kind === 'assignment');
assert.equal(assignmentEntries.length, 8, 'each official 2019 homework has one entry');
for (let number = 1; number <= 8; number++) {
  const matches = entries.filter(entry => context.courseEntryMatches(entry, 'HW' + number));
  assert.equal(matches.length, 1, '2019 HW' + number);
  assert.equal(matches[0].kind, 'assignment');
  assert.ok(matches[0].lesson, '2019 HW' + number + ' has a local lesson');
}
const homework6 = entries.find(entry => context.courseEntryMatches(entry, 'HW6'));
assert.equal(homework6.lesson.id, 'ml2019-hw6-malicious-comments');
assert.equal(homework6.section, 'task');
const compression = entries.filter(entry => entry.row.id === 'ml2019-spring-t01-r015' && entry.lesson?.id === 'network-compression-2019');
assert.deepEqual(compression.map(entry => [entry.kind, entry.section]), [['lecture','phone-budget'],['assignment','homework-task']]);
checks.push('2019 HW1–HW8 each have one local assignment; HW6 opens its task and Autoencoder stays a lecture');
checks.push('a shared book has separate lecture and assignment entries with their actual chapters');

const transformer = entries.find(entry => entry.row.id === 'ml2019-spring-t01-r016');
assert.equal(transformer.title, 'Transformer：從一個 query 算到整段翻譯');
assert.equal(transformer.row.lesson_sections[transformer.lesson.id], 'why');
assert.ok(!transformer.title.includes('GAN'));
checks.push('the 5/30 Transformer entry names its actual destination and retains its chapter');
context.renderCourse(course.id);
assert.equal(cards.length, entries.filter(entry => entry.lesson).length);
assert.ok(buttons.some(button => button.dataset.courseKind === 'assignment'));
assert.equal(element('course-row-count').textContent, new Set(entries.filter(entry => entry.lesson).map(entry => entry.lesson.id)).size + ' 篇講義 · ' + entries.length + ' 個課程入口');
const submit = query => {
  cards = [];
  element('course-row-query').value = query;
  element('course-row-search').listeners.submit({preventDefault() {}});
};
submit('HW1');
assert.equal(cards.length, 1);
assert.equal(cards[0].id, 'ml2019-hw1-pm25');
assert.equal(cards[0].meta[0], '作業');
assert.equal(cards[0].href, '#/lesson/ml2019-hw1-pm25?section=task');
assert.equal(element('course-row-count').textContent, '1 篇講義 · 1 個課程入口');
assert.ok(latestUrl.includes('q=HW1'));
cards = [];
buttons.find(button => button.dataset.courseKind === 'assignment').listeners.click();
assert.equal(cards.length, 1, 'category and text filters use the same entries');
submit('');
assert.equal(cards.length, entries.filter(entry => entry.kind === 'assignment' && entry.lesson).length);
assert.equal((element('course-rows').innerHTML.match(/<li\b/g) || []).length, assignmentEntries.length);
assert.equal(cards.length, 8, 'all eight 2019 homeworks render as local lessons');
assert.equal(cards.find(card => card.id === 'ml2019-hw6-malicious-comments').href, '#/lesson/ml2019-hw6-malicious-comments?section=task');
assert.ok(cards.every(card => card.meta[0] === '作業'));
checks.push('rendered cards, category badges, result counts and query URL agree after combined filtering');

const activityRows = production.items.filter(row => row.status === 'blocked' &&
  !(row.entry_lesson_ids ?? row.ready_lesson_ids ?? []).some(id => context.byId.has(id)));
assert.ok(activityRows.length > 0, 'blocked activities remain visible');
const activityDocument = fs.readFileSync(path.join(ROOT, 'docs/source-gaps.html'), 'utf8');
for (const row of activityRows) {
  assert.ok(activityDocument.includes('id="item-' + row.id + '"'), row.id + ' has a local activity record');
}
const fixtureCourse = {id:'entry-fallback-fixture', title:'Fallback fixture', url:'https://example.org/course/'};
const originalItems = production.items;
production.items = [
  ...activityRows.map(row => ({...row, courses:[fixtureCourse.id]})),
  {id:'external-assignment-fixture', courses:[fixtureCourse.id], title:'Fixture lecture',
    categories:['lecture'], ready_lesson_ids:['seq2seq-2018'], status:'blocked',
    links:[
      {url:'https://example.org/lecture/', title:'Lecture', role:'lecture', lesson_ids:['seq2seq-2018']},
      {url:'https://example.org/hw99/', title:'HW99：外部作業', role:'assignment', lesson_ids:[]}
    ]}
];
context.courseById.set(fixtureCourse.id, fixtureCourse);
cards = [];
context.renderCourse(fixtureCourse.id, new URLSearchParams('kind=assignment&q=HW99'));
assert.equal(cards.length, 0);
assert.equal((element('course-rows').innerHTML.match(/<li\b/g) || []).length, 1);
assert.ok(element('course-rows').innerHTML.includes('href="https://example.org/hw99/"'));
assert.ok(element('course-rows').innerHTML.includes('開啟原始作業'));
assert.ok(!element('course-rows').innerHTML.includes('docs/source-gaps.html'));
checks.push('an assignment without a local lesson keeps its own external source, including on a blocked parent row');
cards = [];
context.renderCourse(fixtureCourse.id);
for (const row of activityRows) {
  assert.ok(element('course-rows').innerHTML.includes('href="docs/source-gaps.html#item-' + row.id + '"'), row.id);
}
assert.equal((element('course-rows').innerHTML.match(/查看活動紀錄/g) || []).length, activityRows.length);
production.items = originalItems;
context.courseById.delete(fixtureCourse.id);
checks.push('all blocked activities open their specific local records without changing production status');

const forCourse = id => Array.from(context.courseEntriesForRows(production.items.filter(row => (row.courses || []).includes(id))));
assert.equal(context.courseEntryMatches({searchText:'Chapter 50', assignmentText:''}, 'Chapter 5'), false, 'chapter-number boundaries remain exact');
const linear2023 = forCourse('la2023-fall');
for (const [query, rowId, section] of [
  ['6-2', 'la2023-fall-t05-r019', 'entrywise-laws'],
  ['16-2', 'la2023-fall-t05-r052', 'rank-example-three-copies'],
  ['26-2', 'la2023-fall-t06-r005', 'columns-use-the-column-of-coefficients']
]) {
  const matches = linear2023.filter(entry => context.courseEntryMatches(entry, query));
  assert.deepEqual(matches.map(entry => entry.row.id), [rowId], 'numeric source segment: ' + query);
  assert.equal(matches[0].section, section);
}
assert.equal(linear2023.filter(entry => context.courseEntryMatches(entry, '６－２'))[0].row.id, 'la2023-fall-t05-r019');
assert.equal(linear2023.filter(entry => context.courseEntryMatches(entry, '6-2 Properties of Matrix')).length, 1);
for (const alias of ['16-2', '26-2', '6-20', '6-2-1', '2019-6-2', '6-2.1']) {
  assert.equal(context.courseEntryMatches({searchText:alias, segmentText:alias, assignmentText:''}, '6-2'), false, 'exact segment boundary: ' + alias);
}
assert.equal(context.courseEntryMatches({searchText:'Properties of Matrix 6-2', segmentText:'Properties of Matrix', assignmentText:''}, '6-2'), false, 'dates and incidental book metadata do not act as source segment numbers');
checks.push('numeric official source labels remain searchable, with exact boundaries and fullwidth support');
const standard = linear2023.filter(entry => context.courseEntryMatches(entry, 'Standard Vector'));
assert.equal(standard.length, 1, 'official topic name selects its own entry');
assert.equal(standard[0].row.id, 'la2023-fall-t05-r027');
assert.equal(standard[0].lesson.id, 'linear-combination-systems-2021');
assert.equal(standard[0].row.lesson_sections[standard[0].lesson.id], 'column-probe');
checks.push('2023 Standard Vector is searchable by its official name and keeps the exact chapter');
const pageRankRows = new Set(Array.from({length:9}, (_, index) => 'la2023-fall-t09-r' + String(index + 44).padStart(3, '0')));
const pageRankLectures = linear2023.filter(entry => pageRankRows.has(entry.row.id));
assert.equal(pageRankLectures.length, 9);
assert.ok(pageRankLectures.every(entry => entry.kind === 'lecture'));
assert.equal(linear2023.filter(entry => entry.kind === 'assignment' && entry.lesson?.id === 'pagerank-homework-2021').length, 1);

assert.equal(new Set(pageRankLectures.map(entry => entry.title)).size, 9);
assert.ok(pageRankLectures.every(entry => entry.title.startsWith('PageRank:') && entry.summary === ''));
assert.ok(pageRankLectures.find(entry => entry.row.id.endsWith('r052')).title.includes('Power Method'));
const eigenExamples = linear2023.filter(entry => ['la2023-fall-t09-r028','la2023-fall-t09-r032'].includes(entry.row.id));
assert.equal(new Set(eigenExamples.map(entry => entry.title)).size, 2);
assert.ok(eigenExamples.every(entry => entry.title !== 'Example' && entry.title !== entry.lesson.title));
const projectionMatrices = linear2023.filter(entry => ['la2023-fall-t10-r027','la2023-fall-t10-r029'].includes(entry.row.id));
assert.equal(projectionMatrices.length, 2);
assert.equal(new Set(projectionMatrices.map(entry => entry.title)).size, 2);
assert.ok(projectionMatrices.every(entry => entry.title !== 'Orthogonal Projection Matrix'));
const projectionReviews = forCourse('la2022-fall').filter(entry => ['la2022-fall-t02-r008','la2022-fall-t02-r009'].includes(entry.row.id) && entry.lesson?.id === 'orthogonal-projection-2016');
assert.equal(projectionReviews.length, 2);
assert.equal(new Set(projectionReviews.map(entry => entry.title)).size, 2);
const originalReviewMatches = forCourse('la2022-fall').filter(entry => context.courseEntryMatches(entry, 'Review Orthogonal Projection'));
assert.equal(originalReviewMatches.length, 2, 'original multi-book tutorial name remains searchable');
assert.ok(originalReviewMatches.every(entry => entry.row.id === 'la2022-fall-t02-r008' && entry.kind === 'tutorial'));
checks.push('named segments have distinct topic headings and generic examples use their actual chapter names');

const shared2023 = entries.find(entry => entry.row.id === 'ml2019-spring-t01-r013' && entry.lesson?.id === 'face-anomaly-latent-workshop-2023');
assert.equal(shared2023.kind, 'lecture');
assert.equal(context.courseEntryMatches(shared2023, 'HW8'), false);
checks.push('shared homework-titled lessons keep the source lecture role in PageRank and 2019 Unsupervised Learning');
const machine2020 = forCourse('ml2020-spring');
for (const query of ['HW1', 'hw 1', 'Homework 1']) {
  const matches = machine2020.filter(entry => context.courseEntryMatches(entry, query));
  assert.deepEqual(matches.map(entry => entry.lesson?.id), ['regression-air-quality-2020-workshop']);
  assert.equal(matches[0].kind, 'assignment');
  assert.equal(matches[0].row.number, 'HW1');
}
checks.push('2020 HW1 is found by the original assignment number even without HW1 in the lesson title');
context.courseById.set('la2023-fall', {id:'la2023-fall', title:'線性代數 2023 秋', url:'https://speech.ee.ntu.edu.tw/~hylee/la/2023-fall.php'});
cards = [];
context.renderCourse('la2023-fall', new URLSearchParams('q=Standard+Vector'));
assert.equal(cards.length, 1);
assert.equal(cards[0].href, '#/lesson/linear-combination-systems-2021?section=column-probe');
assert.equal(element('course-row-count').textContent, '1 篇講義 · 1 個課程入口');
checks.push('rendered original-name search agrees with counts and the linked chapter');
cards = [];
context.renderCourse('la2023-fall', new URLSearchParams('q=6-2'));
assert.equal(cards.length, 1);
assert.equal(cards[0].href, '#/lesson/vectors-matrices-products-2016?section=entrywise-laws');
assert.equal(element('course-row-count').textContent, '1 篇講義 · 1 個課程入口');
assert.ok(latestUrl.includes('q=6-2'));
checks.push('rendered numeric segment search resolves to its own source chapter and count');


for (const year of [2021, 2022, 2023]) {
  const courseEntries = forCourse('la' + year + '-fall');
  for (const [query, lessonId, section] of [
    ['Power Method', 'pagerank-homework-2021', 'power-iteration'],
    ['Inverse of Matrix - Matrix Transpose', 'matrix-inverse-2016', 'inverse-and-transpose'],
    ['Determinant - Cofactor Expansion', 'determinants-2016', 'expand-along-any-row-or-column'],
    ['Orthogonal Complement', 'orthogonal-projection', 'orthogonal-complement']
  ]) {
    const match = courseEntries.find(entry => entry.lesson?.id === lessonId && entry.row.title.replace(/\s+/g, ' ').includes(query));
    assert.ok(match, year + ': ' + query);
    assert.equal(match.section, section, year + ': ' + query);
  }
  for (const query of ['Power Method', 'PageRank: Power Method (optional)']) {
    const matches = courseEntries.filter(entry => context.courseEntryMatches(entry, query));
    assert.equal(matches.length, 1, year + ': exact original topic search: ' + query);
    assert.equal(matches[0].section, 'power-iteration');
    assert.equal(matches[0].kind, 'lecture');
  }
  for (const query of ['Chapter 5', 'chapter5', 'Chapter 05', 'Ｃｈａｐｔｅｒ ５']) {
    const chapterFive = courseEntries.filter(entry => context.courseEntryMatches(entry, query));
    assert.equal(chapterFive.length, 1, year + ': named chapter search: ' + query);
    assert.equal(chapterFive[0].section, 'common-basis-question');
  }
  const assignment = courseEntries.find(entry => entry.kind === 'assignment' && entry.lesson?.id === 'pagerank-homework-2021');
  assert.equal(assignment.section, year === 2023 ? 'p2023-start' : 'assignment-target');
}
checks.push('2021–2023 original lecture segments and PageRank homework open their matching chapters');
checks.push('full official topic names and Power Method search return only their own segment across 2021–2023');

for (const year of [2021, 2022, 2023]) {
  const courseEntries = forCourse('la' + year + '-fall');
  for (const [rowSuffix, lessonId, section] of [
    [year === 2021 ? 't02-r021' : 't09-r043', 'eigenvalue-polynomial-exercises-2021', 'q81-polynomial'],
    [year === 2021 ? 't02-r022' : 't09-r066', 'eigenbasis-diagonalization-exercises-2021', 'similarity-question'],
    [year === 2021 ? 't02-r023' : 't09-r067', 'eigenbasis-diagonalization-exercises-2021', 'common-basis-question']
  ]) {
    const matches = courseEntries.filter(entry => entry.row.id === 'la' + year + '-fall-' + rowSuffix);
    assert.equal(matches.length, 1, year + ': ' + rowSuffix + ' keeps its own topic');
    assert.equal(matches[0].lesson.id, lessonId);
    assert.equal(matches[0].section, section);
    assert.equal(context.courseEntryMatches(matches[0], matches[0].row.title), true);
  }
  const exercise = courseEntries.find(entry => entry.row.id === 'la' + year + '-fall-' + (year === 2021 ? 't02-r013' : 't07-r031') && entry.lesson?.id === 'basis-direct-sum-exercises-2021');
  assert.equal(exercise.section, 'column-product', '4.3 starts at its own problem, after the 4.2 basis exercises');
}
checks.push('shared recordings preserve distinct 5.2, 5.3 and Chapter 5 entries, and 4.3 starts at its own exercise');


cards = [];
context.renderCourse('la2023-fall', new URLSearchParams('kind=lecture&q=PageRank'));
assert.equal(cards.length, 9);
assert.ok(cards.every(card => card.summary === '' && card.meta.every(text => !String(text).includes('分鐘'))));
assert.equal(new Set(cards.map(card => card.title)).size, 9);
checks.push('section cards omit the full-book duration and repeated long summary');

const sectionsByLesson = new Map();
let checkedSections = 0;
for (const row of production.items) {
  for (const [lessonId, section] of Object.entries(row.lesson_sections || {})) {
    if (!section) continue;
    if (!sectionsByLesson.has(lessonId)) {
      const lesson = JSON.parse(fs.readFileSync(path.join(ROOT, 'content/lessons', lessonId + '.json'), 'utf8'));
      sectionsByLesson.set(lessonId, new Set(lesson.sections.map(section => section.id)));
    }
    assert.ok(sectionsByLesson.get(lessonId).has(section), row.id + ': ' + lessonId + '#' + section);
    checkedSections++;
  }
}
assert.ok(checkedSections > 1000, 'the course keeps the complete curated chapter map');
checks.push('every authored course chapter exists in its actual lesson');

console.log(JSON.stringify({ok:true, course:course.id, entries:entries.length, checks}, null, 2));
