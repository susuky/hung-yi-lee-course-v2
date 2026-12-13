'use strict';
const assert = require('node:assert/strict');
const path = require('node:path');
const local = process.argv[2];
const Engine = require(local || '../../course/assets/ui/study-engine.js');
const checks = [];
function check(name, run) { run(); checks.push(name); }
const question = {question: '更新參數時，哪個方向讓局部 loss 下降？', section_id: 'gradient',
  options: ['梯度方向', '負梯度方向', '固定不動'], answer: 1};
const lesson = {id: 'gradient', title: '梯度下降', minutes: 60, sections: [
  {id: 'model', title: '模型與損失'}, {id: 'gradient', title: '計算梯度'}, {id: 'update', title: '更新參數'}],
  exercises: [question], prerequisites: []};
const state = Engine.normalize({notes: {gradient: '原筆記'}, completed: {old: true}, positions: {gradient: 83}});

check('既有筆記、閱讀進度及完成狀態可沿用', () => {
  assert.equal(state.notes.gradient, '原筆記'); assert.equal(state.positions.gradient, 83);
  assert.equal(state.completed.old, true); assert.equal(state.version, 2);
});
check('首次答對保存選項與歷史，隔天複習', () => {
  const result = Engine.recordAnswer(state, lesson, question, 1, '2026-12-06T10:00:00Z');
  assert.equal(result.selected, 1); assert.equal(result.correct, true); assert.equal(result.history.length, 1);
  assert.equal(result.due, '2026-12-07'); assert.equal(result.interval, 1);
  assert.equal(Engine.lessonMastery(state, lesson, '2026-12-06').mastered, 0);
});
check('序列化後，作答紀錄仍可還原', () => {
  const restored = Engine.normalize(JSON.parse(JSON.stringify(state)));
  assert.deepEqual(restored.attempts, state.attempts);
  assert.equal(Engine.dueReviews(restored, [lesson], '2026-12-07').length, 1);
});
check('同一天重試不增加間隔', () => {
  for (let i = 1; i <= 5; i++) Engine.recordAnswer(state, lesson, question, 1, `2026-12-06T10:00:0${i}Z`);
  const result = state.attempts[Engine.quizKey(lesson.id, question)];
  assert.equal(result.interval, 1); assert.equal(result.streak, 1); assert.equal(result.history.length, 6);
});
check('到期日首次答對才增加間隔', () => {
  const result = Engine.recordAnswer(state, lesson, question, 1, '2026-12-07T10:00:00Z');
  assert.equal(result.interval, 3); assert.equal(result.due, '2026-12-10');
  assert.equal(Engine.lessonMastery(state, lesson, '2026-12-07').mastered, 1);
});
check('提前自選練習不加速間隔', () => {
  const result = Engine.recordAnswer(state, lesson, question, 1, '2026-12-08T10:00:00Z');
  assert.equal(result.interval, 3); assert.equal(result.due, '2026-12-10'); assert.equal(result.streak, 2);
});
check('答錯後重新建立掌握度', () => {
  let result = Engine.recordAnswer(state, lesson, question, 0, '2026-12-10T10:00:00Z');
  assert.equal(result.streak, 0); assert.equal(result.due, '2026-12-11');
  result = Engine.recordAnswer(state, lesson, question, 1, '2026-12-10T11:00:00Z');
  assert.equal(result.correct, true); assert.equal(result.streak, 0); assert.equal(result.firstAttemptCorrect, false);
  assert.equal(Engine.lessonMastery(state, lesson, '2026-12-10').mastered, 0);
});
check('顯式題目 ID 在題目順序改變後保持一致', () => {
  assert.equal(Engine.quizKey('a', {...question, id: 'q1'}), Engine.quizKey('a', {...question, id: 'q1', question: '修訂題目'}));
  assert.equal(Engine.quizKey('a', question), Engine.quizKey('a', {...question, extra: true}));
});
check('無效選項不記入作答紀錄', () => {
  const n = Object.keys(state.attempts).length;
  assert.throws(() => Engine.recordAnswer(state, lesson, question, 8));
  assert.equal(Object.keys(state.attempts).length, n);
});
check('閱讀單元完成與答題掌握度分開', () => {
  const s = Engine.normalize({});
  Engine.completeUnit(s, lesson.id, 'model', '2026-12-06');
  assert.equal(Engine.unitDone(s, lesson.id, 'model'), true);
  assert.equal(Engine.lessonMastery(s, lesson).answered, 0);
  assert.equal(Engine.lessonRead(s, lesson), false);
});
check('單元按來源分組涵蓋所有章節', () => {
  const units = Engine.unitsFor(lesson, 25);
  assert.deepEqual(units.flatMap(unit => unit.sectionIds), ['model', 'gradient', 'update']);
  assert.equal(units.reduce((total, unit) => total + unit.minutes, 0), 60);
});
check('優先使用教材建置的單元', () => {
  const enriched = {...lesson, studyUnits: [{id: 'core', title: '一步更新', minutes: 20,
    sectionIds: ['model', 'gradient'], exerciseIndices: [0], objectives: ['算出梯度']}]};
  const [unit] = Engine.unitsFor(enriched);
  assert.equal(unit.exerciseKeys[0], Engine.quizKey(lesson.id, question));
  assert.equal(unit.objective, '算出梯度');
});
check('每日計畫優先安排到期題目', () => {
  const plan = Engine.dailyPlan(state, [lesson], ['gradient'], {minutes: 30, now: '2026-12-11'});
  assert.equal(plan.tasks[0].kind, 'review'); assert.equal(plan.tasks[0].exerciseIndex, 0);
  assert.equal(plan.tasks[1].kind, 'study'); assert.equal(plan.tasks[1].unitId, 'model');
});
check('只載入目錄也能顯示複習題目', () => {
  const summary = {id: lesson.id, title: lesson.title, unitCount: 3};
  const [review] = Engine.dueReviews(state, [summary], '2026-12-11');
  assert.equal(review.question, question.question); assert.equal(review.exerciseIndex, 0);
  assert.equal(review.exercise, undefined);
});
check('先備知識排序先學依賴再學目標', () => {
  const a = {id: 'a', title: '基礎', prerequisites: [], firstUnit: {id: 'a1', minutes: 20}};
  const b = {id: 'b', title: '應用', prerequisites: ['a'], firstUnit: {id: 'b1', minutes: 20}};
  const s = Engine.normalize({});
  assert.deepEqual(Engine.prerequisiteOrder([a, b], ['b']).ids, ['a', 'b']);
  assert.equal(Engine.dailyPlan(s, [a, b], ['b']).tasks[0].lessonId, 'a');
  Engine.setLessonComplete(s, 'a', true);
  assert.equal(Engine.dailyPlan(s, [a, b], ['b']).tasks[0].lessonId, 'b');
});
check('依賴循環回報且計畫不重複', () => {
  const result = Engine.prerequisiteOrder([{id: 'a', prerequisites: ['b']}, {id: 'b', prerequisites: ['a']}], ['a']);
  assert.deepEqual(result.cycles, [['a', 'b', 'a']]); assert.equal(new Set(result.ids).size, 2);
});
check('下一單元未載入時明確要求載入正文', () => {
  const s = Engine.normalize({});
  const summary = {id: 'a', title: '基礎', unitCount: 2, firstUnit: {id: 'a1', minutes: 20}, prerequisites: []};
  Engine.completeUnit(s, 'a', 'a1');
  const plan = Engine.dailyPlan(s, [summary], ['a']);
  assert.equal(plan.tasks[0].unitId, null); assert.equal(plan.tasks[0].needsLesson, true);
});
check('版本一筆記可匯入，原來同篇內容保留為衝突', () => {
  const incoming = {version: 1, notes: {gradient: '另一台筆記', other: '新筆記'}, completed: {other: true}, positions: {other: 42}};
  const {state: merged, conflicts} = Engine.importState(state, incoming);
  assert.equal(merged.notes.gradient, '原筆記'); assert.equal(merged.notes.other, '新筆記');
  assert.equal(conflicts.length, 1); assert.equal(conflicts[0].incoming, '另一台筆記');
  assert.equal(merged.completed.other, true); assert.equal(merged.positions.other, 42);
  Engine.resolveConflict(merged, 0, 'both', '2026-12-11');
  assert.match(merged.notes.gradient, /原筆記/); assert.match(merged.notes.gradient, /另一台筆記/);
});
check('衝突匯入重試不產生重複副本', () => {
  const incoming = {version: 1, notes: {gradient: '衝突內容'}};
  const first = Engine.importState(state, incoming).state;
  const second = Engine.importState(first, incoming).state;
  assert.equal(second.noteConflicts.length, first.noteConflicts.length);
});
check('段落筆記與螢光筆可匯出並還原', () => {
  const s = Engine.normalize({});
  Engine.setSectionNote(s, 'gradient', 'gradient', '偏微分保留其他變數', '2026-12-06');
  Engine.addHighlight(s, 'gradient', 'gradient', '沿負梯度方向移動', '2026-12-06');
  Engine.toggleBookmark(s, 'gradient', 'gradient', '計算梯度', '2026-12-06');
  const result = Engine.importState({}, JSON.stringify(Engine.exportState(s, '2026-12-06'))).state;
  assert.equal(result.sectionNotes['gradient::gradient'], '偏微分保留其他變數');
  assert.equal(result.highlights['gradient::gradient'][0].text, '沿負梯度方向移動');
  assert.equal(result.bookmarks['gradient::gradient'].active, true);
});
check('段落筆記衝突同樣保留兩份內容', () => {
  const a = Engine.normalize({}), b = Engine.normalize({});
  Engine.setSectionNote(a, 'a', 'x', '甲', '2026-12-06'); Engine.setSectionNote(b, 'a', 'x', '乙', '2026-12-07');
  const merged = Engine.mergeState(a, b).state;
  assert.equal(merged.sectionNotes['a::x'], '甲'); assert.equal(merged.noteConflicts[0].incoming, '乙');
});
check('兩分頁作答合併保留歷史，排程按首次嘗試重算', () => {
  const a = Engine.normalize({}), b = Engine.normalize({});
  Engine.recordAnswer(a, lesson, question, 0, '2026-12-06T10:00:00Z');
  Engine.recordAnswer(b, lesson, question, 1, '2026-12-06T10:01:00Z');
  const merged = Engine.mergeState(a, b).state;
  const result = merged.attempts[Engine.quizKey(lesson.id, question)];
  assert.equal(result.history.length, 2); assert.equal(result.correct, true); assert.equal(result.streak, 0);
  assert.equal(Engine.mergeState(merged, b).state.attempts[result.key].history.length, 2);
});
check('取消收藏會同步到較舊的副本', () => {
  const a = Engine.normalize({}); Engine.toggleBookmark(a, 'a', '', 'A', '2026-12-06');
  const b = JSON.parse(JSON.stringify(a)); Engine.toggleBookmark(b, 'a', '', 'A', '2026-12-07');
  assert.equal(Engine.mergeState(a, b).state.bookmarks['a::'].active, false);
});
check('較新的取消讀完狀態會保留', () => {
  const a = Engine.normalize({}), b = Engine.normalize({});
  Engine.setLessonComplete(a, 'a', true, '2026-12-06'); Engine.setLessonComplete(b, 'a', false, '2026-12-07');
  assert.equal(Engine.mergeState(a, b).state.completed.a, false);
});
check('匯入不抹除目前已清空的筆記', () => {
  const a = Engine.normalize({}); Engine.setLessonNote(a, 'a', '', '2026-12-07');
  const {state: merged, conflicts} = Engine.importState(a, {version: 1, notes: {a: '舊筆記'}});
  assert.equal(merged.notes.a, ''); assert.equal(conflicts[0].incoming, '舊筆記');
});
check('日期跨月份及閏年排程正確', () => {
  assert.equal(Engine.addDays('2028-02-28', 1), '2028-02-29');
  assert.equal(Engine.addDays('2026-12-31', 1), '2027-01-01');
});
check('學習時間與路線偏好可匯入還原', () => {
  const s = Engine.normalize({}); Engine.setPreferences(s, {minutes: 15, route: 'foundations'}, '2026-12-06');
  const restored = Engine.importState({}, Engine.exportState(s)).state;
  assert.equal(restored.preferences.minutes, 15); assert.equal(restored.preferences.route, 'foundations');
});
check('較新的閱讀位置及路線能跨分頁合併', () => {
  const a = Engine.normalize({}), b = Engine.normalize({});
  Engine.setReadingPosition(a, 'a', 90, 'foundations', '2026-12-06');
  Engine.setReadingPosition(b, 'a', 190, 'foundations', '2026-12-07');
  const restored = Engine.mergeState(a, b).state;
  assert.equal(restored.positions.a, 190); assert.equal(restored.lastLesson, 'a'); assert.equal(restored.lastRoute, 'foundations');
});
check('15 分鐘無複習時以 timebox 開始較長單元', () => {
  const s = Engine.normalize({});
  const l = {...lesson, studyUnits: [{id: 'core', title: '一步更新', minutes: 25, sectionIds: ['gradient']}]};
  const plan = Engine.dailyPlan(s, [l], [l.id], {minutes: 15, now: '2026-12-06'});
  assert.equal(plan.minutes, 15); assert.equal(plan.tasks.length, 1);
  assert.equal(plan.tasks[0].minutes, 15); assert.equal(plan.tasks[0].fullMinutes, 25);
  assert.equal(plan.tasks[0].partial, true); assert.equal(Engine.unitDone(s, l.id, 'core'), false);
});
check('15 分鐘含複習時剩餘時間仍能開始新單元', () => {
  const s = Engine.normalize({}); Engine.recordAnswer(s, lesson, question, 0, '2026-12-06T10:00:00Z');
  const l = {...lesson, studyUnits: [{id: 'core', title: '一步更新', minutes: 25, sectionIds: ['gradient']}]};
  const plan = Engine.dailyPlan(s, [l], [l.id], {minutes: 15, now: '2026-12-07'});
  assert.equal(plan.minutes, 15); assert.equal(plan.tasks[0].kind, 'review');
  assert.equal(plan.tasks[1].kind, 'study'); assert.equal(plan.tasks[1].minutes, 12);
  assert.equal(plan.tasks[1].fullMinutes, 25); assert.equal(plan.tasks[1].partial, true);
  assert.equal(Engine.unitDone(s, l.id, 'core'), false);
});
check('較新的挑戰自評與證據合併但不增加測驗掌握度', () => {
  const a = Engine.normalize({challenges: {task: {evidence: '初稿', checks: [], at: '2026-12-06T10:00:00Z'}}});
  const b = Engine.normalize({challenges: {task: {evidence: '完成推導', checks: ['量綱一致'], at: '2026-12-07T10:00:00Z'}}});
  const restored = Engine.mergeState(a, b).state;
  assert.deepEqual(restored.challenges.task, b.challenges.task);
  assert.equal(Engine.lessonMastery(restored, lesson).mastered, 0);
  assert.deepEqual(Engine.importState({}, Engine.exportState(restored)).state.challenges, b.challenges);
});
check('摘錄刪除狀態能跨分頁合併並匯出', () => {
  const a = Engine.normalize({}); Engine.addHighlight(a, 'a', 'x', '重要推導', '2026-12-06');
  const b = JSON.parse(JSON.stringify(a)); Engine.removeHighlight(b, 'a', 'x', '重要推導', '2026-12-07');
  const merged = Engine.mergeState(a, b).state;
  assert.equal(merged.highlights['a::x'][0].deleted, true);
  assert.equal(Engine.importState({}, Engine.exportState(merged)).state.highlights['a::x'][0].deleted, true);
});
check('重新摘錄可啟用已刪除內容且同步至舊分頁', () => {
  const a = Engine.normalize({}); Engine.removeHighlight(a, 'a', 'x', '重要推導', '2026-12-06');
  const b = JSON.parse(JSON.stringify(a)); Engine.addHighlight(b, 'a', 'x', '重要推導', '2026-12-07');
  const merged = Engine.mergeState(a, b).state;
  assert.equal(merged.highlights['a::x'].length, 1);
  assert.equal(merged.highlights['a::x'][0].deleted, false);
});

for (const choice of ['local','incoming','both']) check('已解決的筆記版本不被舊分頁帶回：'+choice, () => {
  const a=Engine.normalize({}),b=Engine.normalize({});
  Engine.setLessonNote(a,'a','版本 A','2026-12-06T10:00:00Z');
  Engine.setLessonNote(b,'a','版本 B','2026-12-06T10:00:01Z');
  const pending=Engine.mergeState(a,b).state;
  const resolved=JSON.parse(JSON.stringify(pending));
  Engine.resolveConflict(resolved,0,choice,'2026-12-06T10:00:02Z');
  const expected=resolved.notes.a;
  for (const [left,right] of [[resolved,pending],[pending,resolved]]) {
    const merged=Engine.mergeState(left,right).state;
    assert.equal(merged.notes.a,expected);assert.equal(merged.noteConflicts.length,0);
    assert.equal(Engine.mergeState(merged,pending).state.noteConflicts.length,0);
  }
});
check('衝突解決後新的不同編輯仍保留兩個版本', () => {
  const a=Engine.normalize({}),b=Engine.normalize({});
  Engine.setLessonNote(a,'a','版本 A','2026-12-06T10:00:00Z');
  Engine.setLessonNote(b,'a','版本 B','2026-12-06T10:00:01Z');
  const pending=Engine.mergeState(a,b).state,resolved=JSON.parse(JSON.stringify(pending));
  Engine.resolveConflict(resolved,0,'local','2026-12-06T10:00:02Z');
  Engine.setLessonNote(pending,'a','新段落 C','2026-12-06T10:00:03Z');
  const merged=Engine.mergeState(resolved,pending).state;
  assert.equal(merged.notes.a,'版本 A');assert.equal(merged.noteConflicts.length,1);
  assert.equal(merged.noteConflicts[0].incoming,'新段落 C');
});
check('匯入還原精確單元與段落標題', () => {
  const s=Engine.normalize({lastLesson:'a',lastRoute:'foundations',lastUnit:'gradient',sectionLabels:{'a::gradient':'梯度的方向'}});
  const restored=Engine.importState({},Engine.exportState(s)).state;
  assert.equal(restored.lastUnit,'gradient');assert.equal(restored.sectionLabels['a::gradient'],'梯度的方向');
});
check('錯誤 JSON 提供可操作的中文訊息', () => {
  assert.throws(()=>Engine.importState({},'{invalid json'),/JSON 格式不正確/);
});

check('60分鐘計畫依序安排多個單元並用完時間',()=>{
  const l={...lesson,sections:[{id:'x'}],units:[1,2,3].map(i=>({id:'u'+i,title:'單元'+i,minutes:25,sectionIds:['x']}))};
  const plan=Engine.dailyPlan({},[l],[l.id],{minutes:60});
  assert.equal(plan.minutes,60);assert.deepEqual(plan.tasks.map(task=>task.unitId),['u1','u2','u3']);
  assert.deepEqual(plan.tasks.map(task=>task.minutes),[25,25,10]);assert.equal(plan.tasks[2].partial,true);
});
check('已完成的單元不重排，較短課程可接到下一課',()=>{
  const a={id:'a',title:'A',sections:[{id:'x'}],units:[{id:'a1',minutes:10},{id:'a2',minutes:10}],prerequisites:[]};
  const b={id:'b',title:'B',sections:[{id:'x'}],units:[{id:'b1',minutes:20}],prerequisites:['a']};
  const s=Engine.normalize({});Engine.completeUnit(s,'a','a1');
  const plan=Engine.dailyPlan(s,[a,b],['b'],{minutes:30});
  assert.equal(plan.minutes,30);assert.deepEqual(plan.tasks.map(task=>task.unitId),['a2','b1']);
});
check('目錄不足以安排下一單元時請求正文，已知單元保持順序',()=>{
  const a={id:'a',title:'A',unitCount:3,firstUnit:{id:'a1',minutes:20},prerequisites:[]};
  const plan=Engine.dailyPlan({},[a],['a'],{minutes:60});
  assert.equal(plan.tasks[0].unitId,'a1');assert.equal(plan.tasks[1].unitId,null);assert.equal(plan.tasks[1].needsLesson,true);
});

check('同毫秒兩個編輯者的筆記保留兩個分支',()=>{
  const a=Engine.normalize({notes:{x:'基底'}}),b=Engine.normalize({notes:{x:'基底'}});
  Engine.setLessonNote(a,'x','A內容','2026-12-06T10:00:00Z','tab-a');
  Engine.setLessonNote(b,'x','B內容','2026-12-06T10:00:00Z','tab-b');
  const merged=Engine.mergeState(a,b).state;
  assert.equal(merged.notes.x,'A內容');assert.equal(merged.noteConflicts.length,1);
  assert.equal(merged.noteConflicts[0].incoming,'B內容');
  const replay=Engine.mergeState(merged,Engine.mergeState(b,a).state);
  assert.equal(replay.state.noteConflicts.length,1);assert.equal(replay.conflicts.length,0);
});
check('順序接續編輯會自動合併而原樣舊版本不會覆蓋',()=>{
  const a=Engine.normalize({});Engine.setLessonNote(a,'x','A內容','2026-12-06T10:00:00Z','tab-a');
  const b=JSON.parse(JSON.stringify(a));Engine.setLessonNote(b,'x','A內容；B補充','2026-12-06T10:00:01Z','tab-b');
  let merged=Engine.mergeState(a,b).state;
  assert.equal(merged.notes.x,'A內容；B補充');assert.equal(merged.noteConflicts.length,0);
  Engine.setLessonNote(merged,'x','A內容；B補充；再編輯','2026-12-06T10:00:02Z','tab-b');
  merged=Engine.mergeState(merged,a).state;
  assert.equal(merged.notes.x,'A內容；B補充；再編輯');assert.equal(merged.noteConflicts.length,0);
});
check('段落筆記同步也辨識並行編輯且解決版本可傳回',()=>{
  const a=Engine.normalize({}),b=Engine.normalize({});
  Engine.setSectionNote(a,'x','s','A','2026-12-06T10:00:00Z','tab-a');
  Engine.setSectionNote(b,'x','s','B','2026-12-06T10:00:00Z','tab-b');
  const pending=Engine.mergeState(a,b).state,resolved=JSON.parse(JSON.stringify(pending));
  Engine.resolveConflict(resolved,0,'both','2026-12-06T10:00:01Z','tab-a');
  const merged=Engine.mergeState(pending,resolved).state;
  assert.equal(merged.noteConflicts.length,0);assert.match(merged.sectionNotes['x::s'],/A/);assert.match(merged.sectionNotes['x::s'],/B/);
});

console.log(JSON.stringify({ok: true, count: checks.length, checks}, null, 2));
