'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const ROOT = path.resolve(__dirname, '..', '..', 'course');
const sources = ['data/reasoning-cases.js', 'assets/ui/gallery.js', 'assets/ui/reasoning.js'].map(file => [file, fs.readFileSync(path.join(ROOT, file), 'utf8')]);
const KEY = 'hylee-reasoning-v1';
const clone = value => JSON.parse(JSON.stringify(value));
function store(records = {}) {
  return {values: new Map([[KEY, JSON.stringify(records)]]), writes: 0, failWrites: false};
}
function records(shared) {return JSON.parse(shared.values.get(KEY) || '{}');}
function session(shared, id = 'gradient-step') {
  const context = {window: {}, document: {title: ''}, location: {hash: ''}, localStorage: {
    getItem: key => shared.values.get(key) ?? null,
    setItem: (key, value) => {if (shared.failWrites) throw new Error('quota'); shared.writes++; shared.values.set(key, String(value));}
  }};
  vm.createContext(context);
  for (const [filename, source] of sources) vm.runInContext(source, context, {filename});
  const lab = context.window.ReasoningLab, challenge = lab.cases().find(item => item.id === id);
  const snapshot = records(shared)[id] || {stages: {}};
  const stages = challenge.stages.map((stage, index) => {
    const saved = snapshot.stages[index] || {values: {}, reason: ''};
    const inputs = Object.fromEntries(stage.fields.map(field => [field.id, {dataset: {reasoningInput: field.id}, value: saved.values[field.id] || '', attributes: {}, setAttribute(name, value) {this.attributes[name] = value;}}]));
    const note = {value: saved.reason, selectionStart: 0, selectionEnd: 0, setSelectionRange(start, end) {this.selectionStart = start; this.selectionEnd = end;}};
    const feedback = {innerHTML: '', className: ''}, status = {textContent: ''}, savedStatus = {textContent: ''};
    const section = {querySelector: () => status};
    const form = {
      dataset: {reasoningForm: String(index)}, closest: () => section,
      querySelectorAll: () => Object.values(inputs),
      querySelector(selector) {
        if (selector === 'textarea') return note;
        if (selector === '.reasoning-feedback') return feedback;
        if (selector === '.reasoning-save-status') return savedStatus;
        const match = selector.match(/^\[data-reasoning-input="([^"]+)"\]$/);
        return match ? inputs[match[1]] : null;
      }
    };
    for (const input of Object.values(inputs)) {input.closest = () => form; input.matches = selector => selector === '[data-reasoning-input]';}
    note.closest = () => form; note.matches = () => false;
    return {inputs, note, feedback, status, savedStatus, form};
  });
  const handlers = {}, overall = {textContent: ''}, download = {addEventListener() {}};
  const view = {addEventListener(type, handler) {handlers[type] = handler;}, querySelector: selector => selector === '.reasoning-overall' ? overall : selector === '.reasoning-download' ? download : null};
  const root = {innerHTML: '', querySelector: selector => selector === '.reasoning-view' ? view : null};
  lab.render(root, {caseId: id});
  return {
    lab, challenge, stages, root, overall,
    input(index, field, value) {const input = stages[index].inputs[field]; input.value = value; handlers.input({target: input});},
    note(index, value) {const note = stages[index].note; note.value = value; note.selectionStart = value.length; note.selectionEnd = value.length; handlers.input({target: note});},
    submit(index) {handlers.submit({target: {closest: () => stages[index].form}, preventDefault() {}});}
  };
}
function answered() {
  return {updatedAt: '2026-12-07T00:00:00.000Z', stages: {
    0: {values: {w: '4.5', loss: '2.25'}, reason: '共同基底', checked: true, attempts: 3},
    1: {values: {w: '-2.88', loss: '34.5744'}, reason: '原有第二階段', checked: true, attempts: 7}
  }};
}

// Two independently rendered pages share storage but retain different DOM snapshots.
const shared = store(), a = session(shared), b = session(shared);
assert.equal(shared.writes, 0, 'render does not rewrite storage');
a.note(0, 'A 分頁：梯度 -6，更新到 4.5。');
b.note(1, 'B 分頁：誤差倍率 -1.4，第二步 -2.88。');
let actual = records(shared)['gradient-step'];
assert.equal(actual.stages[0].reason, 'A 分頁：梯度 -6，更新到 4.5。');
assert.equal(actual.stages[1].reason, 'B 分頁：誤差倍率 -1.4，第二步 -2.88。');
assert.match(b.overall.textContent, /已寫 2 則推理/);
const reloaded = session(shared);
assert.equal(reloaded.stages[0].note.value, actual.stages[0].reason);
assert.equal(reloaded.stages[1].note.value, actual.stages[1].reason);

// Two fields of one stage merge independently; stale submits keep both and count attempts.
const numeric = store(), left = session(numeric), right = session(numeric);
left.input(0, 'w', '4.5');
right.input(0, 'loss', '2.25');
assert.deepEqual(records(numeric)['gradient-step'].stages[0].values, {w: '4.5', loss: '2.25'});
assert.equal(right.stages[0].inputs.w.value, '4.5', 'the saving form reflects the merged fields');
left.note(0, '數值與文字分開保存');
right.submit(0);
left.submit(0);
actual = records(numeric)['gradient-step'].stages[0];
assert.equal(actual.checked, true);
assert.equal(actual.attempts, 2, 'each stale tab submission increments the latest count');
assert.equal(actual.reason, '數值與文字分開保存');
assert.match(left.stages[0].feedback.innerHTML, /2\/2 個數值正確/);

// Both same-stage texts remain visible; continued edits update their existing branch.
const notes = store({'gradient-step': answered()}), first = session(notes), second = session(notes);
const otherStage = JSON.stringify(records(notes)['gradient-step'].stages[1]);
first.note(0, 'A 完整推導：梯度是 -6。');
second.note(0, 'B 完整推導：更新後 loss 是 2.25。');
actual = records(notes)['gradient-step'].stages[0];
assert.ok(actual.reason.includes('A 完整推導：梯度是 -6。'));
assert.ok(actual.reason.includes('B 完整推導：更新後 loss 是 2.25。'));
assert.equal(second.stages[0].note.value, actual.reason, 'both versions are shown in the textarea immediately');
assert.equal(second.stages[0].note.selectionStart, actual.reason.length, 'typing continues after the user text');
assert.match(second.stages[0].savedStatus.textContent, /兩份推理均已保留/);
assert.equal(actual.checked, true, 'note conflict does not invalidate correct numbers');
assert.equal(actual.attempts, 3, 'writing notes does not increment attempts');
const continued = second.stages[0].note.value + '\nB 補充：跨過最小值仍可降低 loss。';
second.note(0, continued);
assert.equal(records(notes)['gradient-step'].stages[0].reason, continued, 'continued edits do not append duplicate versions');
first.note(0, 'A 完整推導：梯度是 -6，w 更新為 4.5。');
actual = records(notes)['gradient-step'].stages[0];
assert.ok(actual.reason.includes('A 完整推導：梯度是 -6，w 更新為 4.5。'));
assert.ok(actual.reason.includes('B 補充：跨過最小值仍可降低 loss。'));
assert.equal((actual.reason.match(/A 完整推導/g) || []).length, 1, 'a known branch is updated instead of duplicated');
assert.equal(JSON.stringify(records(notes)['gradient-step'].stages[1]), otherStage, 'the other stage is unchanged');
const sameStageReload = session(notes);
assert.equal(sameStageReload.stages[0].note.value, actual.reason);
assert.match(sameStageReload.overall.textContent, /^2\/2/);

// Only an edited numeric stage loses its verification; notes and other stage remain.
sameStageReload.input(0, 'w', '0');
actual = records(notes)['gradient-step'];
assert.equal(actual.stages[0].checked, false);
assert.equal(actual.stages[0].attempts, 3);
assert.equal(actual.stages[1].checked, true);
assert.equal(actual.stages[1].attempts, 7);
assert.ok(actual.stages[0].reason.includes('B 補充'));
sameStageReload.input(0, 'w', '4.5');
sameStageReload.submit(0);
assert.equal(records(notes)['gradient-step'].stages[0].attempts, 4);

// Existing v1 backup/import retains values, both notes, checked flags and attempts.
const payload = clone(sameStageReload.lab.exportState()), restoredStore = store(), restored = session(restoredStore);
assert.equal(restored.lab.importState(payload), 1);
assert.deepEqual(records(restoredStore), payload.records);
const restoredView = session(restoredStore);
assert.equal(restoredView.stages[0].note.value, payload.records['gradient-step'].stages[0].reason);
assert.match(restoredView.overall.textContent, /^2\/2/);
const legacyStore = store(), legacy = session(legacyStore);
assert.equal(legacy.lab.importState({version: 1, records: {'gradient-step': answered()}}), 1);
assert.deepEqual(records(legacyStore)['gradient-step'], answered(), 'legacy records remain compatible');


// Two separate devices export independent backups; importing in either direction retains both stages.
function stamp(shared, time) {
  const state = records(shared); state['gradient-step'].updatedAt = time; shared.values.set(KEY, JSON.stringify(state));
}
const deviceStoreA = store(), deviceStoreB = store(), deviceA = session(deviceStoreA), deviceB = session(deviceStoreB);
deviceA.input(0, 'w', '4.5'); deviceA.input(0, 'loss', '2.25');
deviceA.note(0, '裝置 A 的第一情境推理'); deviceA.submit(0);
deviceB.input(1, 'w', '-2.88'); deviceB.input(1, 'loss', '34.5744');
deviceB.note(1, '裝置 B 的第二情境推理'); deviceB.submit(1); deviceB.submit(1);
stamp(deviceStoreA, '2026-12-07T01:00:00.000Z'); stamp(deviceStoreB, '2026-12-07T02:00:00.000Z');
const backupA = clone(deviceA.lab.exportState()), backupB = clone(deviceB.lab.exportState());
deviceA.lab.importState(backupB); deviceB.lab.importState(backupA);
for (const combined of [records(deviceStoreA), records(deviceStoreB)]) {
  assert.deepEqual(combined['gradient-step'].stages[0], backupA.records['gradient-step'].stages[0]);
  assert.deepEqual(combined['gradient-step'].stages[1], backupB.records['gradient-step'].stages[1]);
  assert.equal(combined['gradient-step'].updatedAt, '2026-12-07T02:00:00.000Z');
}
const deviceReload = session(deviceStoreA);
assert.equal(deviceReload.stages[0].note.value, '裝置 A 的第一情境推理');
assert.equal(deviceReload.stages[1].note.value, '裝置 B 的第二情境推理');
assert.match(deviceReload.overall.textContent, /^2\/2/);
const mergedDevices = clone(deviceA.lab.exportState());
deviceA.lab.importState(backupB); deviceA.lab.importState(backupA);
assert.deepEqual(clone(deviceA.lab.exportState()), mergedDevices, 'reimporting either backup changes no content or attempt count');

// Same-stage complementary fields and independent texts merge, but the new answer set needs a check.
const partialStoreA = store(), partialStoreB = store(), partialA = session(partialStoreA), partialB = session(partialStoreB);
partialA.input(0, 'w', '4.5'); partialA.note(0, '甲裝置用梯度推導'); partialA.submit(0);
partialB.input(0, 'loss', '2.25'); partialB.note(0, '乙裝置用誤差平方推導'); partialB.submit(0); partialB.submit(0);
stamp(partialStoreA, '2026-12-07T03:00:00.000Z'); stamp(partialStoreB, '2026-12-07T04:00:00.000Z');
const partialBackupA = clone(partialA.lab.exportState()), partialBackupB = clone(partialB.lab.exportState());
partialA.lab.importState(partialBackupB);
let importedStage = records(partialStoreA)['gradient-step'].stages[0];
assert.deepEqual(importedStage.values, {w: '4.5', loss: '2.25'});
assert.equal(importedStage.checked, false, 'two partial checked attempts do not mark a newly combined answer as checked');
assert.equal(importedStage.attempts, 2, 'attempt counts merge by max instead of double counting backups');
assert.ok(importedStage.reason.includes('甲裝置用梯度推導'));
assert.ok(importedStage.reason.includes('乙裝置用誤差平方推導'));
const partialMerged = clone(partialA.lab.exportState());
partialA.lab.importState(partialBackupA); partialA.lab.importState(partialBackupB);
assert.deepEqual(clone(partialA.lab.exportState()), partialMerged, 'same-stage imports are idempotent');
const checkedMerged = session(partialStoreA); checkedMerged.submit(0);
assert.equal(records(partialStoreA)['gradient-step'].stages[0].checked, true);
assert.equal(records(partialStoreA)['gradient-step'].stages[0].attempts, 3);
checkedMerged.lab.importState(partialBackupB);
assert.equal(records(partialStoreA)['gradient-step'].stages[0].checked, true, 'importing an older partial set keeps the now-verified complete answer');
assert.equal(records(partialStoreA)['gradient-step'].stages[0].attempts, 3);
const combinedBackup = clone(checkedMerged.lab.exportState());
partialB.lab.importState(combinedBackup); partialB.lab.importState(combinedBackup);
importedStage = records(partialStoreB)['gradient-step'].stages[0];
assert.equal((importedStage.reason.match(/甲裝置用梯度推導/g) || []).length, 1);
assert.equal((importedStage.reason.match(/乙裝置用誤差平方推導/g) || []).length, 1);
assert.equal(importedStage.checked, true);
assert.equal(importedStage.attempts, 3);

// A newer conflicting numeric answer replaces only that field and cannot inherit an old check.
const conflictStoreA = store({'gradient-step': answered()}), conflictStoreB = store({'gradient-step': answered()});
const conflictA = session(conflictStoreA), conflictB = session(conflictStoreB);
conflictA.note(0, '保留本機的推理文字');
conflictB.input(0, 'w', '5'); conflictB.note(0, '保留匯入的推理文字');
stamp(conflictStoreA, '2026-12-07T05:00:00.000Z'); stamp(conflictStoreB, '2026-12-07T06:00:00.000Z');
const oldCompleteBackup = clone(conflictA.lab.exportState()), newUncheckedBackup = clone(conflictB.lab.exportState());
conflictA.lab.importState(newUncheckedBackup);
importedStage = records(conflictStoreA)['gradient-step'].stages[0];
assert.deepEqual(importedStage.values, {w: '5', loss: '2.25'});
assert.equal(importedStage.checked, false);
assert.equal(importedStage.attempts, 3);
assert.ok(importedStage.reason.includes('保留本機的推理文字'));
assert.ok(importedStage.reason.includes('保留匯入的推理文字'));
assert.equal(records(conflictStoreA)['gradient-step'].stages[1].checked, true);
conflictA.lab.importState(oldCompleteBackup);
assert.equal(records(conflictStoreA)['gradient-step'].stages[0].values.w, '5', 'older backup does not revert the selected newer value');
assert.equal(records(conflictStoreA)['gradient-step'].stages[0].checked, false);
conflictB.submit(0); stamp(conflictStoreB, '2026-12-07T07:00:00.000Z');
conflictA.lab.importState(clone(conflictB.lab.exportState()));
const wrongImported = session(conflictStoreA);
assert.equal(records(conflictStoreA)['gradient-step'].stages[0].checked, true, 'a checked wrong answer retains its feedback state');
assert.equal(records(conflictStoreA)['gradient-step'].stages[0].attempts, 4);
assert.match(wrongImported.overall.textContent, /^1\/2/, 'current answers are graded again and the wrong stage does not count as passed');
const blankBackup = clone(conflictB.lab.exportState());
blankBackup.records['gradient-step'].updatedAt = '2026-12-07T08:00:00.000Z';
blankBackup.records['gradient-step'].stages[0].values.w = '';
blankBackup.records['gradient-step'].stages[0].reason = '';
wrongImported.lab.importState(blankBackup);
assert.equal(records(conflictStoreA)['gradient-step'].stages[0].values.w, '5', 'blank imported fields do not erase filled values');
assert.ok(records(conflictStoreA)['gradient-step'].stages[0].reason.includes('保留本機的推理文字'));

// An unrelated case written from another stale page also survives.
const anotherCase = session(notes, 'ctc-paths');
anotherCase.note(1, 'CTC：先合併重複，再移除 blank。');
sameStageReload.note(1, '補充第二階段推理');
assert.equal(records(notes)['ctc-paths'].stages[1].reason, 'CTC：先合併重複，再移除 blank。');
assert.ok(records(notes)['gradient-step'].stages[0].reason.includes('A 完整推導'));

// A failed save keeps the DOM edits pending; the next edit retries all unsaved fields.
const retryStore = store(), retry = session(retryStore);
retryStore.failWrites = true;
retry.input(0, 'w', '4.5');
assert.match(retry.stages[0].savedStatus.textContent, /儲存失敗/);
assert.equal(retry.stages[0].inputs.w.value, '4.5');
retryStore.failWrites = false;
retry.input(0, 'loss', '2.25');
assert.deepEqual(records(retryStore)['gradient-step'].stages[0].values, {w: '4.5', loss: '2.25'});
assert.equal(retry.stages[0].savedStatus.textContent, '已儲存');

console.log(JSON.stringify({ok: true, checks: [
  'two independently rendered pages preserve notes in different stages',
  'different numeric fields merge and stale submissions increment the current attempt count',
  'same-stage concurrent notes remain visible and continued edits preserve both branches',
  'editing numbers invalidates only that stage; notes and the other stage remain',
  'reload and version-1 backup/import retain notes, answers, checks and attempts',
  'two independent device backups merge both stages in either direction',
  'same-stage imported texts and numeric fields merge without duplicating attempts or note branches',
  'new numeric combinations require verification and newer conflicts do not inherit stale checks',
  'unrelated cases survive and failed saves retain pending input for retry'
]}, null, 2));
