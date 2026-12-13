'use strict';
const assert = require('node:assert/strict');
const Engine = require('../../course/assets/ui/study-engine.js');
const Checks = require('../../course/assets/ui/challenge-checks.js');
const challenge = {id: 'foundations-regression', objectiveCheck: 'regression-gradient'};
const answers = [
  {dw: '-16/3', db: '-10/3', w: '23/15', b: '1/3'},
  {dw: '22/3', db: '2', w: '2/15', b: '0.9'}
];
const copy = value => JSON.parse(JSON.stringify(value));
let clock = 0;
const at = () => new Date(Date.UTC(2026, 11, 7, 1, 0, ++clock)).toISOString();
const empty = () => ({checks: [], evidence: ''});
function form(record, variant) {
  const values = record.transferCheck?.cases?.[variant]?.values || {};
  const inputs = ['dw', 'db', 'w', 'b'].map(id => ({
    dataset: {transferInput: id}, value: values[id] || '', defaultValue: values[id] || '',
    setAttribute() {}
  }));
  const feedback = {innerHTML: ''}, summary = {textContent: ''};
  const section = {
    dataset: {transferVariant: String(variant)},
    querySelectorAll: selector => selector === '[data-transfer-input]' ? inputs : [],
    querySelector: selector => selector === '[data-transfer-feedback]' ? feedback : selector === '[data-transfer-summary]' ? summary : null
  };
  return {inputs, container: {querySelector: selector => selector === '[data-transfer-check]' ? section : null}};
}
function save(record, variant, values, verify = false, ui = form(record, variant)) {
  for (const input of ui.inputs) if (Object.hasOwn(values, input.dataset.transferInput)) input.value = values[input.dataset.transferInput];
  return Checks.save(challenge, {...record, at: at()}, ui.container, verify);
}
function snapshot(record) {
  return Engine.exportState(Engine.normalize({challenges: {[challenge.id]: copy(record)}}));
}
function imported(current, incoming) {
  return Engine.importState(snapshot(current), JSON.stringify(snapshot(incoming))).state.challenges[challenge.id];
}
const checks = [];
function check(name, run) { run(); checks.push(name); }

const deviceA = save(empty(), 0, answers[0], true);
let deviceB = save(empty(), 0, {});
deviceB = Checks.next(challenge, deviceB);
deviceB = save(deviceB, 1, answers[1], true);
let merged;
check('UI-shaped backups retain passed variants from both devices in either import order', () => {
  for (const [current, incoming] of [[deviceA, deviceB], [deviceB, deviceA]]) {
    const result = imported(current, incoming);
    assert.equal(Checks.passedCount(result), 2);
    assert.deepEqual(result.transferCheck.cases[0].values, answers[0]);
    assert.deepEqual(result.transferCheck.cases[1].values, answers[1]);
    assert.equal(result.transferCheck.cases[0].attempts, 1);
    assert.equal(result.transferCheck.cases[1].firstPassAttempt, 1);
  }
  merged = imported(deviceB, deviceA);
});
check('Repeated imports and export to a third device preserve both variants without inflating attempts', () => {
  const before = copy(merged.transferCheck.cases);
  for (let i = 0; i < 3; i++) merged = imported(imported(merged, deviceA), deviceB);
  assert.deepEqual(merged.transferCheck.cases, before);
  const restored = Engine.importState({}, JSON.stringify(snapshot(merged))).state.challenges[challenge.id];
  assert.equal(Checks.passedCount(restored), 2);
  assert.deepEqual(restored.transferCheck.cases, before);
});
check('Existing backups without per-variant timestamps also merge while an untouched empty variant stays harmless', () => {
  const legacy = record => {
    const result = copy(record);
    for (const run of Object.values(result.transferCheck.cases)) {
      delete run.at; delete run.valueUpdated;
    }
    return result;
  };
  const result = imported(legacy(deviceB), legacy(deviceA));
  assert.equal(Checks.passedCount(result), 2);
  assert.equal(Checks.passedCount(imported(result, legacy(deviceB))), 2);
});
check('Complementary fields from separate devices are retained and require an explicit verification', () => {
  const left = save(empty(), 0, {dw: answers[0].dw, db: answers[0].db});
  const right = save(empty(), 0, {w: answers[0].w, b: answers[0].b});
  const result = imported(right, left);
  assert.deepEqual(result.transferCheck.cases[0].values, answers[0]);
  assert.equal(result.transferCheck.cases[0].checked, false);
  assert.equal(result.transferCheck.cases[0].attempts, 0);
  const checked = save(result, 0, {}, true);
  assert.equal(Checks.passedCount(checked), 1);
});
check('A later wrong answer stays unverified after reimporting a previous successful backup', () => {
  const edited = save(merged, 0, {dw: '999'});
  const result = imported(edited, deviceA);
  assert.equal(result.transferCheck.cases[0].values.dw, '999');
  assert.equal(result.transferCheck.cases[0].checked, false);
  assert.equal(Checks.passedCount(result), 1);
  assert.equal(result.transferCheck.cases[0].firstPassAttempt, 1);
});
check('An intentional clear remains empty after importing an older filled answer', () => {
  const cleared = save(merged, 0, {dw: ''});
  const result = imported(cleared, deviceA);
  assert.equal(result.transferCheck.cases[0].values.dw, '');
  assert.equal(result.transferCheck.cases[0].checked, false);
  assert.equal(Checks.passedCount(result), 1);
});
check('Editing another variant or self-assessment does not give an old answer a newer timestamp', () => {
  const current = save(merged, 0, {dw: '999'});
  let stale = copy(deviceA);
  stale = save(stale, 1, answers[1], true);
  stale.evidence = 'Other device continued a different variant';
  stale.at = at();
  const result = imported(current, stale);
  assert.equal(result.transferCheck.cases[0].values.dw, '999');
  assert.equal(Checks.passedCount(result), 1);
  assert.equal(result.evidence, stale.evidence);
});
check('A stale tab saves only the fields actually edited in its displayed form', () => {
  const initial = empty();
  const tabA = form(initial, 0), tabB = form(initial, 0);
  let shared = save(initial, 0, {dw: answers[0].dw}, false, tabA);
  shared = save(shared, 0, {db: answers[0].db}, false, tabB);
  assert.equal(shared.transferCheck.cases[0].values.dw, answers[0].dw);
  assert.equal(tabB.inputs[0].value, answers[0].dw);
  shared = save(shared, 0, {w: answers[0].w}, false, tabA);
  shared = save(shared, 0, {b: answers[0].b}, true, tabB);
  assert.deepEqual(shared.transferCheck.cases[0].values, answers[0]);
  assert.equal(Checks.passedCount(shared), 1);
});
console.log(JSON.stringify({ok: true, count: checks.length, checks}, null, 2));
