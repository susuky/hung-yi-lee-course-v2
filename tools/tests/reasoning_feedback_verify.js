'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const ROOT = path.resolve(__dirname, '..', '..', 'course');
const gallerySource = fs.readFileSync(path.join(ROOT, 'assets/ui/gallery.js'), 'utf8');
const dataSource = fs.readFileSync(path.join(ROOT, 'data/reasoning-cases.js'), 'utf8');
const moduleSource = fs.readFileSync(path.join(ROOT, 'assets/ui/reasoning.js'), 'utf8');
const data = {window: {}};
vm.runInNewContext(dataSource, data);
const cases = data.window.REASONING_CASES;
function savedRecord(c) {
  return {updatedAt: '2026-12-07T00:00:00.000Z', stages: Object.fromEntries(c.stages.map((stage, i) => [i, {
    values: Object.fromEntries(stage.fields.map(field => [field.id, String(field.answer)])),
    reason: '保留的推理 ' + (i + 1), checked: true, attempts: i + 1
  }]))};
}
function render(c, record) {
  const original = JSON.stringify({[c.id]: record});
  const storage = new Map([['hylee-reasoning-v1', original]]);
  let writes = 0;
  const context = {window: {}, document: {title: ''}, location: {hash: ''}, localStorage: {
    getItem: key => storage.get(key) ?? null,
    setItem: (key, value) => {writes++; storage.set(key, String(value));}
  }};
  vm.createContext(context);
  vm.runInContext(dataSource, context);
  vm.runInContext(gallerySource, context);
  vm.runInContext(moduleSource, context);
  const handlers = {}, overall = {textContent: ''}, download = {addEventListener() {}};
  const view = {
    addEventListener: (type, handler) => {handlers[type] = handler;},
    querySelector: selector => selector === '.reasoning-overall' ? overall : selector === '.reasoning-download' ? download : null
  };
  const root = {innerHTML: '', querySelector: selector => selector === '.reasoning-view' ? view : null};
  context.window.ReasoningLab.render(root, {caseId: c.id});
  assert.equal(writes, 0);
  assert.equal(storage.get('hylee-reasoning-v1'), original);
  assert.equal(JSON.stringify(context.window.ReasoningLab.exportState().records), original);
  const feedback = Array.from(root.innerHTML.matchAll(/class="reasoning-feedback[^"]*"[^>]*>([\s\S]*?)<\/div>/g), match => match[1]);
  return {root, feedback, handlers, overall, lab: context.window.ReasoningLab, writes: () => writes};
}
function inputTag(html, stageIndex, fieldId) {
  const tag = html.match(new RegExp('<input id="reasoning-' + stageIndex + '-' + fieldId + '"[^>]*>'));
  assert.ok(tag, fieldId + ' input exists');
  return tag[0];
}
const ctc = cases.find(c => c.id === 'ctc-paths');
const ctcRecord = savedRecord(ctc);
ctcRecord.stages[0].values = {a: '16/25', empty: '9/25'};
ctcRecord.stages[1].values.a = '0.784';
const observed = render(ctc, ctcRecord);
assert.ok(observed.feedback[1].includes('輸出單一 A 的總機率：'), 'CTC feedback identifies the incorrect single-A field');
assert.match(observed.feedback[1], /0\.784.*AA.*扣除/, 'feedback explains the probability mass mistakenly assigned to single A');
assert.ok(!observed.feedback[1].includes('輸出 AA 的總機率：'), 'correct AA answer receives no error hint');
assert.match(inputTag(observed.root.innerHTML, 1, 'aa'), /aria-invalid="false"/);
assert.match(inputTag(observed.root.innerHTML, 1, 'a'), /aria-invalid="true"/);

// Every field is tested as the only wrong answer, then all fields are correct.
let singleFieldChecks = 0, allCorrectChecks = 0;
for (const c of cases) {
  for (let i = 0; i < c.stages.length; i++) {
    const stage = c.stages[i];
    for (const wrong of stage.fields) {
      assert.ok(typeof wrong.hint === 'string' && wrong.hint.trim(), 'a relevant hint exists for ' + c.id + '/' + i + '/' + wrong.id);
      const record = savedRecord(c);
      record.stages[i].values[wrong.id] = String(wrong.answer + 1);
      const {feedback, root} = render(c, record);
      assert.ok(feedback[i].includes(wrong.label + '：' + wrong.hint), 'show only the failed field hint');
      assert.match(inputTag(root.innerHTML, i, wrong.id), /aria-invalid="true"/);
      for (const correct of stage.fields.filter(field => field !== wrong)) {
        assert.ok(!feedback[i].includes(correct.label + '：'), 'correct field has no error hint');
        assert.match(inputTag(root.innerHTML, i, correct.id), /aria-invalid="false"/);
      }
      singleFieldChecks++;
    }
    const {feedback} = render(c, savedRecord(c));
    assert.ok(feedback[i].includes(stage.fields.length + '/' + stage.fields.length + ' 個數值正確。'));
    for (const field of stage.fields) assert.ok(!feedback[i].includes(field.label + '：'));
    allCorrectChecks++;
  }
}

// Empty and numeric errors coexist: each field receives the appropriate guidance.
const mixed = savedRecord(ctc);
mixed.stages[1].values = {aa: '', a: '0.784'};
const mixedFeedback = render(ctc, mixed).feedback[1];
assert.ok(mixedFeedback.includes('輸出 AA 的總機率：請填入有效數值'));
assert.ok(mixedFeedback.includes('輸出單一 A 的總機率：' + ctc.stages[1].fields[1].hint));

// Exercise the actual submit/input handlers as well as restoration.
const inputs = Object.fromEntries(ctc.stages[1].fields.map(field => [field.id, {
  dataset: {reasoningInput: field.id}, value: ctcRecord.stages[1].values[field.id],
  attributes: {}, setAttribute(name, value) {this.attributes[name] = value;}
}]));
const feedbackNode = {innerHTML: '', className: ''}, statusNode = {textContent: ''}, saveNode = {textContent: ''};
const note = {value: ctcRecord.stages[1].reason};
const section = {querySelector: () => statusNode};
const form = {
  dataset: {reasoningForm: '1'}, closest: () => section,
  querySelectorAll: () => Object.values(inputs),
  querySelector(selector) {
    if (selector === 'textarea') return note;
    if (selector === '.reasoning-feedback') return feedbackNode;
    if (selector === '.reasoning-save-status') return saveNode;
    const field = selector.match(/^\[data-reasoning-input="([^"]+)"\]$/);
    return field ? inputs[field[1]] : null;
  }
};
for (const input of Object.values(inputs)) {
  input.closest = () => form;
  input.matches = selector => selector === '[data-reasoning-input]';
}
observed.handlers.submit({target: {closest: () => form}, preventDefault() {}});
assert.ok(feedbackNode.innerHTML.includes(ctc.stages[1].fields[1].hint));
assert.ok(!feedbackNode.innerHTML.includes('輸出 AA 的總機率：'));
assert.equal(inputs.aa.attributes['aria-invalid'], 'false');
assert.equal(inputs.a.attributes['aria-invalid'], 'true');
assert.equal(observed.lab.exportState().records['ctc-paths'].stages[1].attempts, 3);
assert.equal(observed.lab.exportState().records['ctc-paths'].stages[1].reason, note.value);
inputs.a.value = '0.688';
observed.handlers.input({target: inputs.a});
assert.equal(feedbackNode.innerHTML, '');
observed.handlers.submit({target: {closest: () => form}, preventDefault() {}});
assert.match(feedbackNode.innerHTML, /2\/2 個數值正確/);
assert.equal(inputs.a.attributes['aria-invalid'], 'false');
assert.equal(observed.overall.textContent, '2/2 情境數值通過 · 已寫 2 則推理');
const after = observed.lab.exportState().records['ctc-paths'];
assert.equal(after.stages[1].attempts, 4);
assert.equal(after.stages[1].reason, ctcRecord.stages[1].reason);
assert.equal(JSON.stringify(after.stages[0]), JSON.stringify(ctcRecord.stages[0]));
assert.equal(after.stages[1].values.aa, '0.096');
assert.equal(after.stages[1].values.a, '0.688');
assert.equal(observed.writes(), 3);
console.log(JSON.stringify({
  ok: true, singleFieldChecks, allCorrectChecks,
  checks: [
    'CTC 0.096 / 0.784 explains the extra AA probability only for the incorrect A field',
    'all 41 fields receive their own hint when wrong; correct fields receive none',
    'blank and wrong numeric inputs receive separate relevant guidance',
    'restoring existing work does not change input, notes, attempts or progress',
    'actual submit and correction keep notes and existing attempts, increment attempts normally, and pass at 0.688'
  ]
}, null, 2));
