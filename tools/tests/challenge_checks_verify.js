'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const Checks = require('../../course/assets/ui/challenge-checks.js');
const Engine = require('../../course/assets/ui/study-engine.js');
const sandbox = {window: {}};
vm.runInNewContext(fs.readFileSync(path.join(__dirname, '../../course/data/skill-challenges.js'), 'utf8'), sandbox);
const challenges = sandbox.window.SKILL_CHALLENGES;

// Reference calculations are independent of the module's expected-answer fields.
const references = {
  'foundations-regression': [[-16/3, -10/3, 23/15, 1/3], [22/3, 2, 2/15, 0.9], [-16/3, -4, 8/3, -0.5]],
  'linear-algebra-pagerank': [[0.56, 0.22, 0.22, 0.72], [4/15, 11/30, 11/30, 2/3], [127/300, 173/600, 173/600, 247/300]],
  'local-llm-memory': [[1000000000/2**30, '98304', '44440', '22220'], [4000000000/2**30, '131072', '51402', '25701'], [750000000/2**30, '86016', '38092', '19046']],
  'training-regularization': [[0.01, 0.34, 0.12, '3'], [1, 0.3, 0.09, '3'], [0, 0.31, 0, '0']],
  'agent-repair-loop': [['10499', '9000', '90000000000000009', 'ValueError'], ['12599', '10500', '87500000000000021', 'ValueError'], ['8299', '6400', '80000000000000014', 'ValueError']],
  'generation-noise': [[1, -0.15, 0.0225, '4'], [-0.2, 0.4, 0.16, '4'], [0.75-Math.sqrt(3)/4, -Math.sqrt(3)/10, 0.03, '4']],
  'speech-ctc': [[0.688, 0.096, '∅', 'a'], [0.504, 0.448, 'aa', 'a'], [0.908, 0.036, 'a', 'a']],
  'reinforcement-bellman': [[4.625, 2.525, 4, 'B'], [3.68, 2.34, 2.34, 'A'], [3.565, 2.926, 3.2, 'B']],
  'circuits-thevenin': [[5, 1000, 10/3, 6.25], [3, 5000/3, 1.125, 1.35], [11.25, 1500, 5.625, 21.09375]],
  'research-shortcut': [[0.165, 0.12, 0.025, 'stable'], [0.1125, 0.09, 0.06, 'all'], [0.1025, 0.07, 0.0175, 'all']]
};

function answers(challenge, variant) {
  return Object.fromEntries(Checks.scenario(challenge, variant).fields.map((field, i) => [field.id, String(references[challenge.id][variant][i])]));
}

function close(actual, expected, message) {
  assert.ok(Math.abs(actual - expected) < 1e-7, message + ': ' + actual + ' vs ' + expected);
}

assert.equal(challenges.length, 10);
for (const challenge of challenges) {
  assert.ok(challenge.objectiveCheck, challenge.id + ' is explicitly bound to its checks');
  const signatures = new Set();
  for (let variant = 0; variant < Checks.VARIANTS; variant++) {
    const task = Checks.scenario(challenge, variant);
    const correct = answers(challenge, variant);
    assert.equal(Checks.grade(challenge, correct, variant).passed, true, challenge.id + ':' + variant);
    signatures.add(JSON.stringify(correct));
    assert.equal(Checks.grade(challenge, {}, variant).count, 0, 'blank never counts as zero');
    const rounded = Object.fromEntries(task.fields.map(field => [field.id, field.kind === 'number' ? Number(correct[field.id]).toFixed(4) : correct[field.id]]));
    assert.equal(Checks.grade(challenge, rounded, variant).passed, true, 'documented 4-decimal rounding passes');
    for (const field of task.fields) {
      const wrong = field.kind === 'integer' ? (BigInt(correct[field.id]) + 1n).toString() : field.kind === 'number' ? String(Number(correct[field.id]) + 0.01) : 'incorrect';
      const result = Checks.grade(challenge, {...correct, [field.id]: wrong}, variant);
      assert.equal(result.count, task.fields.length - 1, challenge.id + '/' + field.id + ' isolates one error');
      assert.equal(result.results.find(item => !item.correct).id, field.id);
      assert.ok(result.results.find(item => !item.correct).hint.length > 8);
    }
  }
  assert.equal(signatures.size, 3, challenge.id + ' changes the answer when parameters change');
}

// Check the error-prone equations by different methods.
const lookup = id => challenges.find(challenge => challenge.id === id);
for (let variant = 0; variant < 3; variant++) {
  const regression = Checks.scenario(lookup('foundations-regression'), variant);
  const r = regression.parameters;
  const loss = (w, b) => r.x.reduce((sum, x, i) => sum + (w * x + b - r.y[i]) ** 2, 0) / r.x.length;
  const h = 0.00001;
  close((loss(r.w + h, r.b) - loss(r.w - h, r.b)) / (2*h), regression.fields[0].answer, 'finite difference dw');
  close((loss(r.w, r.b + h) - loss(r.w, r.b - h)) / (2*h), regression.fields[1].answer, 'finite difference db');

  const rank = Checks.scenario(lookup('linear-algebra-pagerank'), variant);
  close(rank.fields.slice(0, 3).reduce((sum, field) => sum + field.answer, 0), 1, 'PageRank preserves mass');

  const memory = Checks.scenario(lookup('local-llm-memory'), variant);
  const m = memory.parameters;
  const bytes = m.parameters * m.bits / 8 + Number(memory.fields[2].answer) * Number(memory.fields[1].answer) + m.reserved * 2**30;
  assert.ok(bytes <= m.capacity * 2**30, 'maximum context fits');
  assert.ok(bytes + Number(memory.fields[1].answer) > m.capacity * 2**30, 'one more token cannot fit');

  const ctc = Checks.scenario(lookup('speech-ctc'), variant);
  const totals = {};
  for (let mask = 0; mask < 8; mask++) {
    let probability = 1, sequence = '', previous = '';
    for (let frame = 0; frame < 3; frame++) {
      const symbol = (mask >> frame) & 1 ? 'a' : '_';
      probability *= symbol === 'a' ? ctc.parameters.a[frame] : 1 - ctc.parameters.a[frame];
      if (symbol === 'a' && previous !== symbol) sequence += symbol;
      previous = symbol;
    }
    totals[sequence] = (totals[sequence] || 0) + probability;
  }
  close(totals.a, ctc.fields[0].answer, '8-path enumeration P(a)');
  close(totals.aa, ctc.fields[1].answer, '8-path enumeration P(aa)');
  close(Object.values(totals).reduce((sum, value) => sum + value, 0), 1, 'CTC probabilities sum to one');

  const circuit = Checks.scenario(lookup('circuits-thevenin'), variant);
  const c = circuit.parameters;
  // Direct nodal solve checks the independent Thevenin load prediction.
  const aa = 1/c.r1 + 1/c.r2 + 1/c.r3, ab = -1/c.r3, bb = 1/c.r3 + 1/c.load;
  const determinant = aa*bb - ab*ab;
  const vb = -(c.vs/c.r1)*ab/determinant;
  close(vb, circuit.fields[2].answer, 'KCL solution matches loaded voltage');
}

const regression = lookup('foundations-regression');
const fullwidth = {...answers(regression, 0), dw: '−１６／３', db: '-10/3', w: '２３/１５', b: '１／３'};
assert.equal(Checks.grade(regression, fullwidth).passed, true);
for (const input of ['', ' ', 'NaN', 'Infinity', '1/0', '1/2/3', 'answer: -5.3333']) {
  assert.equal(Checks.grade(regression, {...answers(regression, 0), dw: input}).count, 3, 'invalid input is not accepted: ' + input);
}
const contract = lookup('agent-repair-loop');
assert.equal(Checks.grade(contract, {...answers(contract, 0), huge: '90,000,000,000,000,009'}).passed, true);
assert.equal(Checks.grade(contract, {...answers(contract, 0), huge: '90000000000000008'}).count, 3, 'large integer difference of 1 is detected');
assert.equal(Checks.grade(contract, {...answers(contract, 0), exact: '9000.0001'}).count, 3);

function fixture(challenge, values, variant = 0) {
  const inputs = Object.entries(values).map(([id, value]) => ({dataset: {transferInput: id}, value, attributes: {}, setAttribute(name, value) {this.attributes[name] = value;}}));
  const feedback = {innerHTML: ''}, summary = {textContent: ''};
  const section = {
    dataset: {transferVariant: String(variant)},
    querySelectorAll: selector => selector === '[data-transfer-input]' ? inputs : [],
    querySelector: selector => selector === '[data-transfer-feedback]' ? feedback : selector === '[data-transfer-summary]' ? summary : null
  };
  return {inputs, feedback, summary, container: {querySelector: selector => selector === '[data-transfer-check]' ? section : null}};
}

let record = {checks: ['原有自評'], evidence: '原有推導', numericCheck: {checked: true, values: {old: '5'}}, at: '2026-12-07T01:00:00.000Z'};
const initial = JSON.stringify(record);
const html = Checks.render(regression, record);
assert.equal(JSON.stringify(record), initial, 'render is read only');
assert.equal((html.match(/data-transfer-input=/g) || []).length, 4);
assert.ok(html.includes('客觀驗證 0/3 組'));
assert.ok(html.includes('data-transfer-variant="0"'), 'render binds inputs to the displayed variant');
let ui = fixture(regression, {...answers(regression, 0), b: '999'});
record = Checks.save(regression, record, ui.container, true);
assert.equal(record.transferCheck.cases[0].attempts, 1);
assert.equal(Object.values(record.transferCheck.cases[0].results).filter(Boolean).length, 3);
assert.ok(ui.feedback.innerHTML.includes('更新後 b'));
assert.ok(!ui.feedback.innerHTML.includes('更新後 w'), 'feedback lists only incorrect fields');
assert.equal(ui.inputs.find(input => input.dataset.transferInput === 'b').attributes['aria-invalid'], 'true');
ui.inputs.find(input => input.dataset.transferInput === 'b').value = '1/3';
record = Checks.save(regression, record, ui.container);
assert.equal(record.transferCheck.cases[0].checked, false);
assert.equal(record.transferCheck.cases[0].attempts, 1);
assert.equal(Object.keys(record.transferCheck.cases[0].results).length, 0);
record = Checks.save(regression, record, ui.container, true);
assert.equal(record.transferCheck.cases[0].firstPassAttempt, 2);
assert.equal(Checks.passedCount(record), 1);
record.evidence = '繼續補寫推導';
record = Checks.save(regression, record, ui.container);
assert.equal(record.transferCheck.cases[0].checked, true, 'editing self reflection does not invalidate objective evidence');
assert.equal(record.transferCheck.cases[0].attempts, 2);
ui.inputs.find(input => input.dataset.transferInput === 'b').value = '999';
record = Checks.save(regression, record, ui.container);
assert.equal(Checks.passedCount(record), 0, 'editing a passed answer clears the current pass status');
assert.equal(record.transferCheck.cases[0].firstPassAttempt, 2, 'historical first success is retained');
record = Checks.save(regression, record, ui.container, true);
assert.equal(Checks.passedCount(record), 0, 'a later failed verification is not shown as passed');
ui.inputs.find(input => input.dataset.transferInput === 'b').value = '1/3';
record = Checks.save(regression, record, ui.container, true);
assert.equal(Checks.passedCount(record), 1);
assert.equal(record.transferCheck.cases[0].firstPassAttempt, 2);
for (let variant = 1; variant < 3; variant++) {
  record = Checks.next(regression, record);
  assert.equal(record.transferCheck.variant, variant);
  ui = fixture(regression, answers(regression, variant), variant);
  record = Checks.save(regression, record, ui.container, true);
}
assert.equal(Checks.summary(regression, record), '客觀驗證 3/3 組');
record = Checks.next(regression, record);
assert.equal(record.transferCheck.variant, 0);
assert.equal(record.transferCheck.cases[0].values.b, '1/3', 'cycling restores each case input');
assert.equal(record.transferCheck.cases[0].firstPassAttempt, 2, 'first success attempt survives cycling');
assert.deepEqual(record.checks, ['原有自評']);
assert.equal(record.numericCheck.values.old, '5', 'original memory check remains intact');
assert.equal(record.at, '2026-12-07T01:00:00.000Z', 'caller owns state timestamps');

// Another tab may change the selected variant without repainting this tab's DOM.
const remotelySelected = Checks.next(regression, record);
assert.equal(remotelySelected.transferCheck.variant, 1);
const otherVariant = JSON.stringify(remotelySelected.transferCheck.cases[1]);
const untouchedVariant = JSON.stringify(remotelySelected.transferCheck.cases[2]);
const oldTab = fixture(regression, {...answers(regression, 0), b: '999'}, 0);
let crossTab = Checks.save(regression, remotelySelected, oldTab.container);
assert.equal(crossTab.transferCheck.variant, 0, 'save selects the variant actually displayed');
assert.equal(crossTab.transferCheck.cases[0].values.b, '999');
assert.equal(crossTab.transferCheck.cases[0].checked, false);
assert.equal(JSON.stringify(crossTab.transferCheck.cases[1]), otherVariant, 'input save preserves the other tab case');
assert.equal(JSON.stringify(crossTab.transferCheck.cases[2]), untouchedVariant);
assert.equal(Checks.passedCount(crossTab), 2);
oldTab.inputs.find(input => input.dataset.transferInput === 'b').value = '1/3';
crossTab = Checks.save(regression, crossTab, oldTab.container, true);
assert.equal(crossTab.transferCheck.cases[0].checked, true);
assert.ok(Object.values(crossTab.transferCheck.cases[0].results).every(Boolean), 'verification uses the displayed problem parameters');
assert.equal(JSON.stringify(crossTab.transferCheck.cases[1]), otherVariant, 'verification preserves the other tab pass and attempts');
assert.equal(Checks.passedCount(crossTab), 3);
assert.equal(Checks.next(regression, crossTab).transferCheck.variant, 1, 'next advances from the displayed problem');

const state = Engine.normalize({});
state.challenges[regression.id] = record;
const serialized = JSON.stringify(Engine.exportState(state));
const imported = Engine.importState(Engine.normalize({}), serialized);
assert.deepEqual(imported.state.challenges[regression.id], record, 'existing backup/import retains all variant evidence');
const reloaded = JSON.parse(JSON.stringify(record));
assert.equal(Checks.render(regression, reloaded), Checks.render(regression, record), 'reload restores rendering');
assert.ok(Checks.render(regression, {transferCheck: {variant: 0, cases: {0: {values: {dw: '"><script>alert(1)</script>'}}}}}).includes('&lt;script&gt;'), 'saved input is escaped');
assert.equal(Checks.render({id: 'unknown'}), '');
assert.equal(Checks.grade({id: 'unknown'}), null);
console.log(JSON.stringify({ok: true, routes: challenges.length, variants: challenges.length * Checks.VARIANTS, checks: ['independent reference answers for all 120 fields', 'finite differences, mass conservation, capacity boundary, exhaustive CTC paths and nodal circuit equations', 'invalid input, precise large integers and field-specific feedback', 'input invalidation, first-pass history and variant restoration', 'cross-tab saves follow the displayed variant and preserve other cases', 'self assessment separation and existing backup/import round trip']}, null, 2));
