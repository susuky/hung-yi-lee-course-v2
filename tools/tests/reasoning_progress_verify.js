'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const ROOT = path.resolve(__dirname, '..', '..', 'course');
const gallerySource = fs.readFileSync(path.join(ROOT, 'assets/ui/gallery.js'), 'utf8');
const dataSource = fs.readFileSync(path.join(ROOT, 'data/reasoning-cases.js'), 'utf8');
const moduleSource = fs.readFileSync(process.argv[2] || path.join(ROOT, 'assets/ui/reasoning.js'), 'utf8');

// Restore the accepted CTC answers as an existing saved record; never submit again.
const saved = JSON.stringify({
  'ctc-paths': {
    updatedAt: '2026-12-07T00:00:00.000Z',
    stages: {
      '0': {values: {a: '16/25', empty: '9/25'}, reason: '空序列機率為 0.6 × 0.6；其餘三條路徑合併成 A。', checked: true, attempts: 1},
      '1': {values: {aa: '0.096', a: '0.688'}, reason: 'AA 只對應 A、blank、A，所以是 0.4 × 0.6 × 0.4；A 為 1 − 0.216 − 0.096。', checked: true, attempts: 2}
    }
  }
});
const storage = new Map([['hylee-reasoning-v1', saved]]);
let writes = 0;
function session() {
  const context = {
    window: {}, document: {title: ''}, location: {hash: ''},
    localStorage: {
      getItem: key => storage.get(key) ?? null,
      setItem: (key, value) => {writes++; storage.set(key, String(value));}
    }
  };
  vm.createContext(context);
  vm.runInContext(dataSource, context, {filename: 'reasoning-cases.js'});
  vm.runInContext(gallerySource, context);
  vm.runInContext(moduleSource, context, {filename: 'reasoning.js'});
  return context;
}
function surface() {
  const overall = {textContent: ''};
  const route = {addEventListener() {}};
  const download = {addEventListener() {}};
  const view = {
    addEventListener() {},
    querySelector(selector) {
      if (selector === '.reasoning-overall') return overall;
      if (selector === '.reasoning-download') return download;
      throw new Error('Unexpected detail selector: ' + selector);
    }
  };
  const root = {
    innerHTML: '',
    querySelector(selector) {
      if (selector === '#reasoning-route') return route;
      if (selector === '.reasoning-view') return view;
      throw new Error('Unexpected root selector: ' + selector);
    }
  };
  return {root, overall};
}
function assertDetail(context) {
  const {root, overall} = surface();
  context.window.ReasoningLab.render(root, {caseId: 'ctc-paths', cover: id => ({src: 'covers/' + id + '.svg', alt: id})});
  assert.equal(overall.textContent, '2/2 情境數值通過 · 已寫 2 則推理');
  for (const value of ['16/25', '9/25', '0.096', '0.688']) assert.ok(root.innerHTML.includes('value="' + value + '"'), 'retained input: ' + value);
  for (const stage of Object.values(JSON.parse(saved)['ctc-paths'].stages)) assert.ok(root.innerHTML.includes(stage.reason), 'retained written reasoning');
  assert.equal((root.innerHTML.match(/個數值正確。/g) || []).length, 2);
  const footer = root.innerHTML.match(/<footer class="reasoning-end">([\s\S]*?)<\/footer>/)[1];
  assert.equal((footer.match(/class="gallery-card"/g) || []).length, 1, 'one shared Gallery entry replaces the next-experiment text link');
  assert.ok(footer.includes('href="#/reasoning?case=terminal-bootstrap"'), 'next case destination is preserved');
  assert.ok(footer.includes('src="covers/q-learning-dqn-2018.svg"'), 'next Gallery card uses the injected cover');

}
function assertOverview(context, routeId = '') {
  const {root} = surface();
  context.window.ReasoningLab.render(root, {routeId});
  assert.ok(root.innerHTML.includes('1/10 案例通過'), 'overview counts the existing completed CTC case');
  const card = root.innerHTML.match(/<a class="reasoning-card" href="#\/reasoning\?case=ctc-paths">([\s\S]*?)<\/a>/);
  assert.ok(card, 'CTC card is present');
  assert.ok(card[1].includes('2/2 情境通過'), 'card agrees with the detail page');
  assert.equal((root.innerHTML.match(/class="reasoning-card"/g) || []).length, routeId ? 1 : 10);
}
const initial = session();
assertDetail(initial);
assertOverview(initial);
assertOverview(initial, 'speech');
const reloaded = session();
assertOverview(reloaded);
assertOverview(reloaded, 'speech');
assertDetail(reloaded);
assert.equal(writes, 0, 'navigation and reload do not rewrite accepted answers');
assert.equal(storage.get('hylee-reasoning-v1'), saved, 'original input text, notes and attempts are preserved');
assert.equal(JSON.stringify(reloaded.window.ReasoningLab.exportState().records), saved);
console.log(JSON.stringify({
  ok: true,
  checks: [
    'saved CTC answers and two reasoning notes restore as 2/2 without resubmission',
    'overview and speech-filtered card agree: 1/10 cases and 2/2 scenarios',
    'a new module session preserves the same overview and detail progress',
    'all rendering is read-only; saved input strings, notes and attempts remain unchanged'
  ]
}, null, 2));
