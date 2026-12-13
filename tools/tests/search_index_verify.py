"""Exercise the generated search index and the actual browser module without a server.

Run: python tools/tests/search_index_verify.py [--corpus]
The corpus option additionally times searches against the current generated lessons.
"""
from __future__ import annotations

import argparse
import base64
import gzip
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = (Path(__file__).resolve().parents[2] / 'course')
sys.path.insert(0, str(ROOT.parent / 'tools'))
from build_site import build_search_index, local_image_exists, term_shard


NODE_HARNESS = r"""
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const assert = require('node:assert/strict');
const config = JSON.parse(fs.readFileSync(0, 'utf8'));
global.window = global;
const loads = {};
global.document = {
  createElement() { return {remove() {}}; },
  head: {appendChild(element) {
    const resource = element.src.split('?')[0];
    loads[resource] = (loads[resource] || 0) + 1;
    fs.readFile(path.join(config.dataRoot, decodeURIComponent(resource)), 'utf8', (error, source) => {
      if (error) {element.onerror(error); return;}
      try {
        vm.runInThisContext(source);
        element.onload();
      } catch (error) { element.onerror(error); }
    });
  }}
};
if (config.lessons) global.LESSONS = config.lessons;
else vm.runInThisContext(fs.readFileSync(path.join(config.dataRoot, 'data/lessons.js'), 'utf8'));
vm.runInThisContext(fs.readFileSync(config.module, 'utf8'));

(async () => {
  if (config.mode === 'fixture') {
    assert.equal(LectureSearch.preview('線性')[0].lessonId, 'algebra');
    assert.equal(LectureSearch.preview('線性', {type:'formula'}).length, 0);
    assert.deepEqual(await LectureSearch.search('!!!'), {results:[], hasMore:false, nextOffset:0, candidateCount:0});
    const [rare, formula, code, source] = await Promise.all([
      LectureSearch.search('特徵值'),
      LectureSearch.search('softmax', {type:'formula'}),
      LectureSearch.search('svd', {type:'code'}),
      LectureSearch.search('sourceOnlyNeedle', {type:'source'})
    ]);
    assert.equal(rare.results.length, 1);
    assert.equal(rare.results[0].lessonId, 'algebra');
    assert.equal(rare.results[0].sectionId, 'eigen');
    assert.equal(rare.results[0].anchorId, 'section-eigen');
    assert.match(rare.results[0].snippet, /特徵值/);
    assert.equal(formula.results[0].sectionId, 'formula');
    assert.equal(formula.results[0].type, 'formula');
    const mathOnly = await LectureSearch.search('formulaOnlyNeedle', {type:'formula'});
    assert.equal(mathOnly.results[0].sectionId, 'formula', 'formatting excerpts does not remove indexed equation matches');
    assert.doesNotMatch(mathOnly.results[0].snippet, /\\operatorname|formulaOnlyNeedle/, 'display equation source is omitted from the card excerpt');
    assert.equal(code.results[0].sectionId, 'code');
    assert.equal(code.results[0].type, 'code');
    assert.equal(source.results[0].anchorId, 'lesson-sources');
    assert.equal(source.results[0].sectionId, 'sources');
    assert.match(source.results[0].snippet, /sourceOnlyNeedle/);
    assert.equal(loads['data/search-index.js'], 1, 'parallel searches share the index load');
    assert.equal(loads['data/search-terms/latin-s.js'], 1, 'parallel searches share a lexical shard');
    assert.equal(loads['data/search-text/pack-000.js'], 1, 'parallel searches share a text pack decode');
    const wrongType = await LectureSearch.search('特徵值', {type:'code'});
    assert.equal(wrongType.results.length, 0, 'a category with no hit stays empty');
    assert.equal(wrongType.hasMore, false);
    assert.deepEqual((await LectureSearch.search('numpy', {type:'code'})).results.map(row => row.sectionId), ['code'],
      'lesson keywords never turn unrelated sections into matching paragraphs');
    const chinese = await LectureSearch.search('人工智慧');
    assert.deepEqual(chinese.results.map(row => row.sectionId), ['real-phrase'], 'bigrams must form the requested phrase');
    const prefix = await LectureSearch.search('EIGENVAL');
    assert.equal(prefix.results[0].sectionId, 'eigen');
    assert.ok((await LectureSearch.search('EIGEN')).results.some(row => row.sectionId === 'eigen'), 'exact words do not hide matching longer words');
    const fullwidth = await LectureSearch.search('ＳＯＦＴＭＡＸ');
    assert.equal(fullwidth.results[0].sectionId, 'formula');
    const multiple = await LectureSearch.search('transformer 注意力');
    assert.equal(multiple.results[0].lessonId, 'attention');
    assert.equal((await LectureSearch.search('注意力', {limit:1})).results.length, 1);
    assert.equal((await LectureSearch.search('a_nonexistent_token')).results.length, 0);
    assert.equal((await LectureSearch.search('__proto__')).results.length, 0);
    const unicode = await LectureSearch.search('normalizationTarget');
    assert.match(unicode.results[0].snippet, /normalizationTarget/, 'snippet positions refer to the original text after NFKC expansion');
    const spaced = await LectureSearch.search('spacingToken normalizationTarget');
    assert.match(spaced.results[0].snippet, /normalizationTarget/, 'collapsed whitespace preserves the visible matched word');
    const pages = await Promise.all([
      LectureSearch.search('pagination_marker', {offset:0, limit:40}),
      LectureSearch.search('pagination_marker', {offset:40, limit:40})
    ]);
    const all = pages.flatMap(page => page.results);
    let last = pages[1];
    while (last.hasMore) {
      assert.ok(all.length < 300, 'pagination must terminate');
      last = await LectureSearch.search('pagination_marker', {offset:last.nextOffset, limit:40});
      all.push(...last.results);
    }
    assert.equal(all.length, 245, 'pagination reaches results after 200');
    assert.equal(new Set(all.map(row => row.sectionId)).size, 245, 'pages never repeat a result');
    assert.equal(last.nextOffset, 245);
    assert.equal(loads['data/search-text/pack-000.js'], 1, 'subsequent pages reuse decoded text');
    assert.deepEqual((await LectureSearch.search('pagination_marker', {offset:0, limit:40})).results, pages[0].results);
    assert.equal((await LectureSearch.search('prefix_case_', {offset:200, limit:40})).results.length, 40, 'prefix expansion includes every matching term');
    console.log(JSON.stringify({fixture:'passed', scriptLoads:loads}));
  } else {
    let start = performance.now();
    const index = await LectureSearch.ensureIndex();
    const indexMs = performance.now() - start;
    const rows = [];
    for (const query of ['注意力', 'gradient', '矩陣', '反向傳播', 'transformer', 'softmax']) {
      start = performance.now();
      LectureSearch.preview(query);
      const previewMs = performance.now() - start;
      start = performance.now();
      const first = await LectureSearch.search(query, {limit:20});
      const firstMs = performance.now() - start;
      start = performance.now();
      const warm = await LectureSearch.search(query, {limit:20});
      const warmMs = performance.now() - start;
      assert.ok(first.results.length, `Expected corpus matches for ${query}`);
      assert.deepEqual(first.results, warm.results);
      assert.ok(warm.results.every(row => row.lessonId && typeof row.snippet === 'string'));
      rows.push({query, results:warm.results.length, previewMs:+previewMs.toFixed(1), firstMs:+firstMs.toFixed(1), warmMs:+warmMs.toFixed(1),
        firstSection:warm.results[0].sectionId});
    }
    const missing = await LectureSearch.search('zz_no_corpus_match_8719');
    assert.equal(missing.results.length, 0);
    console.log(JSON.stringify({environment:'Node native gzip, asynchronous local script reads', indexMs:+indexMs.toFixed(1),
      documents:index.documents.length, terms:index.termCount,
      searches:rows, textShardsLoaded:Object.keys(loads).filter(name => name.includes('search-text/')).length,
      termShardsLoaded:Object.keys(loads).filter(name => name.includes('search-terms/')).length,
      bytesRead:Object.keys(loads).reduce((sum, name) => sum + loads[name]*fs.statSync(path.join(config.dataRoot, name)).size, 0)}));
  }
})().catch(error => {console.error(error); process.exitCode=1;});
"""


def run_node(config):
    result = subprocess.run(["node", "-e", NODE_HARNESS], input=json.dumps(config, ensure_ascii=False),
                            capture_output=True, text=True, encoding="utf-8", timeout=120)
    if result.returncode:
        raise AssertionError(result.stderr or result.stdout)
    print(result.stdout.strip(), flush=True)
    return json.loads(result.stdout.strip().splitlines()[-1])


def fixture_test(module_path):
    lessons = [
        {"id": "algebra", "title": "線性代數入門", "summary": "矩陣與向量的變換", "keywords": ["矩陣", "NumPy"],
         "sections": [
             {"id": "eigen", "title": "譜分解", "html": "<p>特徵值決定拉伸方向，eigenvalue describes this scale.</p>"},
             {"id": "formula", "title": "正規化公式", "html": r"<p>softmax transforms logits: \(p_i=\exp(z_i)/Z\)</p><p>\[\operatorname{formulaOnlyNeedle}(x)\]</p>"},
             {"id": "code", "title": "分解程式", "html": "<pre><code>import numpy as np\nu, s, v = np.linalg.svd(matrix)</code></pre>"},
             {"id": "false-phrase", "title": "詞彙例子", "html": "<p>人工、工智、智慧在不同位置。 Eigen is a prefix.</p><code>rotate_half_turn(image)</code>"},
         ], "sources": [{"title": "Spectral Theory sourceOnlyNeedle", "url": "https://example.test/spectral"}]},
        {"id": "attention", "title": "Transformer 注意力", "summary": "序列模型", "keywords": [],
         "sections": [
             {"id": "real-phrase", "title": "模型的任務", "html": "<p>人工智慧利用注意力選擇相關資訊。</p>"},
             {"id": "weights", "title": "注意力權重", "html": "<p>Query 與 Key 計算權重。</p>"},
             {"id": "unicode", "title": "字元正規化", "html": "<p>" + "ﬃ" * 250 + "   spacingToken\n\t   normalizationTarget</p>"},
         ], "sources": []},
        {"id": "paging", "title": "分頁測試", "summary": "多頁結果", "keywords": [],
         "sections": [{"id": f"page-{i}", "title": f"結果 {i:03}",
                       "html": f"<p>pagination_marker item{i:03} prefix_case_{i:03}</p>"} for i in range(245)], "sources": []},
    ]
    with tempfile.TemporaryDirectory(prefix="lecture-search-") as temporary:
        base = Path(temporary)
        data = base / "data"
        data.mkdir()
        (base / "figure.svg").write_text("<svg/>", encoding="utf-8")
        directories = {}
        assert local_image_exists(base / "figure.svg", directories)
        assert not local_image_exists(base / "missing.svg", directories)
        assert not local_image_exists(data, directories)
        assert not local_image_exists(base / "missing-dir" / "image.svg", directories)
        assert not local_image_exists(base / "figure.svg" / "image.svg", directories)
        report = build_search_index(data, lessons)
        assert report["search_documents"] == 256
        raw = (data / "search-index.js").read_text(encoding="utf-8").split(" = ", 1)[1].rstrip(";\n")
        index = json.loads(gzip.decompress(base64.b64decode(json.loads(raw))))
        assert index["version"] == 2
        assert index["textGroupSize"] == 8
        assert len(index["documents"]) == report["search_documents"]
        raw_terms = (data / "search-terms" / f'{term_shard("特徵")}.js').read_text(encoding="utf-8").split(" = ", 1)[1].rstrip(";\n")
        terms = json.loads(gzip.decompress(base64.b64decode(json.loads(raw_terms))))
        assert "特徵" in terms
        assert all(row[0] in range(len(lessons)) for row in index["documents"])
        run_node({"mode": "fixture", "dataRoot": str(base), "lessons": lessons,
                  "module": module_path})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", action="store_true")
    parser.add_argument("--module", default=str(ROOT / "assets" / "ui" / "search.js"))
    args = parser.parse_args()
    module_path = str(Path(args.module).resolve())
    fixture_test(module_path)
    if args.corpus:
        result = run_node({"mode": "corpus", "dataRoot": str(ROOT), "module": module_path})
        report = Path(tempfile.mkdtemp(prefix="hylee-search-test-")) / "search-performance.json"
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
