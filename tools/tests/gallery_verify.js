'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const root = path.resolve(__dirname, '..', '..', 'course');
const context = {window:{}};
vm.createContext(context);
for (const file of ['data/gallery.js','data/catalog.js','assets/ui/gallery.js']) {
  vm.runInContext(fs.readFileSync(path.join(root,file),'utf8'), context, {filename:file});
}
const gallery = context.window.LectureGallery;
const catalog = context.window.COURSE_CATALOG || context.window.SOURCE_CATALOG || Object.values(context.window).find(value => value && value.materials && value.videos);
const production = JSON.parse(fs.readFileSync(path.join(root,'data/production.json'),'utf8'));
assert(catalog, 'The source catalogue must load');
const rows = [...catalog.materials, ...catalog.videos, ...(catalog.legacy_videos || []), ...production.videos, ...production.items];
const sourceRows = new Map();
for (const row of rows) {
  if (!sourceRows.has(row.id)) sourceRows.set(row.id, []);
  sourceRows.get(row.id).push(row);
}
const fields = ['slides','image_paths','images','frame_paths','selected_frames','frames','embedded_images'];
function candidatePaths(row) {
  return fields.flatMap(field => Array.isArray(row[field]) ? row[field] : [])
    .map(value => typeof value === 'string' ? value : value && (value.view_path || value.path || value.src))
    .filter(value => typeof value === 'string')
    .map(value => decodeURIComponent(value.split(/[?#]/)[0]).replace(/^\/+/,''));
}
const own = context.window.SOURCE_COVERS;
assert(Object.keys(own).length > 0, 'Source covers must be generated');
for (const [id, picture] of Object.entries(own)) {
  assert(fs.existsSync(path.join(root,picture.src)), 'Missing source image: ' + id + ': ' + picture.src);
  assert(sourceRows.get(id).some(row => candidatePaths(row).includes(picture.src)), 'Image must belong to its source: ' + id);
  assert(picture.width > 0 && picture.height > 0, 'Image dimensions must be usable: ' + id);
  assert.equal(gallery.sourceCover({id, lesson_ids:['research-capstone']}).src, picture.src, 'Own media precedes related lessons: ' + id);
}
for (const [id,picture] of Object.entries(context.window.LESSON_COVERS)) {
  assert(fs.existsSync(path.join(root,picture.src)), 'Missing lesson image: ' + id);
}
const lessonId = Object.keys(context.window.LESSON_COVERS)[0];
assert.equal(gallery.sourceCover({id:'missing-source',lesson_ids:[lessonId]}).src, gallery.cover(lessonId).src);
assert.equal(gallery.sourceCover({id:'missing-source'}, [{id:lessonId}]).src, gallery.cover(lessonId).src);
assert.equal(gallery.sourceCover({id:'missing-source'}, {related:[lessonId]}).src, gallery.cover(lessonId).src);
assert.equal(gallery.sourceCover({id:'missing-source',kind:'pdf',frame_paths:[]}).kind, 'document-placeholder');
assert.equal(gallery.sourceCover({id:'missing-source',media_type:'youtube'}).kind, 'video-placeholder');
assert.equal(gallery.sourceCover({id:'missing-source',url:'https://youtu.be/abc'}).kind, 'video-placeholder');
assert.equal(gallery.cover('missing-lesson').kind, 'document-placeholder');
const placeholder = gallery.sourceCover({id:'missing-source',kind:'pdf'});
assert(placeholder.src.startsWith('data:image/svg+xml,'), 'Unknown sources use a local neutral icon');
assert(!placeholder.src.includes('research-capstone'), 'Unknown sources never borrow an unrelated lesson');
const html = gallery.coverMarkup(placeholder, {href:'https://example.test/?x="unsafe"',title:'A <title>',badge:'PDF'});
assert(html.includes('target="_blank" rel="noopener noreferrer"'));
assert(html.includes('aria-label="A &lt;title&gt;"'));
assert(html.includes('&quot;unsafe&quot;'));
assert(!html.includes('<title>'));
const card = gallery.card({id:'missing-lesson',title:'[test] + title',query:'[test]',href:'#/lesson/example'});
assert.equal((card.match(/<a /g) || []).length, 1, 'Ordinary cards retain one focusable link');
assert(card.includes('<mark>[test]</mark>'), 'Search terms with punctuation remain literal');
console.log(JSON.stringify({source_covers:Object.keys(own).length,lesson_covers:Object.keys(context.window.LESSON_COVERS).length,source_rows:rows.length,result:'PASS'}));
