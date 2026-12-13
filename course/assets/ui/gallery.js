/* Shared visual entry for every collection of learning materials. */
(function () {
  'use strict';
  const esc = value => String(value == null ? '' : value).replace(/[&<>"']/g, character => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[character]));
  function placeholder(video) {
    const symbol = video
      ? '<rect x="232" y="126" width="176" height="148" rx="18"/><path d="m302 166 52 34-52 34Z" fill="#6d7f98" stroke="none"/>'
      : '<path d="M260 112h90l38 38v138H252V120a8 8 0 0 1 8-8Z"/><path d="M350 112v38h38M278 186h84M278 212h84M278 238h58"/>';
    const svg = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 400"><rect width="640" height="400" fill="#f3f5f9"/><g fill="#fff" stroke="#8798af" stroke-width="8" stroke-linecap="round" stroke-linejoin="round">' + symbol + '</g></svg>';
    return {src:'data:image/svg+xml,' + encodeURIComponent(svg),alt:video ? '影片來源' : '文件來源',width:640,height:400,kind:video ? 'video-placeholder' : 'document-placeholder'};
  }
  const documentPlaceholder = placeholder(false);
  const videoPlaceholder = placeholder(true);
  function cover(id) {
    return (window.LESSON_COVERS || {})[id] || documentPlaceholder;
  }
  function sourceCover(source, related) {
    source = source || {};
    related = Array.isArray(related) ? related : (related && related.related) || [];
    const sources = window.SOURCE_COVERS || {};
    const ids = [source.id, source.video_id, ...(source.material_ids || []), ...(source.video_ids || [])];
    for (const id of ids) {
      if (sources[id]) return sources[id];
    }
    const lessons = window.LESSON_COVERS || {};
    const lessonIds = [...(source.ready_lesson_ids || []), ...(source.lesson_ids || []), ...related.map(item => typeof item === 'string' ? item : item.id)];
    for (const id of lessonIds) {
      if (lessons[id]) return lessons[id];
    }
    const video = [source.kind, source.media_type].some(kind => /^(video|youtube|legacy_video)$/.test(kind || '')) || /(?:youtube\.com|youtu\.be)\//.test(source.url || '') || !!source.video_id || (source.video_ids || []).length > 0;
    return video ? videoPlaceholder : documentPlaceholder;
  }
  function coverMarkup(picture, options) {
    options = options || {};
    picture = typeof picture === 'string' ? {src:picture} : picture || documentPlaceholder;
    const tag = options.href ? 'a' : 'div';
    const external = options.external === undefined ? /^https?:\/\//.test(options.href || '') : options.external;
    const link = options.href ? ' href="' + esc(options.href) + '"' + (external ? ' target="_blank" rel="noopener noreferrer"' : '') + (options.title ? ' aria-label="' + esc(options.title) + '"' : '') : '';
    const alt = String(options.alt || picture.alt || options.title || '').slice(0,180);
    return '<' + tag + ' class="gallery-cover"' + link + '><img src="' + esc(picture.src) + '" alt="' + esc(alt) + '" width="' + esc(picture.width || 640) + '" height="' + esc(picture.height || 400) + '" loading="' + (options.eager ? 'eager' : 'lazy') + '" decoding="async">' +
      (options.badge ? '<span class="gallery-badge">' + esc(options.badge) + '</span>' : '') + '</' + tag + '>';
  }
  function marked(value, query) {
    const text = String(value == null ? '' : value);
    const words = String(query || '').trim().split(/\s+/).filter(Boolean).sort((a,b) => b.length - a.length);
    if (!words.length) return esc(text);
    const regex = new RegExp(words.map(word => word.replace(/[.*+?^$(){}|[\]\\]/g,'\\$&')).join('|'), 'gi');
    let result = '', start = 0;
    for (const match of text.matchAll(regex)) {
      result += esc(text.slice(start, match.index)) + '<mark>' + esc(match[0]) + '</mark>';
      start = match.index + match[0].length;
    }
    return result + esc(text.slice(start));
  }
  function card(item) {
    const picture = item.image || cover(item.id);
    const heading = [2,3,4].includes(item.heading) ? item.heading : 2;
    const meta = Array.isArray(item.meta) ? item.meta : item.meta ? [item.meta] : [];
    const progress = item.progress;
    const meter = progress && Number(progress.max) > 0 ? '<progress class="gallery-progress" value="' + esc(progress.value || 0) + '" max="' + esc(progress.max) + '" aria-label="' + esc(progress.label || '閱讀進度') + '"></progress>' : '';
    return '<li class="gallery-item"><a class="gallery-card" href="' + esc(item.href || '#/') + '"'+(item.title?' title="'+esc(item.title)+'"':'')+'>' +
      coverMarkup(picture, {alt:item.alt, title:item.title, badge:item.badge, eager:item.eager}) +
      '<div class="gallery-body"><h' + heading + '>' + marked(item.title, item.query) + '</h' + heading + '>' +
      (item.summary ? '<p class="gallery-summary">' + marked(item.summary,item.query) + '</p>' : '') +
      '<div class="gallery-meta">' + meta.filter(value => value !== '' && value != null).map(value => '<span>' + esc(typeof value === 'object' ? value.text : value) + '</span>').join('') + '</div>' +
      meter + '</div></a></li>';
  }
  function list(items, options) {
    options = options || {};
    return '<ul class="gallery-grid' + (options.className ? ' ' + esc(options.className) : '') + '" role="list"' + (options.label ? ' aria-label="' + esc(options.label) + '"' : '') + '>' +
      items.map(item => typeof item === 'string' ? item : card(item)).join('') + '</ul>';
  }
  window.LectureGallery = Object.freeze({cover,sourceCover,coverMarkup,card,list});
}());
