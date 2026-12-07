from pathlib import Path
from html import escape
import json

ROOT = Path(__file__).resolve().parent
P = '20261123-conference-asr-separation-full'


def save(relative, value):
    path = ROOT / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def p(text):
    return '<p>' + text + '</p>'


def math(text):
    return '<div class="math">\\[' + escape(text) + '\\]</div>'


def fmt(value):
    return format(float(value), '.10g') if isinstance(value, (int, float)) else str(value)


def table(headers, rows):
    return '<div class="table-scroll"><table><thead><tr>' + ''.join('<th>' + escape(str(x)) + '</th>' for x in headers) + '</tr></thead><tbody>' + ''.join('<tr>' + ''.join('<td>' + escape(fmt(x)) + '</td>' for x in row) + '</tr>' for row in rows) + '</tbody></table></div>'


def matrix(value, label='列', column_names=None, row_names=None):
    if not value:
        return ''
    if not isinstance(value[0], list):
        value = [value]
    names = column_names or [str(i) for i in range(len(value[0]))]
    return table([label] + names, [[row_names[i] if row_names else i] + list(row) for i, row in enumerate(value)])


def fig(path, caption):
    return '<figure><img src="' + escape(path, quote=True) + '" alt="' + escape(caption, quote=True) + '" loading="lazy"><figcaption>' + caption + '</figcaption></figure>'


def frame(video, seconds, caption, exact=False):
    name = f'frame-exact-{seconds}.webp' if exact else f'frame-{seconds:06d}.webp'
    return fig(f'assets/frames/{video}/{name}', caption)


def paper_figure(source, page, caption):
    return fig(f'assets/papers/conference_asr_separation/{source}/page-{page:03d}.webp', caption)


def source_note(refs):
    links = []
    for r in refs:
        source = r['source']
        if source.startswith('video-'):
            s = r['seconds']
            links.append(f'<a href="https://www.youtube.com/watch?v={source[6:]}&amp;t={int(s)}s">原片 {int(s)//60}:{int(s)%60:02d}</a>')
        elif 'page' in r:
            pg = r['page']
            links.append(f'<a href="assets/readers/{P}-sources.html#{source}-page-{pg}">{source} 第 {pg} 頁</a>')
    return '<p class="source-note">' + '；'.join(links) + '</p>'


def section(sid, title, html, refs, groups=None):
    return {'id': sid, 'title': title, 'html': html + source_note(refs),
            'source_refs': refs, 'example_groups': groups or []}
