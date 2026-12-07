from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.request import Request, urlopen
from datetime import datetime, timezone
import json
import pypdfium2 as pdfium

ROOT = Path(__file__).resolve().parent
PREFIX = '20261123-conference-asr-separation-full'
SOURCES = [
    ('worse-wer-bleu-acl2020', 'https://aclanthology.org/2020.acl-main.533.pdf', 'ACL 2020 proceedings, pp. 5998–6003', 'OybkIdSNKSc'),
    ('asr-embedding-icassp2020', 'https://arxiv.org/pdf/1910.12740v2', 'arXiv 1910.12740v2, 2020-02-05', '1j46kdawA4Q'),
    ('asv-defense-icassp2020', 'https://arxiv.org/pdf/2003.03065v1', 'arXiv 2003.03065v1, 2020-03-06', 'sKwz5GvxGgI'),
    ('pit-icassp2020', 'https://arxiv.org/pdf/1910.12706v1', 'arXiv 1910.12706v1, 2019-10-28', 'RUhkc6ihyYI'),
    ('meta-asr-icassp2020', 'https://arxiv.org/pdf/1910.12094v1', 'arXiv 1910.12094v1, 2019-10-26', 'goav0eXKPwg'),
    ('mockingjay-icassp2020', 'https://arxiv.org/pdf/1910.12638v2', 'arXiv 1910.12638v2, 2020-02-02', 'JlOSyRNFjOw'),
]

def acquire(row):
    sid, url, version, video = row
    dest = ROOT/'sources/papers'/f'{PREFIX}-{sid}.pdf'
    dest.parent.mkdir(parents=True, exist_ok=True)
    item = {'source_id': sid, 'url': url, 'version': version, 'video_id': video,
            'path': str(dest.relative_to(ROOT)), 'status': 'pending', 'read_status': 'unread'}
    try:
        if not dest.exists():
            with urlopen(Request(url, headers={'User-Agent': 'Mozilla/5.0'}), timeout=35) as response:
                payload = response.read()
                item['resolved_url'] = response.url
            if not payload.startswith(b'%PDF'):
                raise ValueError('Response is not a PDF')
            dest.write_bytes(payload)
        item['bytes'] = dest.stat().st_size
        item['status'] = 'downloaded'
        print(json.dumps(item, ensure_ascii=False), flush=True)
    except Exception as exc:
        item['status'] = 'download_error'
        item['error'] = str(exc)
        print(json.dumps(item, ensure_ascii=False), flush=True)
    return item

def render(item):
    if item['status'] != 'downloaded':
        return item
    sid = item['source_id']
    doc = pdfium.PdfDocument(str(ROOT/item['path']))
    directory = ROOT/'assets/papers/conference_asr_separation'/sid
    directory.mkdir(parents=True, exist_ok=True)
    pages = []
    for i in range(len(doc)):
        page = doc[i]
        textpage = page.get_textpage()
        text = textpage.get_text_range()
        textpage.close()
        bitmap = page.render(scale=1700/page.get_width())
        image = bitmap.to_pil()
        path = directory/f'page-{i+1:03d}.webp'
        image.save(path, format='WEBP', quality=94)
        pages.append({'page': i+1, 'text': text, 'image': str(path.relative_to(ROOT)),
                      'width': image.width, 'height': image.height})
        bitmap.close()
        page.close()
    doc.close()
    output = ROOT/'sources/text'/f'{PREFIX}-{sid}.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(pages, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    item.update({'pages': len(pages), 'text': str(output.relative_to(ROOT)),
                 'page_images': [p['image'] for p in pages], 'status': 'downloaded_rendered_unread'})
    print('RENDERED '+sid+' '+str(len(pages)), flush=True)
    return item

if __name__ == '__main__':
    results = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        for task in as_completed([pool.submit(acquire, row) for row in SOURCES]):
            results.append(task.result())
    results = [render(x) for x in sorted(results, key=lambda x:x['source_id'])]
    output = ROOT/'sources/notes'/f'{PREFIX}-primary-acquisition.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({'created_utc':datetime.now(timezone.utc).isoformat(),
                                 'sources':results},ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(str(output), flush=True)
