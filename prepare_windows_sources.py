from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from urllib.request import Request, urlopen
from PIL import Image
import fitz
import json
import sys

root=Path(sys.argv[1])
P='20261123-conference-asr-separation-full'
rows=[
 ('worse-wer-bleu-acl2020','https://aclanthology.org/2020.acl-main.533.pdf',6),
 ('asr-embedding-icassp2020','https://arxiv.org/pdf/1910.12740v2',5),
 ('asv-defense-icassp2020','https://arxiv.org/pdf/2003.03065v1',5),
 ('pit-icassp2020','https://arxiv.org/pdf/1910.12706v1',5),
 ('meta-asr-icassp2020','https://arxiv.org/pdf/1910.12094v1',5),
 ('mockingjay-icassp2020','https://arxiv.org/pdf/1910.12638v2',5),
 ('bleu-acl2002','https://aclanthology.org/P02-1040.pdf',8),
 ('muse-iclr2018','https://arxiv.org/pdf/1710.04087v3',14),
]
def download(row):
    sid,url,n=row
    path=root/'sources/papers'/f'{P}-{sid}.pdf'
    path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists():
        with urlopen(Request(url,headers={'User-Agent':'Mozilla/5.0'}),timeout=60) as r:
            data=r.read()
        if not data.startswith(b'%PDF'):raise ValueError(sid+' response is not PDF')
        path.write_bytes(data)
    print('PDF '+sid+' '+str(path.stat().st_size),flush=True)
    return row
with ThreadPoolExecutor(max_workers=3) as pool:
    acquired=list(pool.map(download,rows))
records=[]
for sid,url,expected in acquired:
    pdf=root/'sources/papers'/f'{P}-{sid}.pdf'
    doc=fitz.open(pdf)
    assert len(doc)==expected,(sid,len(doc),expected)
    paths=[]
    out=root/'assets/papers/conference_asr_separation'/sid
    out.mkdir(parents=True,exist_ok=True)
    for i,page in enumerate(doc):
        path=out/f'page-{i+1:03d}.webp'
        if not path.exists():
            pix=page.get_pixmap(matrix=fitz.Matrix(1700/page.rect.width,1700/page.rect.width),alpha=False)
            Image.frombytes('RGB',(pix.width,pix.height),pix.samples).save(path,'WEBP',quality=94)
        paths.append(path.relative_to(root).as_posix())
    doc.close()
    records.append({'source_id':sid,'url':url,'pdf':pdf.relative_to(root).as_posix(),'pages':expected,'images':paths})
    print('RENDERED '+sid+' '+str(expected),flush=True)
dest=root/'sources/notes'/f'{P}-windows-primary-files.json'
dest.parent.mkdir(parents=True,exist_ok=True)
dest.write_text(json.dumps({'status':'PASS','sources':records},ensure_ascii=False,indent=2),encoding='utf-8')
print('COMPLETE '+str(dest),flush=True)
