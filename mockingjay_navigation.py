from pathlib import Path
from html.parser import HTMLParser
from urllib.parse import urlsplit,parse_qs,unquote
import json,re
ROOT=Path(__file__).resolve().parent
P='20261123-conference-asr-separation-full';LID='mockingjay-2020'
draft=json.loads((ROOT/f'sources/drafts/{LID}.json').read_text())
reader_path=f'assets/readers/{P}-mockingjay-sources.html'
class Scan(HTMLParser):
    def __init__(self):super().__init__();self.ids=set();self.targets=[]
    def handle_starttag(self,tag,attrs):
        a=dict(attrs)
        if 'id' in a:self.ids.add(a['id'])
        for k in ['href','src']:
            if a.get(k):self.targets.append((tag,a[k]))
dscan=Scan()
for s in draft['sections']:dscan.ids.add(s['id']);dscan.feed(s['html'])
rscan=Scan();rscan.feed((ROOT/reader_path).read_text())
findings=[];paths=set();checked=0
for context,scan in [('draft',dscan),(reader_path,rscan)]:
    for tag,target in scan.targets:
        u=urlsplit(target)
        if u.scheme or u.netloc:continue
        frag=u.fragment
        if frag.startswith('/lesson/'):
            lesson=frag.split('?',1)[0].split('/')[-1]
            sid=parse_qs(frag.partition('?')[2]).get('section',[None])[0]
            if lesson==LID and sid and sid not in dscan.ids:findings.append({'target':target,'reason':'unknown section'})
            checked+=1;continue
        if not u.path:
            ids=dscan.ids if context=='draft' else rscan.ids
            if frag and frag not in ids:findings.append({'target':target,'context':context,'reason':'unknown fragment'})
            checked+=1;continue
        path=(ROOT/unquote(u.path)) if context=='draft' else (ROOT/Path(context).parent/unquote(u.path))
        rel=path.resolve().relative_to(ROOT.resolve()).as_posix();paths.add(rel)
        if rel==reader_path and frag and frag not in rscan.ids:findings.append({'target':target,'reason':'unknown source anchor'})
        checked+=1
for q in draft['exercises']:
    if q['section_id'] not in dscan.ids:findings.append({'question':q['id'],'reason':'unknown section'})
    if len(q['options'])!=4 or len(q['option_explanations'])!=4 or q['answer'] not in range(4):findings.append({'question':q['id'],'reason':'quiz fields'})
cards=json.loads((ROOT/f'sources/notes/{P}-mockingjay-source-cards.json').read_text())
for c in cards:
    for k in ['local_path','transcript_record','frames_manifest','reading_record','text_path']:
        if c.get(k):paths.add(c[k])
    paths.update(c.get('files',[]))
    for ref in c.get('section_refs',[]):
        if ref['id'] not in dscan.ids:findings.append({'card':c['id'],'reason':'unknown section ref'})
idx=json.loads((ROOT/f'sources/notes/{P}-mockingjay-video-index.json').read_text())
end=0
for s in idx['segments']:
    if s['start']!=end:findings.append({'segment':s['id'],'reason':'timeline gap'})
    end=s['end']
    if s['primary_section'] not in [r['id'] for r in s['section_refs']]:findings.append({'segment':s['id'],'reason':'primary not in refs'})
if abs(end-900.005442)>1e-8:findings.append({'reason':'end mismatch'})
paths.update([f'sources/notes/{P}-mockingjay-original-tables.json',f'sources/notes/{P}-mockingjay-source-reading.json'])
report={'status':'PASS' if not findings else 'FAIL','html_targets':checked,'section_ids':len(dscan.ids),
        'reader_ids':len(rscan.ids),'local_dependencies':sorted(paths),'findings':findings,
        'existence_check':'separate Windows D project .NET File.Exists pass'}
(ROOT/f'sources/notes/{P}-mockingjay-navigation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
(ROOT/f'sources/notes/{P}-mockingjay-dependency-paths.json').write_text(json.dumps(sorted(paths),ensure_ascii=False,indent=2)+'\n')
print(json.dumps({'status':report['status'],'html_targets':checked,'dependencies':len(paths),'findings':findings},ensure_ascii=False))
