from pathlib import Path
from datetime import datetime,timezone
import sys,json,shutil,re,base64
sys.path.insert(0,'C:/Users/hpisj/mambaforge/Lib/site-packages')
from PIL import Image

ROOT=Path(sys.argv[1]);D=Path(sys.argv[2])
AUTHOR=Path('C:/Users/hpisj/AppData/Local/Temp/hylee-unpaired-codeswitch-media')
TEMPLATE=Path('C:/Users/hpisj/AppData/Local/Temp/hylee-seqrq-complete-20261123')
A='20261123-unpaired-codeswitch-full';P='20261123-codeswitch-complete-full';H='20261123-remaining-channel-full'
VID='qf0j0A0-SVM';LID='code-switching-language-model-monolingual-2020';LAB='assets/labs/unpaired_codeswitch_2020'
ROOT.mkdir(parents=True,exist_ok=True);copied=set();frames=[];plots=[]
def cp(rel,src=None):
    if src is None:src=next((b/rel for b in [AUTHOR,D,TEMPLATE] if (b/rel).is_file()),None)
    if src is None:raise FileNotFoundError(rel)
    target=ROOT/rel;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,target);copied.add(rel)
def rd(rel):return json.loads((ROOT/rel).read_text(encoding='utf-8-sig'))
def wr(rel,obj):
    path=ROOT/rel;path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
for path in (D/'sources/notes').glob(A+'-codeswitch*.json'):cp(path.relative_to(D).as_posix())
for path in (D/'sources/web').glob(A+'-codeswitch*'):
    if path.is_file():cp(path.relative_to(D).as_posix())
for version in ['v1','v2']:
    cp(f'sources/papers/{A}-codeswitch-icassp-{version}.pdf');cp(f'sources/text/{A}-codeswitch-icassp-{version}.json')
for folder in [f'assets/papers/{A}-codeswitch-icassp-v1',f'assets/papers/{A}-codeswitch-icassp-v2',f'assets/frames/{VID}','assets/vendor/katex']:
    for path in (D/folder).rglob('*'):
        if path.is_file():cp(path.relative_to(D).as_posix())
for path in (D/LAB).glob('codeswitch*'):
    if path.is_file():cp(path.relative_to(D).as_posix())
for variant in ['default','custom']:
    for path in (D/LAB/'notebook-output'/f'codeswitch-{variant}').rglob('*'):
        if path.is_file():cp(path.relative_to(D).as_posix())
for path in (D/'.qa').glob('*codeswitch*.py'):cp(path.relative_to(D).as_posix())
for suffix in ['acquisition','stt','frames']:cp(f'sources/notes/{H}-{VID}-{suffix}.json')
cp('sources/video/'+VID+'.mp4');cp('sources/frames/'+VID+'.json');cp('styles.css')
for clip in rd(f'sources/notes/{H}-{VID}-stt.json')['clips']:cp(clip['path'])
for path in (D/'.qa/contact-sheets').glob(VID+'*.jpg'):cp(path.relative_to(D).as_posix())
checkpoint=f'sources/notes/{A}-codeswitch-source-reading-checkpoint.json'
record=rd(checkpoint)
record['remaining_video_inputs']=[q for item in record['remaining_video_inputs'] for q in ([f'.qa/contact-sheets/{VID}-{i}.jpg'for i in range(1,6)]if item==f'.qa/contact-sheets/{VID}-1.jpg through -5.jpg'else[item])]
wr(checkpoint,record)
for rel in ['.qa/speech_portable_template.py','reader-template/style.css','reader-template/viewer-and-script.html']:cp(rel,TEMPLATE/rel)
for path in sorted((ROOT/'assets/frames'/VID).glob('frame-*.webp')):
    with Image.open(path) as im:width,height=im.size
    frames.append({'path':path.relative_to(ROOT).as_posix(),'seconds':int(re.search(r'(\d+)\.webp$',path.name)[1]),'width':width,'height':height})
for variant in ['default','custom']:
    source=ROOT/LAB/f'codeswitch-{variant}.ipynb';rel='notebooks/'+LID+('-custom' if variant=='custom' else '')+'.ipynb'
    cp(rel,source);nb=rd(rel);cells=[c for c in nb['cells'] if c['cell_type']=='code']
    assert len(cells)==10 and all(c.get('execution_count') is not None for c in cells)
    pngs=[o['data']['image/png'] for c in cells for o in c.get('outputs',[]) if 'image/png' in o.get('data',{})]
    assert len(pngs)==4
    for index,data in enumerate(pngs,1):
        rel=f'{LAB}/plots-codeswitch/codeswitch-{variant}-{index}.png';target=ROOT/rel;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(base64.b64decode(data))
        with Image.open(target) as im:width,height=im.size
        plots.append({'group':'codeswitch','variant':variant,'index':index,'path':rel,'width':width,'height':height});copied.add(rel)
wr(f'sources/notes/{P}-media-index.json',{'frames':{VID:frames},'plots':plots})
wr(f'sources/notes/{P}-prepared-inputs.json',{'status':'prepared','created_utc':datetime.now(timezone.utc).isoformat(),'files':sorted(copied),'video_frames':len(frames),'plots':len(plots)})
acq=rd(f'sources/notes/{H}-{VID}-acquisition.json')['videos'][VID]
print(json.dumps({'status':'prepared','files':len(copied),'frames':len(frames),'plots':len(plots),'chapters':acq['metadata'].get('chapters'),'duration':acq['probe']['format']['duration']},ensure_ascii=False),flush=True)
