from __future__ import annotations
import argparse, json, subprocess
from pathlib import Path
from PIL import Image, ImageDraw
ROOT = (Path(__file__).resolve().parents[1] / 'course')
TOOLS = Path('D:/TOBI-Windows-Downloader/tools')
def extract(video_id, seconds):
    video = next((p for p in (ROOT/'sources/video').glob(video_id+'.*') if p.suffix in {'.mp4','.webm','.mkv'}), None)
    if video is None: raise FileNotFoundError(video_id)
    folder = ROOT/'assets/frames'/video_id
    folder.mkdir(parents=True,exist_ok=True)
    records = []
    for sec in sorted(set(seconds)):
        name = f'frame-{int(sec):06d}.webp'
        target = folder/name
        if not target.exists():
            subprocess.run([str(TOOLS/'ffmpeg.exe'),'-hide_banner','-loglevel','error','-ss',str(sec),'-i',str(video),'-frames:v','1','-vf',"scale='min(1280,iw)':-2",'-c:v','libwebp','-quality','90','-y',str(target)],check=True)
        with Image.open(target) as im:
            im.verify()
        records.append({'path':target.relative_to(ROOT).as_posix(),'seconds':sec,'video_url':f'https://www.youtube.com/watch?v={video_id}&t={int(sec)}s'})
    manifest=ROOT/'sources/frames'/f'{video_id}.json'
    manifest.parent.mkdir(parents=True,exist_ok=True)
    if manifest.exists():
        prior=json.loads(manifest.read_text(encoding='utf-8')).get('frames',[])
        records=list({r['seconds']:r for r in prior+records}.values())
        records.sort(key=lambda r:r['seconds'])
    manifest.write_text(json.dumps({'video_id':video_id,'source_video':video.relative_to(ROOT).as_posix(),'frames':records},ensure_ascii=False,indent=2),encoding='utf-8')
    qa=ROOT.parent / '.qa/contact-sheets';qa.mkdir(parents=True,exist_ok=True)
    sheets=[]
    for start in range(0,len(records),9):
        group=records[start:start+9]
        sheet=Image.new('RGB',(1440,3*294),(244,243,239))
        draw=ImageDraw.Draw(sheet)
        for n,record in enumerate(group):
            im=Image.open(ROOT/record['path']).convert('RGB'); im.thumbnail((480,270))
            x=(n%3)*480;y=(n//3)*294
            sheet.paste(im,(x,y));draw.text((x+8,y+273),str(record['seconds'])+'s',fill=(25,25,25))
        path=qa/f'{video_id}-{start//9+1}.jpg';sheet.save(path,quality=90)
        sheets.append(path.relative_to(ROOT).as_posix())
    print(json.dumps({'video_id':video_id,'frames':len(records),'sheets':sheets},ensure_ascii=False),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('video_id');p.add_argument('seconds',nargs='+',type=float);a=p.parse_args();extract(a.video_id,a.seconds)
