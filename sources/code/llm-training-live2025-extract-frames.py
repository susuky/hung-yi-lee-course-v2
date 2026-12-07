from pathlib import Path
import json, subprocess, io
from concurrent.futures import ThreadPoolExecutor
from PIL import Image, ImageDraw, ImageFont
ROOT=Path(__file__).resolve().parents[2]
VIDEO=ROOT/'sources/video/llm-training-live2025-LJbmRPArBOg.mp4'
DEST=ROOT/'assets/frames/llm-training-live2025-LJbmRPArBOg'
DEST.mkdir(parents=True,exist_ok=True)
QA=ROOT/'.qa/llm-training-live2025'
QA.mkdir(parents=True,exist_ok=True)
TIMES=list(range(30,13010,180))+[13005]
FFMPEG=r'D:\TOBI-Windows-Downloader\tools\ffmpeg.exe'
def extract(sec):
    path=DEST/f'frame-{sec:06d}.webp'
    if not path.exists():
        raw=subprocess.check_output([FFMPEG,'-hide_banner','-loglevel','error','-threads','1','-ss',str(sec),'-i',str(VIDEO),'-frames:v','1','-f','image2pipe','-vcodec','png','-threads','1','-'])
        im=Image.open(io.BytesIO(raw)).convert('RGB')
        im.save(path,quality=90)
    with Image.open(path) as im: return {'seconds':sec,'path':str(path.relative_to(ROOT)).replace('\\','/'),'width':im.width,'height':im.height}
with ThreadPoolExecutor(max_workers=2) as pool: records=list(pool.map(extract,TIMES))
font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',22)
for k in range(0,len(records),12):
    sheet=Image.new('RGB',(1280,672),'#e8eaee');draw=ImageDraw.Draw(sheet)
    for j,r in enumerate(records[k:k+12]):
        x=(j%4)*320;y=(j//4)*224
        draw.text((x+6,y+4),f"{r['seconds']//60:02}:{r['seconds']%60:02}  ({r['seconds']} s)",fill='#171717',font=font)
        with Image.open(ROOT/r['path']) as im: sheet.paste(im.resize((320,180)),(x,y+38))
    sheet.save(QA/f'video-contact-{k//12+1:02d}.webp',quality=88)
(ROOT/'sources/notes/llm-training-live2025-frame-candidates-20261112.json').write_text(json.dumps({'video_id':'LJbmRPArBOg','frames':records,'reviewed_contact_sheets':[],'individually_reviewed':[]},ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'frames':len(records),'contact_sheets':(len(records)+11)//12}),flush=True)
