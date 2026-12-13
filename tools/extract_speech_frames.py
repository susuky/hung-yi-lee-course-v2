from pathlib import Path
import json,subprocess
from concurrent.futures import ThreadPoolExecutor
from PIL import Image,ImageDraw
ROOT=(Path(__file__).resolve().parents[1] / 'course')
VID="gkAyqoQkOSk"
TIMES=[30,93,191,282,409,445,512,584,682,764,829,928,1002,1110,1225,1292,1378,1450,1595,1696,1796,1876,1960,2074,2174,2274,2415,2490,2555,2650,2735,2810,2905,2950,3025,3160,3280,3367,3445,3523,3587,3661,3718,3770,3903,3979,4062,4145,4210,4305,4375,4440,4510,4565,4765,4870,4955,5064,5133,5202,5278,5327,5395,5458]
target=ROOT/"assets/frames"/VID
target.mkdir(parents=True,exist_ok=True)
ffmpeg=r"D:\TOBI-Windows-Downloader\tools\ffmpeg.exe"
def extract(t):
    out=target/f"frame-{t:06d}.jpg"
    if not out.exists():
        subprocess.run([ffmpeg,"-hide_banner","-loglevel","error","-ss",str(t),"-i",str(ROOT/"sources/video"/f"{VID}.mp4"),"-frames:v","1","-q:v","3","-threads","1","-y",str(out)],check=True)
    with Image.open(out) as im: size=im.size
    return {"seconds":t,"path":str(out.relative_to(ROOT)).replace(chr(92),"/"),"width":size[0],"height":size[1]}
with ThreadPoolExecutor(max_workers=2) as pool:
    records=list(pool.map(extract,TIMES))
qa=ROOT.parent / ".qa/speech-frame-contacts";qa.mkdir(parents=True,exist_ok=True)
for start in range(0,len(records),12):
    items=records[start:start+12]
    canvas=Image.new("RGB",(4*400,3*250),"white")
    draw=ImageDraw.Draw(canvas)
    for i,r in enumerate(items):
        with Image.open(ROOT/r["path"]) as im:
            im.thumbnail((400,225));x=(i%4)*400;y=(i//4)*250
            canvas.paste(im,(x,y))
            draw.text((x+5,y+228),f"{r['seconds']//60:02d}:{r['seconds']%60:02d} / {r['seconds']}s",fill="black")
    dest=qa/f"spring-{start//12+1:02d}.jpg"
    canvas.save(dest,quality=86)
    print(str(dest.relative_to(ROOT)),flush=True)
(ROOT/"sources/notes/speech-spring-frame-candidates.json").write_text(json.dumps({"video_id":VID,"selection":"Concept-driven candidates from complete subtitle and PDF reading.","candidates":records},ensure_ascii=False,indent=2),encoding="utf-8")
print("Extracted",len(records),"candidates.",flush=True)
