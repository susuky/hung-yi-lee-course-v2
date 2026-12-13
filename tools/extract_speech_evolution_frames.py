from pathlib import Path
import json,subprocess
from concurrent.futures import ThreadPoolExecutor
from PIL import Image,ImageDraw
ROOT=(Path(__file__).resolve().parents[1] / 'course')
vid="CbIPjrOj2Tc"
times=[805,985,1185,1305,1540,1643,1748,1868,1960,2105,2187,2271,2431,2490,2605,2698,2810,2854,2928,3010,3155,3210,3307,3465,3500,3614,3685,3757,3870,3913,3978,4040,4117,4167,4240,4358,4438,4519,4585,4775,4818,5405,5508]
target=ROOT/"assets/frames"/vid;target.mkdir(parents=True,exist_ok=True)
ffmpeg=r"D:\TOBI-Windows-Downloader\tools\ffmpeg.exe"
def extract(t):
    out=target/f"frame-{t:06d}.jpg"
    if not out.exists():
        subprocess.run([ffmpeg,"-hide_banner","-loglevel","error","-ss",str(t),"-i",str(ROOT/"sources/video"/f"{vid}.mp4"),"-frames:v","1","-q:v","3","-threads","1","-y",str(out)],check=True)
    with Image.open(out) as im:w,h=im.size
    return dict(seconds=t,path=out.relative_to(ROOT).as_posix(),width=w,height=h)
with ThreadPoolExecutor(max_workers=2) as pool:records=list(pool.map(extract,times))
outdir=ROOT.parent / ".qa/speech-evolution-contacts";outdir.mkdir(parents=True,exist_ok=True)
for start in range(0,len(records),12):
    canvas=Image.new("RGB",(1600,750),"white");draw=ImageDraw.Draw(canvas)
    for i,r in enumerate(records[start:start+12]):
        with Image.open(ROOT/r["path"]) as im:
            im.thumbnail((400,225));x=i%4*400;y=i//4*250;canvas.paste(im,(x,y));draw.text((x+5,y+228),f"{r['seconds']//60:02d}:{r['seconds']%60:02d} / {r['seconds']}s",fill="black")
    out=outdir/f"evolution-{start//12+1:02d}.jpg";canvas.save(out,quality=86);print(out.relative_to(ROOT).as_posix(),flush=True)
(ROOT/"sources/notes/speech-evolution-frame-candidates.json").write_text(json.dumps({"video_id":vid,"candidates":records},ensure_ascii=False,indent=2),encoding="utf-8")
print("43 history frame candidates extracted.",flush=True)
