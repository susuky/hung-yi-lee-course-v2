from pathlib import Path
import json,subprocess,urllib.request
from concurrent.futures import ThreadPoolExecutor
from PIL import Image,ImageDraw
ROOT=(Path(__file__).resolve().parents[1] / 'course')
sets={"gkAyqoQkOSk":[469,1040,2220,4169],"CbIPjrOj2Tc":[6190,6235,6305,6435,6532,6600,6650,6720,6810,6855,6950,7090,7175,7260,7300,7398,7480,7550,7840,7950,8015,8070,8125,8180,8240,8270,8325,8410,8448,8520,8580,8650,8800,8860,8908]}
ffmpeg=r"D:\TOBI-Windows-Downloader\tools\ffmpeg.exe"
for vid,times in sets.items():
    target=ROOT/"assets/frames"/vid;target.mkdir(parents=True,exist_ok=True)
    def extract(t):
        out=target/f"frame-{t:06d}.jpg"
        if not out.exists():subprocess.run([ffmpeg,"-hide_banner","-loglevel","error","-ss",str(t),"-i",str(ROOT/"sources/video"/f"{vid}.mp4"),"-frames:v","1","-q:v","3","-threads","1","-y",str(out)],check=True)
        with Image.open(out) as im:size=im.size
        return dict(seconds=t,path=str(out.relative_to(ROOT)).replace(chr(92),"/"),width=size[0],height=size[1])
    with ThreadPoolExecutor(max_workers=2) as pool:records=list(pool.map(extract,times))
    for start in range(0,len(records),12):
        canvas=Image.new("RGB",(1600,750),"white");draw=ImageDraw.Draw(canvas)
        for i,r in enumerate(records[start:start+12]):
            with Image.open(ROOT/r["path"]) as im:
                im.thumbnail((400,225));x=i%4*400;y=i//4*250;canvas.paste(im,(x,y))
                draw.text((x+5,y+228),f"{r['seconds']//60:02d}:{r['seconds']%60:02d} / {r['seconds']}s",fill="black")
        name=("spring-extra" if vid=="gkAyqoQkOSk" else "autumn")+f"-{start//12+1:02d}.jpg"
        out=ROOT.parent / ".qa/speech-frame-contacts"/name;canvas.save(out,quality=86)
        print(str(out.relative_to(ROOT)),flush=True)
    (ROOT/"sources/notes"/f"speech-{vid}-extra-candidates.json").write_text(json.dumps({"video_id":vid,"candidates":records},ensure_ascii=False,indent=2),encoding="utf-8")
print("Extra frame extraction completed.",flush=True)
