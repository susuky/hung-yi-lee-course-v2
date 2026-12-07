import json,subprocess
from pathlib import Path
from PIL import Image,ImageOps,ImageDraw
ROOT=Path(__file__).resolve().parents[2]
times=[100,270,300,350,425,470,510,555,620,705,730,790,825,905,965,1020,1140,1180,1235,1300,1375,1445,1500,1560,1640,1700,1765,1800,1840,1910,2040,2100,2150,2210,2295,2395,2460,2520,2555,2590,2645,2695,2720,2750,2790,2855,2915,2960,3010,3060,3110,3180,3240,3290,3335,3360,3395,3420,3450,3470,3500]
folder=ROOT/"assets/frames/morning-imageclass2025"
boards=ROOT/".qa/morning-imageclass2025-visuals"
folder.mkdir(parents=True,exist_ok=True); boards.mkdir(parents=True,exist_ok=True)
for t in times:
 path=folder/f"frame-{t:06d}.webp"
 subprocess.run([r"D:\TOBI-Windows-Downloader\tools\ffmpeg.exe","-hide_banner","-loglevel","error","-y","-ss",str(t),"-i",str(ROOT/"sources/video/morning-imageclass2025-KdoksIDqYV8.mp4"),"-frames:v","1","-c:v","libwebp","-quality","92",str(path)],check=True)
print(json.dumps({"frames":len(times)}),flush=True)
for b,start in enumerate(range(0,len(times),6),1):
 canvas=Image.new("RGB",(1600,1434),"white"); draw=ImageDraw.Draw(canvas)
 for k,t in enumerate(times[start:start+6]):
  im=Image.open(folder/f"frame-{t:06d}.webp");im.thumbnail((800,450))
  x=(k%2)*800;y=(k//2)*478
  draw.text((x+5,y+3),f"{t//60:02d}:{t%60:02d} / {t}s",fill="black")
  canvas.paste(im,(x,y+25))
 canvas.save(boards/f"frames-contact-{b:02d}.webp",quality=88)
(ROOT/"sources/notes/morning-imageclass2025-frame-candidates-20261111.json").write_text(json.dumps({"times":times,"path_prefix":"assets/frames/morning-imageclass2025","viewed":False},indent=2),encoding="utf-8")
print(json.dumps({"complete":True,"boards":b}),flush=True)
