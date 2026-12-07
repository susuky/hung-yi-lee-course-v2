"""Extract source pages, notebook images and a first pass of real lecture frames."""
from pathlib import Path
import json,re,base64,io,subprocess
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parents[2]
qa=ROOT/".qa/morning-speechgen2025-visuals";qa.mkdir(parents=True,exist_ok=True)
frames=ROOT/"assets/frames/morning-speechgen2025";frames.mkdir(parents=True,exist_ok=True)
slides=ROOT/"assets/slides/morning-speechgen2025";slides.mkdir(parents=True,exist_ok=True)
font=ImageFont.truetype("C:/Windows/Fonts/msjh.ttc",24)
def board(paths,label,prefix,each=6):
    saved=[]
    for offset in range(0,len(paths),each):
        selected=paths[offset:offset+each]
        width=800; height=490
        canvas=Image.new("RGB",(width*2,height*((len(selected)+1)//2)),"white")
        draw=ImageDraw.Draw(canvas)
        for j,p in enumerate(selected):
            with Image.open(p) as im:
                im=im.convert("RGB");im.thumbnail((780,440))
                x=(j%2)*width;y=(j//2)*height
                canvas.paste(im,(x+(width-im.width)//2,y+40))
                draw.text((x+12,y+7),label(p),font=font,fill="black")
        out=qa/f"{prefix}-{offset//each+1:02d}.webp"
        canvas.save(out,quality=90);saved.append(out.relative_to(ROOT).as_posix())
    return saved
pages=[ROOT/f"assets/slides/genai-ml2025-hw10/page-{i:03d}.webp" for i in range(1,57)]
pdf_boards=board(pages,lambda p:f"PDF page {int(p.stem.split('-')[-1])}","pdf-contact")
nb=json.loads((ROOT/"sources/code/morning-speechgen2025-official.ipynb").read_text(encoding="utf-8"))
embedded=[]
for i,c in enumerate(nb["cells"]):
    for j,m in enumerate(re.finditer(r"data:image/([^;]+);base64,([A-Za-z0-9+/=]+)","".join(c["source"]))):
        im=Image.open(io.BytesIO(base64.b64decode(m.group(2)))).convert("RGB")
        out=slides/f"notebook-cell-{i:02d}-{j}.webp";im.save(out,quality=92)
        embedded.append(dict(cell=i,path=out.relative_to(ROOT).as_posix(),size=list(im.size)))
times=list(range(30,2830,60))+[2820]
for t in times:
    out=frames/f"frame-{t:06d}.webp"
    subprocess.run([r"D:\TOBI-Windows-Downloader\tools\ffmpeg.exe","-hide_banner","-loglevel","error","-y",
        "-ss",str(t),"-i",str(ROOT/"sources/video/morning-speechgen2025-FDxg0mtFKZo.mp4"),
        "-threads","2","-frames:v","1","-c:v","libwebp","-quality","92",str(out)],check=True)
frame_paths=[frames/f"frame-{t:06d}.webp" for t in times]
frame_boards=board(frame_paths,lambda p:f"Video {int(p.stem.split('-')[-1])} s","frames-contact")
record=dict(pdf_pages=56,pdf_pages_paths=[p.relative_to(ROOT).as_posix() for p in pages],
    pdf_boards=pdf_boards,notebook_embedded=embedded,candidate_times=times,frame_boards=frame_boards,
    author_viewed=False)
(ROOT/"sources/notes/morning-speechgen2025-source-visuals-20261111.json").write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding="utf-8")
print(json.dumps({"pdf_boards":len(pdf_boards),"embedded":embedded,"frame_boards":len(frame_boards),"frames":len(times)},ensure_ascii=False),flush=True)
