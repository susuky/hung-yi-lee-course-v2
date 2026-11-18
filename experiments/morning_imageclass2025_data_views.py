from pathlib import Path
import json
from collections import Counter
import numpy as np
from PIL import Image, ImageDraw, ImageFont
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"sources/data/morning-imageclass2025"
OUT=ROOT/"assets/experiments/morning-imageclass2025"
OUT.mkdir(parents=True,exist_ok=True)
labels=["anon","mutsumi","nyamuchi","rana","sakiko","soyo","taki","tomori","uika","umiri"]
meta={s:json.loads((DATA/s/(s+".json")).read_text(encoding="utf-8")) for s in ["train","valid","test"]}
font=ImageFont.truetype("C:/Windows/Fonts/msjh.ttc",23)
title=ImageFont.truetype("C:/Windows/Fonts/msjh.ttc",30)
canvas=Image.new("RGB",(1000,1540),"#f7f9fc"); draw=ImageDraw.Draw(canvas)
draw.text((30,15),"官方十種類別：每類第一張訓練圖",font=title,fill="#14243b")
chosen=[]
for k,label in enumerate(labels):
 row=next(r for r in meta["train"] if r["label"]==label)
 chosen.append(row)
 x=(k%2)*500; y=70+(k//2)*290
 with Image.open(DATA/"train"/row["filename"]) as im:
  im=im.convert("RGB").resize((220,220),Image.Resampling.NEAREST)
 canvas.paste(im,(x+20,y+45))
 draw.text((x+20,y+8),f"{k}  {label}  |  ID {row['id']}",font=font,fill="#14243b")
 train_count=sum(r["label"]==label for r in meta["train"])
 valid_count=sum(r["label"]==label for r in meta["valid"])
 draw.text((x+255,y+100),f"train {train_count}",font=font,fill="#14243b")
 draw.text((x+255,y+137),f"valid {valid_count}",font=font,fill="#14243b")
canvas.save(OUT/"ten-classes.webp",quality=92)
with Image.open(DATA/"train/0.png") as im:
 original=im.convert("RGB")
 fixed=original.resize((128,128),Image.Resampling.BILINEAR)
 flipped=fixed.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
canvas=Image.new("RGB",(1080,430),"#f7f9fc");draw=ImageDraw.Draw(canvas)
for k,(name,im) in enumerate([("原圖 150×150",original),("固定縮圖 128×128",fixed),("左右翻轉 128×128",flipped)]):
 draw.text((k*360+20,15),name,font=font,fill="#14243b")
 canvas.paste(im.resize((300,300),Image.Resampling.NEAREST),(k*360+30,65))
draw.text((20,385),"train/0.png · label=tomori → class 7",font=font,fill="#14243b")
canvas.save(OUT/"resize-and-flip.webp",quality=92)
a=np.array(fixed); b=np.array(flipped)
sizes=Counter();modes=Counter();exceptions=[]
for split,rows in meta.items():
 for row in rows:
  with Image.open(DATA/split/row["filename"]) as im:
   sizes[str(im.size)]+=1;modes[im.mode]+=1
   if im.size!=(150,150) or im.mode!="RGB": exceptions.append(dict(split=split,**row,size=list(im.size),mode=im.mode))
result=dict(gallery_rows=chosen,original_sizes=dict(sizes),original_modes=dict(modes),size_or_mode_exceptions=exceptions,
 sample=dict(id=0,label="tomori",class_index=7,source_shape=list(np.array(original).shape),
             fixed_shape_hwc=list(a.shape),tensor_shape_chw=[3,128,128],
             pixel_h=64,pixel_w=32,rgb=a[64,32].tolist(),
             tensor_rgb=(a[64,32].astype(float)/255).tolist(),
             flipped_corresponding_w=95,flipped_rgb=b[64,95].tolist()))
path=ROOT/"experiments/output/morning-imageclass2025/data-views.json"
path.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
print(json.dumps(result,ensure_ascii=False),flush=True)
