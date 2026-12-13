from pathlib import Path
import urllib.request,json
import fitz
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parents[2]
url='https://speech.ee.ntu.edu.tw/~hylee/ml/ml2022-course-data/theory%20(v7).pdf'
pdf=ROOT/'sources/pdf/ml2022-theory-v7.pdf'
if not pdf.exists():
    with urllib.request.urlopen(url,timeout=60) as response: pdf.write_bytes(response.read())
doc=fitz.open(pdf)
pages=[{'page':i+1,'text':p.get_text()} for i,p in enumerate(doc)]
(ROOT/'sources/text/ml2022-theory-v7.json').write_text(json.dumps({'source':url,'pages':pages},ensure_ascii=False,indent=2),encoding='utf-8')
out=ROOT/'assets/slides/ml2022-theory-v7';out.mkdir(parents=True,exist_ok=True)
qa=ROOT/'.qa/pokemon2022';qa.mkdir(parents=True,exist_ok=True)
font=ImageFont.truetype('C:/Windows/Fonts/msjh.ttc',24)
for i,p in enumerate(doc):
    pix=p.get_pixmap(matrix=fitz.Matrix(1.1,1.1),alpha=False)
    image=Image.frombytes('RGB',[pix.width,pix.height],pix.samples)
    image.save(out/f'page-{i+1:03d}.webp',quality=90)
for start in range(0,len(doc),9):
    sheet=Image.new('RGB',(1500,3*330),'#e5e7eb');draw=ImageDraw.Draw(sheet)
    for k in range(start,min(start+9,len(doc))):
        im=Image.open(out/f'page-{k+1:03d}.webp');im.thumbnail((492,285))
        x=(k-start)%3*500;y=(k-start)//3*330
        sheet.paste(im,(x+(500-im.width)//2,y+32))
        draw.text((x+12,y+2),f'Page {k+1}',font=font,fill='black')
    sheet.save(qa/f'theory-contact-{start//9+1:02d}.webp',quality=90)
note={'source':url,'pdf':str(pdf.relative_to(ROOT)).replace('\\','/'),'pages':len(doc),'text':'sources/text/ml2022-theory-v7.json','all_page_images':'assets/slides/ml2022-theory-v7','contact_sheets':(len(doc)+8)//9}
(ROOT/'sources/notes/pokemon2022-material-acquisition-20261112.json').write_text(json.dumps(note,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(note,ensure_ascii=False))
