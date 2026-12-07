from pathlib import Path
from html import unescape,escape
from html.parser import HTMLParser
import json,re,sys
from playwright.sync_api import sync_playwright
ROOT=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else Path(__file__).resolve().parent
P='20261123-conference-asr-separation-full'
draft=json.loads((ROOT/'sources/drafts/mockingjay-2020.json').read_text(encoding='utf-8'))
formulas=[]
for sec in draft['sections']:
    for n,x in enumerate(re.findall(r'\\\[(.*?)\\\]',sec['html'],re.S)):
        formulas.append({'section_id':sec['id'],'index':n,'tex':unescape(x)})
qa=ROOT/'.qa/mockingjay-formulas.html';qa.parent.mkdir(parents=True,exist_ok=True)
js=(ROOT/'assets/vendor/katex/katex.min.js').as_uri()
css=(ROOT/'assets/vendor/katex/katex.min.css').as_uri()
styles=(ROOT/'styles.css').as_uri()
html='<!doctype html><meta charset="utf-8"><link rel="stylesheet" href="'+css+'"><link rel="stylesheet" href="'+styles+'"><style>body{display:block;background:white}.test{width:280px;box-sizing:content-box;font-size:16px;padding:0;margin:20px}.math{margin:0;max-width:none}</style>'
for i,x in enumerate(formulas):html+='<div class="test"><div class="math" id="f'+str(i)+'"></div></div>'
html+='<script src="'+js+'"></script><script>window.input='+json.dumps(formulas,ensure_ascii=False).replace('</','<\\/')+';window.err=[];input.forEach((x,i)=>{try{katex.render(x.tex,document.getElementById("f"+i),{displayMode:true,throwOnError:true,strict:"error"})}catch(e){err.push({index:i,section_id:x.section_id,error:String(e)})}});</script>'
qa.write_text(html,encoding='utf-8')
with sync_playwright() as p:
    browser=p.chromium.launch(executable_path='C:/Program Files/Google/Chrome/Application/chrome.exe',headless=True)
    page=browser.new_page(viewport={'width':390,'height':900})
    page.goto(qa.as_uri(),wait_until='load')
    page.evaluate('document.fonts.ready')
    page.evaluate('new Promise(r=>requestAnimationFrame(r))')
    result=page.evaluate("""() => ({errors:window.err,rows:input.map((x,i)=>{
      const e=document.querySelector('#f'+i+' .katex-html');
      if(!e)return {...x,index:i,width:null};
      const r=document.createRange();r.selectNodeContents(e);
      return {...x,index:i,width:r.getBoundingClientRect().width};
    })})""")
    browser.close()
result['content_width']=280
result['overflow']=[x for x in result['rows'] if x['width'] is not None and x['width']>280.5]
result['status']='PASS' if not result['errors'] and not result['overflow'] else 'NEEDS_REFLOW'
out=ROOT/f'sources/notes/{P}-mockingjay-math-width.json'
out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps({'status':result['status'],'count':len(formulas),'errors':result['errors'],'overflow':result['overflow']},ensure_ascii=False),flush=True)
