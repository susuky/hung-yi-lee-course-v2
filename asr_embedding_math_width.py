"""Build or measure this lesson's actual KaTeX at a 280 px content width."""
from pathlib import Path
from html import unescape
from html.parser import HTMLParser
import argparse,json,re,subprocess
P='20261123-conference-asr-separation-full-asr-embedding'
def prepare(root):
 d=json.loads((root/'sources/drafts/asr-word-embedding-2020.json').read_text(encoding='utf-8'))
 rows=[]
 scopes=[(s['id'],'html',s['html'])for s in d['sections']]
 for q in d['exercises']:
  scopes.extend([(q['id'],'question',q['question']),(q['id'],'explanation',q['explanation'])])
  scopes.extend((q['id'],'option-'+str(i),v)for i,v in enumerate(q['options']))
  scopes.extend((q['id'],'option-explanation-'+str(i),v)for i,v in enumerate(q['option_explanations']))
 for sid,scope,text in scopes:
  for display,pattern in [(True,r'\\\[(.*?)\\\]'),(False,r'\\\((.*?)\\\)')]:
   for i,tex in enumerate(re.findall(pattern,unescape(text),re.S)):
    rows.append({'section':sid,'scope':scope,'index':i,'tex':tex,'display':display})
 html='''<!doctype html><meta charset="utf-8"><link rel="stylesheet" href="../styles.css"><link rel="stylesheet" href="../assets/vendor/katex/katex.min.css"><style>body{margin:20px;width:280px}article.reader{width:280px}.target{width:280px;overflow:visible;margin:16px 0}</style><article class="reader" id="main"></article><pre id="result"></pre><script src="../assets/vendor/katex/katex.min.js"></script><script>const rows=DATA;const contentWidth=d=>{const n=d.querySelector(".katex-html");if(!n)return null;const range=document.createRange();range.selectNodeContents(n);return range.getBoundingClientRect().width};addEventListener("load",async()=>{const elements=[];for(const r of rows){let d=document.createElement("div");d.className="target math-scroll";document.querySelector("#main").append(d);let error=null;try{katex.render(r.tex,d,{displayMode:r.display,throwOnError:true,strict:"error"})}catch(e){error=String(e)}elements.push({r,d,error})}await document.fonts.ready;await new Promise(r=>requestAnimationFrame(r));document.querySelector("#result").textContent=JSON.stringify(elements.map(({r,d,error})=>({...r,error,width:contentWidth(d)})))})</script>'''
 out=root/'.qa/asr_embedding_math_width.html';out.parent.mkdir(parents=True,exist_ok=True);out.write_text(html.replace('DATA',json.dumps(rows,ensure_ascii=False)),encoding='utf-8');return out,len(rows)
class Result(HTMLParser):
 def __init__(self):super().__init__();self.inside=False;self.result=''
 def handle_starttag(self,tag,attrs):
  if tag=='pre'and dict(attrs).get('id')=='result':self.inside=True
 def handle_endtag(self,tag):
  if tag=='pre':self.inside=False
 def handle_data(self,data):
  if self.inside:self.result+=data
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--prepare-only',action='store_true');p.add_argument('--existing-html',action='store_true');p.add_argument('--chrome',default='C:/Program Files/Google/Chrome/Application/chrome.exe');a=p.parse_args()
 if a.existing_html:html=a.root/'.qa/asr_embedding_math_width.html'
 else:html,n=prepare(a.root);print('Prepared formulas:',n,flush=True)
 if not a.prepare_only:
  args=[a.chrome,'--headless=new','--disable-gpu','--no-first-run','--no-default-browser-check','--allow-file-access-from-files','--disable-extensions','--user-data-dir='+str(a.root/'.qa/asr_embedding-width-profile'),'--window-size=320,844','--virtual-time-budget=10000','--dump-dom',html.resolve().as_uri()]
  r=subprocess.run(args,capture_output=True,timeout=90);parser=Result();parser.feed(r.stdout.decode('utf-8',errors='replace'));assert parser.result,r.stderr[-1500:]
  rows=json.loads(parser.result);assert rows
  errors=[x for x in rows if x['error']or x.get('width')is None];over=[x for x in rows if (x.get('width')or 0)>280.1]
  report={'prefix':P,'status':'PASS'if not errors and not over else'needs_reflow','content_width':280,'count':len(rows),'display':sum(x['display']for x in rows),'inline':sum(not x['display']for x in rows),'errors':errors,'overflow':over,'all':rows}
  out=a.root/'sources/notes'/f'{P}-author-math-widths.json';out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');print(json.dumps({k:v for k,v in report.items()if k!='all'},ensure_ascii=False),flush=True)
