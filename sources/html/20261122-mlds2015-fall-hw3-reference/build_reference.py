"""Build the HW3 offline reference copies from the preserved snapshots."""
from pathlib import Path
from bs4 import BeautifulSoup, NavigableString, Comment
from urllib.parse import urljoin, urlsplit, urldefrag, unquote
from PIL import Image
import copy, json, re, shutil, subprocess, html

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
SOURCE=ROOT/'sources/pages/20261122-mlds2015-fall-homework-full'
LINKED=ROOT/'assets/primary/mlds2015-fall-hw3-linked'
PREFIX='20261122-mlds2015-fall-homework-full-hw3'
LOCAL_REL=HERE.relative_to(ROOT).as_posix()
definitions=[
 {'old':'hw3-svmpython-2015.html','new':'svmpython-v204.html','title':'SVM-python v204','url':'http://tfinley.net/software/svmpython2/','selector':'body','version':'2015-02-13 快照；原手冊署名 2007-05-21，第二版 v204。','kind':'svmpython','lang':'en'},
 {'old':'hw3-viterbi-logdown-2015.html','new':'viterbi-logdown.html','title':'自然語言處理 — Viterbi Algorithm','url':'http://cpmarkchang.logdown.com/posts/192522-natural-language-processing-viterbi-algorithm','selector':'.post.container .article','version':'2014-04-07 發表；2015-08-28 快照。','kind':'logdown','lang':'zh-Hant'},
 {'old':'hw3-svmmatlab-author-current.html','new':'svmstruct-matlab.html','title':'SVM-struct MATLAB','url':'https://www.robots.ox.ac.uk/~vedaldi/svmstruct.html','selector':'main.container','version':'作者現行保存頁，頁尾更新日期 2026-11-13；本文保留 2011–2012 的 1.0–1.3 版本記錄。原作業連結為 http://www.vlfeat.org/~vedaldi/code/svm-struct-matlab.html。','kind':'matlab','lang':'en'},
 {'old':'hw3-evaluation-levenshtein-link.html','new':'levenshtein-distance.html','title':'Levenshtein distance','url':'https://en.wikipedia.org/wiki/Levenshtein_distance','selector':'#mw-content-text .mw-parser-output','version':'原競賽指定的條目；保存頁 dateModified 為 2026-10-29。','kind':'wiki','lang':'en'},
 {'old':'official-nol.html','new':'official-nol-104-1.html','title':'104-1 機器學習及其深層與結構化 — 官方課程大綱','url':'https://nol.ntu.edu.tw/nol/coursesearch/print_table.php?class=&course_id=942+U0590&dpt_code=9210&lang=CH&semester=104-1&ser_no=51785','selector':'body','version':'臺灣大學 NOL，104 學年度第 1 學期，課號 CommE5045／942 U0590，流水號 51785。','kind':'nol','lang':'zh-Hant'},
]
for slug,label in [('description','Description'),('data-description','Data'),('evaluation','Evaluation'),('rules','Rules')]:
 definitions.append({'old':f'hw3-kaggle-page-{slug}.html','new':f'kaggle-{slug}.html','title':f'104-1 MLDS HW3 — {label}','url':'https://www.kaggle.com/c/104-1-mlds-hw3','api_page_name':slug,'selector':'body','version':'104-1 MLDS HW3 官方競賽頁；由公開 ListCompetitionPages 回應保存的完整 HTML。','kind':'kaggle','lang':'en'})

css="""*{box-sizing:border-box}html{color:#20242a;background:#f7f6f2;font:18px/1.65 system-ui,-apple-system,"Segoe UI",sans-serif}body{margin:0}main{max-width:1040px;margin:auto;padding:34px 32px 72px;background:#fff;min-height:100vh}header{border-bottom:1px solid #d9dde1;margin-bottom:30px;padding-bottom:22px}header h1{font-size:1.9rem;line-height:1.28;margin:16px 0}header p{color:#505963;font-size:.9rem;margin:8px 0}nav{font-size:.88rem}a{color:#155c85;text-underline-offset:.18em;overflow-wrap:anywhere}p,li{overflow-wrap:anywhere}h1,h2,h3,h4{line-height:1.3;scroll-margin-top:24px}h2{margin-top:2.1em}h3{margin-top:1.7em}article>h1:first-child,article>div>h1:first-child{margin-top:0}pre{overflow:auto;white-space:pre;font:14px/1.65 ui-monospace,Consolas,monospace;padding:18px;background:#f3f5f6;border:1px solid #dce1e5;border-radius:6px;tab-size:4}code{font-family:ui-monospace,Consolas,monospace;font-size:.9em}pre code{font-size:inherit}figure{margin:24px 0}img{max-width:100%;height:auto;vertical-align:middle}figcaption{font-size:.9rem;color:#4c5660;margin-top:8px}.image-scroll,.table-scroll{overflow:auto;margin:1.1em 0}.image-scroll img[usemap]{max-width:none}.image-scroll a{display:block}table{border-collapse:collapse;max-width:100%}td,th{border:1px solid #cfd6dc;padding:8px 10px;vertical-align:top}th{background:#eef2f5}table table{width:100%}dl{margin-left:0}dd{margin-left:1em}.reference-math.math-display{display:block;overflow-x:auto;overflow-y:hidden;padding:8px 0;margin:1em 0}.reference-math.math-inline{display:inline}.katex-display{margin:0!important;text-align:left!important}.katex-display>.katex{text-align:left!important}.katex{font-size:1.08em}.citation,.references{font-size:.9rem}.references li{margin:.6em 0}.reference-math .katex-mathml{overflow:hidden!important}footer{margin-top:42px;border-top:1px solid #d9dde1;padding-top:16px;font-size:.88rem;color:#505963}ul.reader-index{list-style:none;padding:0}ul.reader-index li{padding:16px 0;border-bottom:1px solid #dce1e5}ul.reader-index small{display:block;color:#505963;margin-top:6px}.mw-heading h2,.mw-heading h3{display:block}section{margin:0}.source-errata{padding:14px 18px;background:#f3f5f6;border-left:3px solid #517184;margin:20px 0}.source-errata summary{cursor:pointer;font-weight:600}.source-errata p{font-size:.93rem}sup{line-height:0}pre:focus-visible,.reference-math.math-display:focus-visible,.table-scroll:focus-visible,.image-scroll:focus-visible{outline:3px solid #155c85;outline-offset:3px} @media(max-width:600px){html{font-size:17px}main{padding:22px 18px 50px}header h1{font-size:1.6rem}pre{padding:12px;font-size:13px}td,th{padding:7px}figure{margin:18px 0}dd{margin-left:0}}"""
(HERE/'assets').mkdir(exist_ok=True)
(HERE/'assets/reader.css').write_text(css,encoding='utf-8')
vendor=HERE/'assets/katex'
vendor.mkdir(exist_ok=True)
for name in ['katex.min.css','katex.min.js']:
 shutil.copy2(ROOT/'assets/vendor/katex'/name,vendor/name)
font_urls=re.findall(r'url\(([^)]+)\)',(vendor/'katex.min.css').read_text(encoding='utf-8'))
for f in font_urls:
 f=f.strip('"\'')
 p=vendor/f;p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/'assets/vendor/katex'/f,p)
for name in ['LICENSE','LICENSE.txt']:
 if (ROOT/'assets/vendor/katex'/name).exists():shutil.copy2(ROOT/'assets/vendor/katex'/name,vendor/name)
images=HERE/'assets/images';images.mkdir(exist_ok=True)
for p in LINKED.iterdir():
 if p.is_file():shutil.copy2(p,images/p.name)

def normalize_url(u):
 p=urlsplit(u)
 return (p.netloc.lower(),p.path.rstrip('/'),p.query)
urlmap={}
for d in definitions:
 if d['kind']!='kaggle':urlmap[normalize_url(d['url'])]=d['new']
# The original Evaluation uses HTTP and these are the corresponding official page paths.
urlmap[normalize_url('http://en.wikipedia.org/wiki/Levenshtein_distance')]='levenshtein-distance.html'

maths=[]
pages=[]
removed=[]
def math_span(soup,tex,display,origin,raw=None):
 idx=len(maths)
 m=soup.new_tag('span',attrs={'class':['reference-math','math-display' if display else 'math-inline'],'data-math-id':str(idx),'data-original-tex':tex})
 if display:m['tabindex']='0'
 if raw is not None:m['data-source-raw']=raw
 m.string=tex
 maths.append({'index':idx,'page':origin,'tex':tex,'render_tex':tex,'display':bool(display)})
 return m

for d in definitions:
 soup=BeautifulSoup((SOURCE/d['old']).read_text(encoding='utf-8'),'html.parser')
 content=soup.select_one(d['selector'])
 assert content is not None,d
 content=copy.deepcopy(content)
 if content.name=='body':content.name='div'
 removals=[]
 if d['kind']=='logdown':
  for sel in ['.article-navigation','.social-share']:
   for node in content.select(sel):
    removals.append({'selector':sel,'text':node.get_text(' ',strip=True)});node.decompose()
 if d['kind']=='wiki':
  for node in content.select('.mw-editsection'):
   removals.append({'selector':'.mw-editsection','text':node.get_text(' ',strip=True)});node.decompose()
 for node in list(content.select('script[type^="math/tex"]')):
  tex=node.string or node.get_text()
  node.replace_with(math_span(soup,tex,'mode=display' in node.get('type',''),d['new']))
 for node in list(content.select('.mwe-math-element')):
  ann=node.find('annotation',encoding='application/x-tex')
  assert ann is not None
  node.replace_with(math_span(soup,ann.get_text(),node.parent.name=='dd',d['new']))
 if d['kind']=='matlab':
  pattern=re.compile(r'\\\[(.*?)\\\]|\\\((.*?)\\\)|(?<!\\)\$(.*?)(?<!\\)\$',re.S)
  for textnode in list(content.find_all(string=True)):
   if isinstance(textnode,Comment) or textnode.find_parent(['pre','code','script','style']):continue
   text=str(textnode);matches=list(pattern.finditer(text))
   if not matches:continue
   parts=[];pos=0
   for m in matches:
    if m.start()>pos:parts.append(NavigableString(text[pos:m.start()]))
    tex=next(x for x in m.groups() if x is not None)
    parts.append(math_span(soup,tex,m.group(1) is not None,d['new'],m.group(0)));pos=m.end()
   if pos<len(text):parts.append(NavigableString(text[pos:]))
   textnode.replace_with(*parts)
 for node in list(content.select('script,style,noscript,iframe,object,embed,form,input,button,link,meta')):
  removals.append({'selector':node.name,'text':node.get_text(' ',strip=True)[:300]});node.decompose()
 for comment in list(content.find_all(string=lambda x:isinstance(x,Comment))):comment.extract()
 # Preserve code newlines, including the official Kaggle submission's explicit br elements.
 for pre in content.select('pre'):
  pre['tabindex']='0'
  for br in pre.find_all('br'):br.replace_with('\n')
 before_code=[p.get_text() for p in content.select('pre')]
 # Preserve local fragment names while regularizing the old image/map layout.
 for node in content.find_all(True):
  if node.name=='a' and node.get('name') and not node.get('id'):node['id']=node['name']
  for attr in list(node.attrs):
   if attr.lower().startswith('on') or attr in ['srcset','style','resource','typeof','data-parsoid','data-mw','data-file-type','data-file-width','data-file-height','decoding','border','cellpadding','cellspacing','bgcolor','align','valign']:
    del node[attr]
 if d['kind']=='logdown':
  imgs=content.select('img');assert len(imgs)==8
  for i,img in enumerate(imgs,1):
   img['data-original-src']=img.get('src','');img['src']='assets/images/logdown-%02d.%s'%(i,'gif' if i==8 else 'png')
 elif d['kind']=='svmpython':
  for img in content.select('img'):
   img['data-original-src']=img.get('src','');img['src']='assets/images/'+Path(img['src']).name
 elif d['kind']=='wiki':
  imgs=content.select('img');assert len(imgs)==1,len(imgs)
  imgs[0]['data-original-src']=imgs[0].get('src','')
  imgs[0]['src']='assets/images/levenshtein-distance-animation.gif'
 for img in content.select('img'):
  f=HERE/img['src'];assert f.exists(),f
  with Image.open(f) as im:img['width']=str(im.width);img['height']=str(im.height)
  if not img.get('alt'):
   img['alt']='Edit-distance animation: substitution cost 1; insertion and deletion cost 0.5.'
  if img.parent.name=='a':
   img.parent['data-original-href']=img.parent.get('href','')
   img.parent['href']=img['src']
  elif not img.get('usemap'):
   anchor=soup.new_tag('a',href=img['src']);img.wrap(anchor)
  if img.get('usemap'):
   wrapper=soup.new_tag('div',attrs={'class':'image-scroll','tabindex':'0'});img.wrap(wrapper)
 for node in content.select('[href]'):
  href=node.get('href','').strip()
  if not href:
   node.attrs.pop('href',None);continue
  if href.startswith('#') or href.startswith('assets/'):continue
  if href.lower().startswith('javascript:'):
   node.attrs.pop('href',None);continue
  absolute=urljoin(d['url'],href)
  bare,frag=urldefrag(absolute)
  target=urlmap.get(normalize_url(bare))
  node['href']=(target+('#'+frag if frag else '')) if target else absolute
 for table in list(content.select('table')):
  if table.find_parent('table') is None:
   wrap=soup.new_tag('div',attrs={'class':'table-scroll','tabindex':'0'});table.wrap(wrap)
 def content_signature(node):
  clone=copy.deepcopy(node)
  for m in clone.select('.reference-math'):m.replace_with('[[TeX:'+m['data-original-tex']+']]')
  return re.sub(r'\s+',' ',clone.get_text('',strip=False)).strip()
 before_text=content_signature(content)
 rawpath='../../pages/20261122-mlds2015-fall-homework-full/'+d['old']
 head='<header><nav><a href="index.html">HW3 來源</a> · <a href="'+html.escape(d['url'],quote=True)+'">原頁</a> · <a href="'+rawpath+'">原始快照</a></nav><h1>'+html.escape(d['title'])+'</h1><p>'+html.escape(d['version'])+'</p></header>'
 # Keep the article's wording and numerical values; the source discrepancies are stated separately.
 note=''
 if d['kind']=='logdown':
  note='<details class="source-errata"><summary>原頁的三處數值與記號差異</summary><p>原圖與動畫有一格把 0.02 × 0.4 × 0.2 寫成 0.016，計算值為 0.0016；HH 段落的 0.048 應為 0.0448；p_bik 的文字寫成聯合機率，程式 _B 實際存條件 emission。以下保留原文、原圖與原數字。</p></details>'
 body='<article id="source-content">'+str(content)+'</article>'
 output='<!doctype html><html lang="'+d['lang']+'"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>'+html.escape(d['title'])+'</title><link rel="stylesheet" href="assets/reader.css"><link rel="stylesheet" href="assets/katex/katex.min.css"></head><body><main>'+head+note+body+'<footer><a href="index.html">返回 HW3 來源</a></footer></main></body></html>'
 (HERE/d['new']).write_text(output,encoding='utf-8')
 pages.append({**d,'old_path':(SOURCE/d['old']).relative_to(ROOT).as_posix(),'new_path':LOCAL_REL+'/'+d['new'],'content_text_before':before_text,'code_before':before_code,'math_count':len(content.select('.reference-math')),'image_count':len(content.select('img')),'removed_navigation':removals})
# Known source TeX defects are normalized only to make the existing formula render.
for row in maths:
 if row['page']=='viterbi-logdown.html':
  t=row['tex'];new=t.replace(r'\ mid',r'\mid')
  new=re.sub(r'\\mspace\{([0-9.]+)mu\}',lambda m:r'\mkern'+m.group(1)+'mu',new)
  if r'A:\begin{array}{c|c}' in new:
   new=new.replace(r'A:\begin{array}{c|c}',r'A:\begin{array}{c|cc}').replace(r'B:\begin{array}{c|c}',r'B:\begin{array}{c|ccc}')
  row['render_tex']=new
(HERE/'math-source.json').write_text(json.dumps(maths,ensure_ascii=False,indent=2),encoding='utf-8')
node_source=r"""const fs=require('fs');const path=require('path');const katex=require('./assets/katex/katex.min.js');const rows=JSON.parse(fs.readFileSync(path.join(__dirname,'math-source.json'),'utf8'));const errors=[];for(const row of rows){try{row.rendered=katex.renderToString(row.render_tex,{displayMode:row.display,throwOnError:true,strict:'ignore',output:'htmlAndMathml',trust:false});}catch(e){errors.push({index:row.index,page:row.page,tex:row.render_tex,error:e.message});}}fs.writeFileSync(path.join(__dirname,'math-rendered.json'),JSON.stringify(rows));fs.writeFileSync(path.join(__dirname,'math-errors.json'),JSON.stringify(errors,null,2));console.log(JSON.stringify({version:katex.version,formulas:rows.length,errors}));process.exitCode=errors.length?1:0;"""
(HERE/'render_math.cjs').write_text(node_source,encoding='utf-8')
p=subprocess.run(['node',str(HERE/'render_math.cjs')],capture_output=True,text=True,encoding='utf-8')
print(p.stdout);print(p.stderr);assert p.returncode==0,'KaTeX errors'
rendered=json.loads((HERE/'math-rendered.json').read_text(encoding='utf-8'))
for page in pages:
 p=HERE/page['new'];s=BeautifulSoup(p.read_text(encoding='utf-8'),'html.parser')
 for m in s.select('.reference-math'):
  r=rendered[int(m['data-math-id'])]
  m.clear()
  fragment=BeautifulSoup(r['rendered'],'html.parser')
  for child in list(fragment.contents):m.append(child.extract())
 article=s.select_one('#source-content')
 assert content_signature(article)==page['content_text_before'],('text changed',page['new'])
 assert [pre.get_text() for pre in article.select('pre')]==page['code_before'],('code changed',page['new'])
 page['retained_text_chars']=len(page.pop('content_text_before'))
 page['code_blocks']=len(page['code_before']);page['code_chars']=sum(map(len,page.pop('code_before')))
 p.write_text(str(s),encoding='utf-8')
index=''.join('<li><a href="'+d['new']+'">'+html.escape(d['title'])+'</a><small>'+html.escape(d['version'])+'</small></li>' for d in definitions)
(HERE/'index.html').write_text('<!doctype html><html lang="zh-Hant"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>HW3 原始來源</title><link rel="stylesheet" href="assets/reader.css"></head><body><main><header><h1>HW3 原始來源</h1><p>官方規格、程式介面與演算法參考。</p></header><ul class="reader-index">'+index+'</ul></main></body></html>',encoding='utf-8')
report={'status':'built','pages':pages,'formula_count':len(maths),'math_normalizations':[{'page':r['page'],'index':r['index'],'old':r['tex'],'new':r['render_tex']} for r in maths if r['tex']!=r['render_tex']],'font_files':len(font_urls),'renderer':'KaTeX pre-rendered HTML + MathML; local CSS/fonts; no runtime JavaScript','retention':'All extracted article text, formulas, code and substantive images retained; original snapshots unchanged.'}
(HERE/'build-report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'pages':len(pages),'formulas':len(maths),'math_normalizations':len(report['math_normalizations']),'code_blocks':sum(p['code_blocks'] for p in pages),'images':sum(p['image_count'] for p in pages),'fonts':len(font_urls)},ensure_ascii=False))
