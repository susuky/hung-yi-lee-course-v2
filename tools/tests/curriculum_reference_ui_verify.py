"""按最初兩項 P3 的內容要求，覆核新的參考單元與來源入口。"""
from pathlib import Path
import os, tempfile
import sys,json
from urllib.parse import parse_qs
ROOT=(Path(__file__).resolve().parents[2] / 'course')
sys.path.insert(0,str(ROOT.parent / '.qa'/'deps'))
from playwright.sync_api import sync_playwright
OUT = Path(tempfile.mkdtemp(prefix='hylee-curriculum-tests-'))
BASE = os.environ.get('LECTURE_BASE_URL', 'http://127.0.0.1:8795/').rstrip('/') + '/'
R={};failed=[]
source=json.loads((ROOT/'content'/'lessons'/'caffe-training-and-deployment-2015.json').read_text(encoding='utf-8-sig'))
with sync_playwright() as pw:
 b=pw.chromium.launch(executable_path='C:/Program Files/Google/Chrome/Application/chrome.exe',headless=True)
 try:
  for w,h in [(1440,1000),(320,844)]:
   c=b.new_context(viewport={'width':w,'height':h},is_mobile=w<500,has_touch=w<500)
   p=c.new_page();errors=[];p.on('pageerror',lambda e:errors.append(str(e)))
   for uid in ['compact-first-update-all-parameters','filler-actual-six-hundred-values']:
    p.goto(BASE+'#/lesson/caffe-training-and-deployment-2015?unit='+uid)
    p.locator('#unit-select').wait_for(timeout=90000)
    p.wait_for_function('(id)=>document.querySelector("#unit-select")?.value===id',arg=uid,timeout=90000)
    key=('caffe' if uid.startswith('compact') else 'filler')+'_'+str(w)
    R[key]={'url':p.url,'meta':p.locator('.reading-meta').inner_text(),'selected':p.locator('#unit-select option:checked').inner_text(),'beforeExpand':p.locator('.reader').inner_text()[:4800],'bodyWidth':p.evaluate('document.documentElement.scrollWidth'),'links':p.locator('.reader a').evaluate_all('(es)=>es.map(e=>({text:e.innerText,href:e.getAttribute("href")})).filter(a=>a.href.includes("section="))')}
    R[key]['unitSummary']=p.evaluate("""()=>{const l=LESSONS.find(x=>x.id==='caffe-training-and-deployment-2015'),us=StudyEngine.unitsFor(l);return {siteLessonCount:LESSONS.length,siteUnitCount:LESSONS.reduce((n,x)=>n+(x.unitCount||x.studyUnits?.length||0),0),count:us.length,minutes:us.reduce((s,u)=>s+u.minutes,0),units:us.map(u=>({id:u.id,minutes:u.minutes,title:u.title}))};}""")
    expected=next(s for s in source['sections'] if s['id']==uid)
    R[key]['fidelity']=p.locator('#section-'+uid+' .section-content').evaluate("""(e,original)=>{
      const t=document.createElement('template');t.innerHTML=original;
      const rows=table=>[...table.querySelectorAll('tbody tr')].map(tr=>[...tr.querySelectorAll('td,th')].map(td=>td.textContent.replace(/\\s+/g,' ').trim()));
      const exp=[...t.content.querySelectorAll('table')].map(rows),act=[...e.querySelectorAll('table')].map(rows),used=new Set(),bad=[];
      exp.forEach((v,i)=>{const j=act.findIndex((a,k)=>!used.has(k)&&JSON.stringify(a)===JSON.stringify(v));if(j<0)bad.push({table:i,rows:v.length,first:v[0],last:v.at(-1)});else used.add(j);});
      const largest=act.reduce((a,v)=>v.length>a.length?v:a,[]);
      return {expectedTables:exp.length,expectedRows:exp.map(a=>a.length),actualRows:act.map(a=>a.length),allSourceTablesPreserved:bad.length===0,bad,largestRows:largest.length,first:largest[0],last:largest.at(-1),oldFirst:largest.find(r=>r[0]==='ip1.0'&&r[1]==='(15, 96)'),oldLast:largest.find(r=>r[0]==='ip1.0'&&r[1]==='(19, 71)')};
    }""",expected['html'])
    if not R[key]['fidelity']['allSourceTablesPreserved']:failed.append(key+' source table mismatch')
    if R[key]['bodyWidth']!=w:failed.append(key+' page overflow')
    p.mouse.move(0,0);p.screenshot(path=str(OUT/('fresh-final-recheck-'+key+'-task.png')),full_page=False)
    details=p.locator('#section-'+uid+' .section-content details')
    if details.count():
     details.first.locator('summary').first.click();details.first.scroll_into_view_if_needed()
    p.mouse.move(0,0);p.screenshot(path=str(OUT/('fresh-final-recheck-'+key+'-table.png')),full_page=False)
    if w==1440 and R[key]['links']:
     link=R[key]['links'][0]
     p.locator('.reader a[href="'+link['href']+'"]').first.click()
     p.locator('#unit-select').wait_for(timeout=90000)
     section=parse_qs(p.url.split('?')[-1]).get('section',[''])[0]
     p.wait_for_function('(id)=>{const e=document.getElementById("section-"+id);return e&&e.getBoundingClientRect().top<250;}',arg=section,timeout=15000)
     R[key]['followedLink']={'text':link['text'],'url':p.url,'section':section,'top':p.locator('#section-'+section).evaluate('(e)=>e.getBoundingClientRect().top')}
    R[key]['errors']=list(errors)
   c.close()
  for w in [320,390]:
   c=b.new_context(viewport={'width':w,'height':844},is_mobile=True,has_touch=True)
   p=c.new_page();p.goto(BASE+'#/lesson/ml-problem?unit=task');p.locator('#unit-select').wait_for(timeout=90000)
   R['sources_'+str(w)]=p.locator('.reader-header').evaluate("""e=>({width:innerWidth,bodyWidth:document.documentElement.scrollWidth,links:[...e.querySelectorAll('a')].map(a=>({text:a.innerText,href:a.getAttribute('href')})),text:e.innerText,firstSectionTop:document.querySelector('.section-heading')?.getBoundingClientRect().top})""")
   if R['sources_'+str(w)]['bodyWidth']!=w:failed.append('sources_'+str(w)+' page overflow')
   p.mouse.move(0,0);p.screenshot(path=str(OUT/('fresh-final-recheck-sources-'+str(w)+'.png')),full_page=False);c.close()
 finally:
  b.close();R['failed']=failed;(OUT/'fresh-final-p3-recheck.json').write_text(json.dumps(R,ensure_ascii=False,indent=2),encoding='utf-8')
for k,v in R.items():print(k,json.dumps(v,ensure_ascii=False)[:6500])
if failed:raise SystemExit(1)
