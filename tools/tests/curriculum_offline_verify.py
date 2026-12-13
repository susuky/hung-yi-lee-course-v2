from pathlib import Path
import os, tempfile
import sys,json
ROOT=(Path(__file__).resolve().parents[2] / 'course')
sys.path.insert(0,str(ROOT.parent / '.qa'/'deps'))
from playwright.sync_api import sync_playwright
OUT = Path(tempfile.mkdtemp(prefix='hylee-curriculum-tests-'))
BASE = os.environ.get('LECTURE_BASE_URL', 'http://127.0.0.1:8795/').rstrip('/') + '/'
R={}
with sync_playwright() as pw:
 b=pw.chromium.launch(executable_path='C:/Program Files/Google/Chrome/Application/chrome.exe',headless=True)
 c=b.new_context(viewport={'width':1440,'height':1000})
 p=c.new_page()
 for uid,sid in [('compact-first-update-all-parameters','common-batches-and-update-budget'),('compact-first-update-all-parameters','original-solver-prototxt'),('filler-actual-six-hundred-values','filler-fan-in-and-fan-out')]:
  p.goto(BASE+'#/lesson/caffe-training-and-deployment-2015?unit='+uid)
  p.locator('#unit-select').wait_for(timeout=90000)
  p.wait_for_function('(id)=>document.querySelector("#unit-select")?.value===id',arg=uid)
  a=p.locator('.reader a[href$="section='+sid+'"]').first
  label=a.inner_text();a.click()
  p.wait_for_function('(id)=>{const e=document.getElementById("section-"+id);return e&&e.getBoundingClientRect().top<250;}',arg=sid,timeout=15000)
  R[sid]={'label':label,'url':p.url,'heading':p.locator('#section-'+sid+' h2').inner_text(),'top':p.locator('#section-'+sid).evaluate('(e)=>e.getBoundingClientRect().top')}
 R['releaseScripts']=p.evaluate('()=>[...document.scripts].map(s=>s.src).filter(Boolean).filter(s=>s.includes("app.js")||s.includes("lessons.js"))')
 c.close()
 c=b.new_context(viewport={'width':1280,'height':900},offline=True,accept_downloads=True)
 p=c.new_page();errors=[];failed=[]
 p.on('pageerror',lambda e:errors.append(str(e)));p.on('requestfailed',lambda r:failed.append(r.url))
 p.goto((ROOT/'index.html').as_uri()+'#/lesson/caffe-training-and-deployment-2015?unit=compact-first-update-all-parameters')
 p.locator('#unit-select').wait_for(timeout=90000)
 with p.expect_download(timeout=20000) as info:p.locator('a[href$="caffe-reference-check.zip"]').click()
 d=info.value;target=OUT/'fresh-final-caffe-offline-download.zip';d.save_as(str(target))
 R['offline_v4']={'url':p.url,'meta':p.locator('.reading-meta').inner_text(),'selected':p.locator('#unit-select').input_value(),'downloadName':d.suggested_filename,'downloadFailure':d.failure(),'savedBytes':target.stat().st_size,'errors':errors,'failedRequests':failed}
 c.close();b.close()
(OUT/'fresh-final-links-offline-v4.json').write_text(json.dumps(R,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(R,ensure_ascii=False))
