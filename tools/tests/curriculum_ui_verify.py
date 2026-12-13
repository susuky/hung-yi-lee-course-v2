"""獨立最終驗收。只建立隔離瀏覽器資料；不修改產品檔案。"""
from pathlib import Path
import os, tempfile
import json, sys, time, traceback, re, runpy
ROOT = (Path(__file__).resolve().parents[2] / 'course')
sys.path.insert(0, str(ROOT.parent / '.qa' / 'deps'))
from playwright.sync_api import sync_playwright
OUT = Path(tempfile.mkdtemp(prefix='hylee-curriculum-tests-'))
OUT.mkdir(parents=True, exist_ok=True)
BASE = os.environ.get('LECTURE_BASE_URL', 'http://127.0.0.1:8795/').rstrip('/') + '/'
CHROME = 'C:/Program Files/Google/Chrome/Application/chrome.exe'
results = {}
def record(name, value):
    results[name] = value
    print(name, ('entries=' + str(len(value))) if isinstance(value,(list,dict)) else value, flush=True)
def save(mode):
    (OUT / ('fresh-final-' + mode + '.json')).write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding='utf-8')
def shot(page, name):
    page.mouse.move(0,0)
    page.screenshot(path=str(OUT / (name + '.png')), full_page=False)
def wait_home(page):
    page.locator('.daily-plan').wait_for(timeout=90000)
def go(page, path, selector='h1'):
    page.goto(BASE + path, wait_until='domcontentloaded', timeout=60000)
    page.locator(selector).first.wait_for(timeout=90000)
def metrics(page):
    return page.evaluate("""() => ({
      viewport: {width:innerWidth,height:innerHeight},
      body: {width:document.documentElement.scrollWidth,height:document.documentElement.scrollHeight},
      heading: document.querySelector('main h1')?.textContent,
      brokenImages: [...document.querySelectorAll('main img')].filter(i=>i.complete&&i.naturalWidth===0).map(i=>i.getAttribute('src')),
      duplicates: [...document.querySelectorAll('[id]')].map(e=>e.id).filter((id,i,a)=>a.indexOf(id)!==i).slice(0,12),
      overflow: [...document.querySelectorAll('main *')].filter(e=>{const r=e.getBoundingClientRect();return r.left < -1 || r.right > innerWidth+1}).slice(0,12).map(e=>({tag:e.tagName,class:e.className,text:e.textContent.slice(0,70)}))
    })""")
def plans(browser):
    ctx=browser.new_context(viewport={'width':1440,'height':1000})
    p=ctx.new_page(); errors=[]; p.on('pageerror',lambda e: errors.append(str(e)))
    t=time.perf_counter();go(p,'','.daily-plan');record('home_cold_seconds',round(time.perf_counter()-t,3))
    t=time.perf_counter();p.reload(wait_until='domcontentloaded');wait_home(p);record('home_reload_seconds',round(time.perf_counter()-t,3))
    routes=p.locator('#plan-route option').evaluate_all('(es)=>es.map(e=>({id:e.value,title:e.textContent}))')
    rows=[]
    for route in routes:
        p.select_option('#plan-route',route['id'])
        p.wait_for_function('(id)=>document.querySelector("#plan-route")?.value===id',arg=route['id'])
        for budget in [15,30,60]:
            p.locator('[data-budget="'+str(budget)+'"]').click()
            p.wait_for_function('(n)=>document.querySelector("[data-budget=\\""+n+"\\"]")?.getAttribute("aria-pressed")==="true"',arg=str(budget))
            wait_home(p)
            rows.append({'route':route['id'],'budget':budget,'heading':p.locator('.daily-heading h2').inner_text(),
              'tasks':p.locator('.daily-tasks li').evaluate_all('(es)=>es.map(e=>({text:e.innerText,href:e.querySelector("a").getAttribute("href")}))')})
    record('daily_plans',rows)
    p.select_option('#plan-route','foundations');p.locator('[data-budget="15"]').click();wait_home(p)
    shot(p,'fresh-final-desktop-today')
    p.locator('.daily-heading a').click();p.locator('#unit-select').wait_for()
    record('partial_unit_entry',{'url':p.url,'meta':p.locator('.reading-meta').inner_text(),'selected':p.locator('#unit-select').input_value(),'metrics':metrics(p)})
    shot(p,'fresh-final-desktop-unit')
    first_unit=p.locator('#unit-select').input_value()
    p.locator('[data-unit-complete]').first.click()
    go(p,'#/','.daily-plan')
    record('unit_completion_advance',{'previous':first_unit,'first':p.locator('.daily-tasks li').first.inner_text()})
    go(p,'#/lesson/ml-problem','#unit-select')
    record('seed_review',p.evaluate("""() => {const s=StudyEngine.normalize(JSON.parse(localStorage.getItem('hylee-study-notes-v1')||'{}'));const l=LESSONS.find(x=>x.id==='ml-problem');const q=l.exercises[0];const r=StudyEngine.recordAnswer(s,l,q,(q.answer+1)%q.options.length,Date.now()-3*86400000);localStorage.setItem('hylee-study-notes-v1',JSON.stringify(s));return {question:r.question,due:r.due};}"""))
    go(p,'#/','.daily-plan')
    record('due_review_first',p.locator('.daily-tasks li').first.inner_text())
    for route in ['local-llm','circuits','coding-agent']:
        go(p,'#/route/'+route,'.route-page')
        record('route_'+route,{'prerequisite':p.locator('.route-prerequisite').all_inner_texts(),'lessons':p.locator('.route-step a').evaluate_all('(es)=>es.map(e=>({text:e.textContent,href:e.getAttribute("href")}))'),'start':p.locator('.route-start').get_attribute('href')})
    record('errors',errors);ctx.close()
def searches(browser):
    ctx=browser.new_context(viewport={'width':1440,'height':1000})
    p=ctx.new_page(); errors=[];p.on('pageerror',lambda e: errors.append(str(e)))
    go(p,'','.daily-plan')
    t=time.perf_counter();p.locator('#global-search').fill('模型');p.locator('#global-search').press('Enter')
    p.locator('#search-count').wait_for(timeout=90000)
    pages=[];more_times=[]
    for i in range(5):
        n=p.locator('.search-results li').count()
        links=p.locator('.search-results a').evaluate_all('(es)=>es.map(e=>e.getAttribute("href"))')
        pages.append({'page':i+1,'count':n,'unique':len(set(links)),'label':p.locator('#search-count').inner_text()})
        if i==0:record('search_initial_seconds',round(time.perf_counter()-t,3));shot(p,'fresh-final-desktop-search')
        if i<4 and p.locator('#more-search').count():
            p.locator('#more-search').scroll_into_view_if_needed();tmore=time.perf_counter();p.locator('#more-search').click()
            p.wait_for_function('(n)=>document.querySelectorAll(".search-results li").length>n',arg=n,timeout=90000)
            more_times.append(round(time.perf_counter()-tmore,3))
    record('search_pages',pages);record('search_more_seconds',more_times)
    p.locator('.brand').click();wait_home(p);twarm=time.perf_counter();p.locator('#global-search').fill('模型');p.locator('#global-search').press('Enter');p.locator('#search-count').wait_for(timeout=90000);record('search_warm_seconds',round(time.perf_counter()-twarm,3))
    first=p.locator('.search-results a').first
    target=first.get_attribute('href'); first.click();p.locator('.reader').wait_for(timeout=90000)
    anchor=p.url.split('?')[-1]
    record('search_anchor',{'href':target,'url':p.url,'scrollY':p.evaluate('scrollY'),'main':p.locator('main h1').inner_text(),'metrics':metrics(p)})
    typed=[]
    for query,kind in [('backprop','all'),('梯度','formula'),('numpy','code'),('YouTube','source'),('RMSProp','all'),('Pokémon','all'),('不存在的搜尋詞freshfinalxqz','all')]:
        go(p,'#/search?q='+query+'&type='+kind,'#search-count')
        typed.append({'query':query,'type':kind,'count':p.locator('#search-count').inner_text(),'first':p.locator('.search-results li').first.inner_text() if p.locator('.search-results li').count() else '', 'visibleUnmatched':p.locator('.search-results li').evaluate_all('(es,q)=>es.filter(e=>!e.innerText.normalize("NFKC").toLowerCase().includes(q.normalize("NFKC").toLowerCase())).map(e=>({text:e.innerText,href:e.querySelector("a").getAttribute("href")}))',query)})
    go(p,'#/search?q=梯度&type=formula','#search-count')
    p.locator('.search-results a[href*="section="]').first.click();p.locator('.reader').wait_for(timeout=90000)
    p.wait_for_function("""() => {const id=new URLSearchParams(location.hash.split('?')[1]).get('section');const e=document.getElementById('section-'+id);return e&&e.getBoundingClientRect().top<250;}""",timeout=10000)
    record('paragraph_anchor',p.evaluate("""() => {const id=new URLSearchParams(location.hash.split('?')[1]).get('section');const e=document.getElementById('section-'+id);return {url:location.href,section:id,title:e?.querySelector('h2')?.textContent,top:e?.getBoundingClientRect().top,scrollY};}"""))
    go(p,'#/search?q=YouTube&type=source','#search-count')
    p.locator('.search-results a').first.click();p.locator('.reader').wait_for(timeout=90000)
    p.locator('#lesson-sources[open]').wait_for()
    record('source_anchor',{'url':p.url,'open':p.locator('#lesson-sources').get_attribute('open'),'scrollY':p.evaluate('scrollY')})
    record('search_types',typed);record('errors',errors);ctx.close()
def units(browser):
    ctx=browser.new_context(viewport={'width':1440,'height':1000})
    p=ctx.new_page();errors=[];p.on('pageerror',lambda e: errors.append(str(e)))
    ids=['training-recurrent-neural-networks-fall-2015','structured-svm-hidden-2015','caffe-training-and-deployment-2015','ml-problem','position-encoding']
    if len(sys.argv)>2: ids=[sys.argv[2]]
    allrows=[]
    for lid in ids:
        go(p,'#/lesson/'+lid,'#unit-select')
        data=p.evaluate('(id)=>window.LESSONS.find(x=>x.id===id)',lid)
        units=data.get('studyUnits',data.get('units',[]))
        if not units:
            units=p.evaluate('(id)=>window.StudyEngine.unitsFor(Object.assign({},window.LESSONS.find(x=>x.id===id),window.LESSON_PAGES[id]))',lid)
        opts=p.locator('#unit-select option').evaluate_all('(es)=>es.map(e=>({id:e.value,text:e.textContent}))')
        row={'id':lid,'unitCount':len(units),'min':min((u['minutes'] for u in units),default=0),'max':max((u['minutes'] for u in units),default=0),'options':opts,'samples':[]}
        source=json.loads((ROOT/'content'/'lessons'/(lid+'.json')).read_text(encoding='utf-8-sig'))
        row['source_sections_equal']=data.get('sections')==source.get('sections')
        row['fidelity']=p.evaluate("""(id) => {
          const l=LESSONS.find(x=>x.id===id), units=StudyEngine.unitsFor(l), issues=[];
          const parse=html=>{const t=document.createElement('template');t.innerHTML=html||'';return t;};
          for(const section of l.sections) {
            const selected=units.filter(u=>u.sectionIds.includes(section.id));let rendered='';
            for(const unit of selected) {
              const fragment=unit.sectionFragments?.find(x=>x.sectionId===section.id);
              const range=unit.sectionRanges?.find(x=>x.sectionId===section.id);
              if(fragment) rendered+=fragment.html;
              else if(range) {const nodes=[...parse(section.html).content.childNodes].filter(n=>n.nodeType===1||(n.nodeType===3&&n.textContent.trim()));const div=document.createElement('div');nodes.slice(range.start,range.end).forEach(n=>div.appendChild(n.cloneNode(true)));rendered+=div.innerHTML;}
              else rendered+=section.html;
            }
            const a=parse(section.html).content.textContent.replace(/\\s+/g,''),b=parse(rendered).content.textContent.replace(/\\s+/g,'');
            let at=0;for(let i=0;i<b.length&&at<a.length;i++) if(a[at]===b[i])at++;
            const originalImages=[...parse(section.html).content.querySelectorAll('img')].map(i=>i.getAttribute('src'));
            const slicedImages=[...parse(rendered).content.querySelectorAll('img')].map(i=>i.getAttribute('src'));
            const missingImages=originalImages.filter(src=>!slicedImages.includes(src));
            if(at!==a.length||missingImages.length||!selected.length)issues.push({section:section.id,originalCharacters:a.length,matchedCharacters:at,missingImages,units:selected.length});
          }
          return {sections:l.sections.length,issues};
        }""",lid)
        picks=sorted(set([0,len(units)//2,len(units)-1]))
        frag=next((i for i,u in enumerate(units) if u.get('sectionFragments')),None)
        if frag is not None:picks=sorted(set(picks+[frag]))
        for i in picks:
            if i<0:continue
            u=units[i]
            p.select_option('#unit-select',u['id'])
            p.wait_for_function('(id)=>document.querySelector("#unit-select")?.value===id',arg=u['id'])
            p.locator('.reader').wait_for()
            row['samples'].append({'unit':u['id'],'minutes':u['minutes'],'title':u['title'],'ranges':u.get('sectionRanges'),'parts':u.get('sectionParts'),'metrics':metrics(p),'startText':p.locator('.section-content').first.inner_text()[:700],'endText':p.locator('.section-content').last.inner_text()[-400:]})
            if lid=='caffe-training-and-deployment-2015' and (i==frag or i==len(units)//2):shot(p,'fresh-final-long-fragment-'+str(i))
        allrows.append(row)
    record('long_units',allrows);record('errors',errors);ctx.close()
def mobile(browser):
    ctx=browser.new_context(viewport={'width':390,'height':844},is_mobile=True,has_touch=True,device_scale_factor=1)
    p=ctx.new_page();errors=[];p.on('pageerror',lambda e: errors.append(str(e)))
    go(p,'','.daily-plan');shot(p,'fresh-final-mobile-today');record('mobile_home',metrics(p))
    p.locator('#open-sidebar').click();record('mobile_menu',{'expanded':p.locator('#open-sidebar').get_attribute('aria-expanded'),'text':p.locator('#sidebar').inner_text()});shot(p,'fresh-final-mobile-menu')
    p.locator('#close-sidebar').click()
    p.select_option('#plan-route','linear-algebra');p.locator('[data-budget="30"]').click();wait_home(p)
    p.locator('.daily-heading a').click();p.locator('#unit-select').wait_for(timeout=90000);shot(p,'fresh-final-mobile-unit')
    record('mobile_reader',metrics(p))
    if p.locator('.reader figure img').count():
        p.locator('.reader figure img').first.click();p.locator('#image-dialog[open]').wait_for()
        p.wait_for_function('document.querySelector("#expanded-image").complete && document.querySelector("#expanded-image").naturalWidth>0')
        record('mobile_image_dialog',{'open':p.locator('#image-dialog').get_attribute('open'),'caption':p.locator('#expanded-caption').inner_text()})
        shot(p,'fresh-final-mobile-image')
        p.locator('#toggle-image-size').click()
        record('mobile_image_natural',{'pressed':p.locator('#toggle-image-size').get_attribute('aria-pressed'),'sizes':p.locator('#image-viewport').evaluate('(e)=>({width:e.clientWidth,scrollWidth:e.scrollWidth})')})
        p.locator('#close-image').click()
    p.locator('.mobile-toc summary').click();record('mobile_toc',p.locator('.mobile-toc').inner_text()[:500]);p.locator('.mobile-toc summary').click()
    tool=p.locator('[data-section-note]').first;tool.click()
    field=p.locator('[data-note-section]').first;field.fill('獨立驗收：用自己的話重述這段內容。');field.blur()
    p.wait_for_timeout(400);p.reload();p.locator('#unit-select').wait_for(timeout=90000)
    record('mobile_note_reload',p.locator('[data-note-section]').first.input_value())
    if mode != 'mobile_pre':
        p.locator('#global-search').fill('梯度');p.locator('#global-search').press('Enter');p.locator('#search-count').wait_for(timeout=90000)
        shot(p,'fresh-final-mobile-search');record('mobile_search',{'label':p.locator('#search-count').inner_text(),'metrics':metrics(p)})
    go(p,'#/challenges?route=foundations','.challenge')
    p.locator('.challenge-rubric summary').click();p.locator('[data-challenge-check]').first.check();p.locator('[data-challenge-evidence]').fill('手算梯度與有限差分逐項比較。');p.locator('[data-challenge-evidence]').blur();p.wait_for_timeout(200)
    shot(p,'fresh-final-mobile-challenge');record('mobile_challenge',{'score':p.locator('[data-challenge-score]').inner_text(),'metrics':metrics(p)})
    p.reload();p.locator('.challenge').wait_for(timeout=90000);record('challenge_reload',{'score':p.locator('[data-challenge-score]').inner_text(),'evidence':p.locator('[data-challenge-evidence]').input_value()})
    record('errors',errors);ctx.close()
def offline(browser):
    ctx=browser.new_context(viewport={'width':1280,'height':900},offline=True)
    p=ctx.new_page();errors=[];failed=[]
    p.on('pageerror',lambda e:errors.append(str(e)));p.on('requestfailed',lambda r:failed.append({'url':r.url,'failure':r.failure}))
    url=(ROOT/'index.html').as_uri();p.goto(url,wait_until='domcontentloaded',timeout=60000);wait_home(p)
    record('offline_home',{'url':p.url,'heading':p.locator('.daily-heading').inner_text(),'metrics':metrics(p)})
    p.locator('.daily-heading a').click();p.locator('#unit-select').wait_for(timeout=90000);shot(p,'fresh-final-offline-unit');record('offline_unit',metrics(p))
    p.locator('#global-search').fill('梯度');p.locator('#global-search').press('Enter');p.locator('#search-count').wait_for(timeout=90000);record('offline_search',{'count':p.locator('#search-count').inner_text(),'more':p.locator('#more-search').count()})
    p.locator('#more-search').click();p.wait_for_function('document.querySelectorAll(".search-results li").length>40',timeout=90000)
    record('offline_search_more',p.locator('.search-results li').count())
    p.goto(url+'#/challenges?route=foundations',wait_until='domcontentloaded');p.locator('.challenge').wait_for(timeout=90000)
    record('offline_challenge',{'title':p.locator('.challenge h2').inner_text(),'download':p.locator('.challenge-links a').first.get_attribute('href')})
    record('errors',errors);record('failed_requests',failed);ctx.close()
def toc(browser):
    ctx=browser.new_context(viewport={'width':1280,'height':900})
    p=ctx.new_page();go(p,'','.daily-plan');p.locator('.daily-heading a').click();p.locator('#unit-select').wait_for(timeout=90000);p.wait_for_timeout(500)
    inspect="""() => ({scrollY,active:[...document.querySelectorAll('.toc a.active')].map(e=>e.textContent),hover:[...document.querySelectorAll('.toc a:hover')].map(e=>e.textContent),firstTop:document.querySelector('.section-heading')?.getBoundingClientRect().top})"""
    record('before_pointer_move',p.evaluate(inspect));p.mouse.move(0,0);p.wait_for_timeout(50);record('after_pointer_move',p.evaluate(inspect));shot(p,'fresh-final-toc-inspection');ctx.close()
def homeperf(browser):
    ctx=browser.new_context(viewport={'width':1440,'height':1000});p=ctx.new_page()
    t=time.perf_counter();go(p,'','.daily-plan');record('home_cold_seconds',round(time.perf_counter()-t,3))
    record('primary_target',p.locator('.daily-heading .button-primary').bounding_box())
    t=time.perf_counter();p.reload(wait_until='domcontentloaded');wait_home(p);record('home_reload_seconds',round(time.perf_counter()-t,3))
    record('assets',p.evaluate("() => [...document.scripts].map(s=>s.src).filter(Boolean)"))
    ctx.close()
mode=sys.argv[1] if len(sys.argv)>1 else 'plans'
with sync_playwright() as pw:
    browser=pw.chromium.launch(executable_path=CHROME,headless=True)
    try:
        globals()['mobile' if mode == 'mobile_pre' else mode](browser)
    except Exception as e:
        record('test_error',{'message':str(e),'trace':traceback.format_exc()})
        raise
    finally:
        save(mode+'-'+sys.argv[2] if len(sys.argv)>2 else mode);browser.close()
