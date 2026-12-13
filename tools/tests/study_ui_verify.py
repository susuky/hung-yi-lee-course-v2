"""Independent acceptance and exploratory tests. Uses fresh browser contexts only."""
from __future__ import annotations
import json, re, sys, time, traceback
from pathlib import Path
import os, tempfile
ROOT = (Path(__file__).resolve().parents[2] / 'course')
sys.path.insert(0, str(ROOT.parent / '.qa' / 'deps'))
from playwright.sync_api import sync_playwright, expect
BASE = os.environ.get('LECTURE_BASE_URL', 'http://127.0.0.1:8795/').rstrip('/') + '/'
ART = Path(tempfile.mkdtemp(prefix='hylee-study-tests-'))
ART.mkdir(parents=True, exist_ok=True)
KEY = 'hylee-study-notes-v1'
RESULTS = []
ERRORS = []
BROWSER = next(p for p in [Path('C:/Program Files/Google/Chrome/Application/chrome.exe'), Path('C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe')] if p.exists())
def record(name, ok, **detail):
    row = dict(name=name, passed=bool(ok), **detail)
    RESULTS.append(row)
    print(json.dumps(row, ensure_ascii=False), flush=True)
def state(p):
    return p.evaluate("(key)=>JSON.parse(localStorage.getItem(key)||'{}')", KEY)
def context(browser, **kwargs):
    ctx=browser.new_context(viewport={'width':1440,'height':950}, accept_downloads=True, **kwargs)
    ctx.on('page', lambda p: p.on('pageerror', lambda e: ERRORS.append(str(e))))
    return ctx
def go(p, suffix='', base=BASE):
    p.goto(base+suffix, wait_until='domcontentloaded', timeout=45000)
    p.locator('#main h1').first.wait_for(timeout=30000)
    p.wait_for_timeout(150)
def lesson(p, id='ml-problem', suffix='', base=BASE):
    go(p, '#/lesson/'+id+suffix, base)
    p.locator('#unit-select').wait_for(timeout=30000)
def snap(p, name):
    p.screenshot(path=str(ART/(name+'.png')))
def routes(browser):
    ctx=context(browser);p=ctx.new_page();go(p)
    options=p.locator('#plan-route option').evaluate_all('(xs)=>xs.map(x=>x.value)')
    for route in options:
        p.locator('#plan-route').select_option(route)
        p.locator('.daily-heading a').wait_for()
        p.wait_for_timeout(400)
        link=p.locator('.daily-heading a').get_attribute('href')
        p.locator('.daily-heading a').click()
        try:
            p.locator('#unit-select').wait_for(timeout=15000)
            record('route-start:'+route, True, href=link, title=p.locator('#main h1').inner_text())
        except Exception:
            record('route-start:'+route,False,href=link,body=p.locator('#main').inner_text()[:300])
        go(p)
    p.locator('#plan-route').select_option('foundations')
    for n in (15,30,60):
        p.locator('[data-budget="'+str(n)+'"]').click();p.wait_for_timeout(250)
        record('time-budget:'+str(n),p.locator('[data-budget="'+str(n)+'"]').get_attribute('aria-pressed')=='true',
               heading=p.locator('.daily-heading h2').inner_text(),tasks=p.locator('.daily-tasks').inner_text())
    p.reload();p.locator('#plan-route').wait_for()
    record('preferences-reload',p.locator('#plan-route').input_value()=='foundations' and p.locator('[data-budget="60"]').get_attribute('aria-pressed')=='true')
    ctx.close()
def reader(browser):
    ctx=context(browser);p=ctx.new_page();lesson(p)
    units=p.locator('#unit-select option').evaluate_all('(xs)=>xs.map(x=>({value:x.value,text:x.textContent}))')
    first=units[1]['value'];p.locator('#unit-select').select_option(first)
    expect(p.locator('#unit-select')).to_have_value(first)
    count=p.locator('.reader > section[data-section]:not(#section-exercises)').count()
    p.locator('.reader-end [data-unit-complete]').click();p.reload();p.locator('#unit-select').wait_for()
    record('unit-completion-reload',p.locator('.reader-end [data-unit-complete]').get_attribute('aria-pressed')=='true',units=len(units)-1,visible_sections=count)
    p.evaluate('window.scrollTo(0,900)');p.wait_for_timeout(600)
    before=p.evaluate('window.scrollY');go(p);p.locator('.continue-row .button-link').click()
    p.locator('#unit-select').wait_for();p.wait_for_timeout(500)
    record('unit-resume-position',p.locator('#unit-select').input_value()==first and abs(p.evaluate('window.scrollY')-before)<60,before=before,after=p.evaluate('window.scrollY'))
    text='獨立驗收 <script>window.__bad=1</script> & "繁體"\\n'+'長筆記🙂 ABC 123 測試。'*1200
    p.locator('#lesson-note').fill(text);p.reload();p.locator('#lesson-note').wait_for()
    record('long-note-immediate-reload',p.locator('#lesson-note').input_value()==text and not p.evaluate('Boolean(window.__bad)'),length=len(text))
    button=p.locator('[data-section-note]').first;sid=button.get_attribute('data-section-note');button.click()
    p.locator('[data-note-section="'+sid+'"]').fill('段落筆記：'+text[:600]);p.reload();p.locator('[data-note-section="'+sid+'"]').wait_for()
    record('section-note-immediate-reload',p.locator('[data-note-section="'+sid+'"]').input_value()=='段落筆記：'+text[:600])
    p.locator('[data-bookmark]').first.click()
    p.evaluate("""() => {const p=document.querySelector('.section-content p');const w=document.createTreeWalker(p,NodeFilter.SHOW_TEXT);let n;while((n=w.nextNode()))if(n.textContent.trim().length>8){const r=document.createRange();r.setStart(n,0);r.setEnd(n,Math.min(18,n.length));const s=getSelection();s.removeAllRanges();s.addRange(r);return n.textContent.slice(0,18)}}""")
    p.locator('#save-highlight').wait_for(state='visible');p.locator('#save-highlight').click()
    p.reload();p.locator('#unit-select').wait_for()
    record('bookmark-highlight-reload',p.locator('[data-bookmark]').first.get_attribute('aria-pressed')=='true' and p.locator('mark.saved-highlight').count()>0,highlight_count=p.locator('mark.saved-highlight').count())
    go(p,'#/notes');p.locator('#notes-query').fill('長筆記')
    record('notes-filter-long-text',p.locator('#notes-results li').count()>=1 and '長筆記' in p.locator('#notes-results').inner_text())
    p.locator('#notes-query').fill('')
    with p.expect_download() as d: p.locator('#export-notes').click()
    path=ART/'review-export.json';d.value.save_as(str(path));export=json.loads(path.read_text(encoding='utf-8'))
    record('export-fields',all(x in export for x in ['notes','sectionNotes','bookmarks','highlights','units','attempts','preferences','challenges']),bytes=path.stat().st_size)
    ctx2=context(browser);q=ctx2.new_page();go(q,'#/notes');q.locator('#notes-file').set_input_files(str(path));q.wait_for_timeout(600)
    imported=state(q)
    record('import-resume-unit',imported.get('lastUnit')==export.get('lastUnit') and imported.get('positions')==export.get('positions'),exported_unit=export.get('lastUnit'),imported_unit=imported.get('lastUnit'))
    record('import-roundtrip',all(imported.get(x)==export.get(x) for x in ['notes','sectionNotes','bookmarks','highlights','units']),entries=q.locator('#notes-results li').count())
    q.locator('#notes-file').set_input_files(str(path));q.wait_for_timeout(500)
    record('import-repeat-idempotent',len(state(q).get('noteConflicts',[]))==0)
    bad=ART/'invalid-notes.json';bad.write_text('{ invalid',encoding='utf-8');q.locator('#notes-file').set_input_files(str(bad));q.wait_for_timeout(200)
    record('import-invalid-preserves-notes',state(q).get('notes')==imported.get('notes'),toast=q.locator('#toast').inner_text())
    snap(q,'notes-import');ctx2.close();ctx.close()
def quiz(browser):
    ctx=context(browser);p=ctx.new_page();lesson(p)
    q=p.locator('.quiz').first;idx=int(q.get_attribute('data-quiz'));q.locator('[data-check-quiz]').click()
    record('quiz-empty-submit',not state(p).get('attempts'),toast=p.locator('#toast').inner_text())
    data=p.evaluate("(i)=>window.LESSONS.find(x=>x.id==='ml-problem').exercises[i]",idx)
    correct=int(data['answer']);wrong=(correct+1)%len(data['options'])
    q.locator('input[value="'+str(wrong)+'"]').check();q.locator('[data-check-quiz]').click()
    record('quiz-wrong-feedback','正確答案' in q.locator('.quiz-answer').inner_text(),history=list(state(p)['attempts'].values())[0]['history'])
    p.reload();p.locator('.quiz').first.wait_for();q=p.locator('.quiz').first
    record('quiz-answer-reload',q.locator('input[value="'+str(wrong)+'"]').is_checked() and '正確答案' in q.locator('.quiz-answer').inner_text())
    q.locator('input[value="'+str(correct)+'"]').check();q.locator('[data-check-quiz]').click()
    r=list(state(p)['attempts'].values())[0]
    record('quiz-same-day-no-mastery',len(r['history'])==2 and r['streak']==0 and r['correct'],record=r)
    go(p,'#/review?view=all');record('quiz-review-record-visible',p.locator('.review-list li').count()==1)
    p.locator('.review-list a').click();p.locator('.quiz').wait_for()
    p.wait_for_timeout(300)
    record('quiz-current-record-shows-feedback',p.locator('.quiz-answer').inner_text().strip()!='',url=p.url,feedback=p.locator('.quiz-answer').inner_text())
    with p.expect_download() as d:
        go(p,'#/notes');p.locator('#export-notes').click()
    path=ART/'quiz-export.json';d.value.save_as(str(path));record('quiz-export-history',len(next(iter(json.loads(path.read_text(encoding='utf8'))['attempts'].values()))['history'])==2)
    payload=json.loads(path.read_text(encoding='utf8'))
    for r in payload['attempts'].values():
        for index,h in enumerate(r['history']):
            h['at']='2020-01-01T12:00:0'+str(index)+'.000Z';h['day']='2020-01-01'
        r['lastAnsweredAt']=r['history'][-1]['at'];r['due']='2020-01-02'
    fixture=ART/'quiz-due-fixture.json';fixture.write_text(json.dumps(payload,ensure_ascii=False),encoding='utf8')
    second=context(browser);q=second.new_page();go(q,'#/notes')
    q.locator('#notes-file').set_input_files(str(fixture));q.wait_for_timeout(400);go(q,'#/review')
    record('quiz-due-queue',q.locator('.review-list li').count()==1)
    q.locator('.review-list a').click();q.locator('.quiz').wait_for();q.wait_for_timeout(200)
    record('quiz-due-hides-feedback',q.locator('.quiz-answer').inner_text().strip()=='' and q.locator('.quiz input:checked').count()==0,url=q.url)
    q.locator('.quiz input[value="'+str(correct)+'"]').check();q.locator('[data-check-quiz]').click()
    q.locator('.practice-pager .button-link').click();q.locator('#main h1').wait_for();q.wait_for_timeout(200)
    record('quiz-due-round-completes',q.locator('.review-list li').count()==0,body=q.locator('#main').inner_text()[:250])
    second.close()
    ctx.close()
def cross_tab(browser):
    ctx=context(browser);a=ctx.new_page();b=ctx.new_page();lesson(a);a.locator('#lesson-note').fill('共同基底');a.wait_for_timeout(500);lesson(b)
    b.locator('#lesson-note').focus()
    a.locator('#lesson-note').fill('A 新段落');a.wait_for_timeout(600)
    b_dom=b.locator('#lesson-note').input_value();b_state=state(b).get('notes',{}).get('ml-problem')
    b.locator('#lesson-note').fill(b_dom+'；B 補充');b.wait_for_timeout(600)
    final=state(a)
    record('cross-tab-focused-editor-preserves-remote',('A 新段落' in final.get('notes',{}).get('ml-problem','')) or len(final.get('noteConflicts',[]))>0,
           b_dom_before_edit=b_dom,b_persisted_before_edit=b_state,final_note=final.get('notes',{}).get('ml-problem'),conflicts=final.get('noteConflicts',[]))
    record('cross-tab-sequential-no-spurious-conflict',not final.get('noteConflicts'),conflicts=final.get('noteConflicts',[]))
    ctx.close()
    ctx=context(browser);a=ctx.new_page();b=ctx.new_page();lesson(a);a.locator('#lesson-note').fill('base');a.wait_for_timeout(500);lesson(b)
    a.locator('#lesson-note').fill('tab A')
    b.locator('#lesson-note').fill('tab B')
    b.wait_for_timeout(900)
    conflicts=state(a).get('noteConflicts',[])
    record('cross-tab-concurrent-conflict-visible',bool(conflicts),conflicts=conflicts)
    go(a,'#/notes')
    if a.locator('[data-conflict]').count():
        a.locator('[data-choice="incoming"]').first.click();a.wait_for_timeout(400)
        resolved=len(state(a).get('noteConflicts',[]))
        b.locator('[data-bookmark]').first.click();b.wait_for_timeout(600)
        revived=state(a).get('noteConflicts',[])
        record('cross-tab-conflict-resolution-propagates',not revived,after_resolution=resolved,after_other_tab_save=revived)
        snap(a,'cross-tab-conflict')
    ctx.close()
def reader_edges(browser):
    ctx=context(browser);p=ctx.new_page();lesson(p)
    selection=p.evaluate('''() => {
      const root=[...document.querySelectorAll('.section-content')].find(s=>s.querySelectorAll('p').length>=2);
      const ps=root.querySelectorAll('p'),a=ps[0],b=ps[1];
      const wa=document.createTreeWalker(a,NodeFilter.SHOW_TEXT),wb=document.createTreeWalker(b,NodeFilter.SHOW_TEXT);
      let start=wa.nextNode(),end=wb.nextNode();
      const r=document.createRange();r.setStart(start,0);r.setEnd(end,Math.min(12,end.length));getSelection().removeAllRanges();getSelection().addRange(r);
      return {section:root.closest('section').dataset.section,text:getSelection().toString()};
    }''')
    p.locator('#save-highlight').wait_for(state='visible');p.locator('#save-highlight').click()
    marked=p.locator('#section-'+selection['section']+' mark.saved-highlight').count()
    p.reload();p.locator('#unit-select').wait_for()
    restored=p.locator('#section-'+selection['section']+' mark.saved-highlight').count()
    record('highlight-across-paragraphs',marked>0 and restored>0,selection=selection,marked=marked,restored=restored)
    units=p.locator('#unit-select option').evaluate_all('(xs)=>xs.map(x=>x.value).filter(Boolean)')
    for unit in units:
        p.locator('#unit-select').select_option(unit);p.wait_for_timeout(150)
        if p.locator('.reader-end [data-unit-complete]').get_attribute('aria-pressed')!='true':
            p.locator('.reader-end [data-unit-complete]').click()
    p.locator('#unit-select').select_option('');p.wait_for_timeout(200)
    p.locator('.reader-end [data-complete]').click()
    before=state(p)
    go(p)
    href=p.locator('.daily-heading a').get_attribute('href')
    record('whole-lesson-unread-reopens-plan','ml-problem' in href,completed=before.get('completed',{}).get('ml-problem'),href=href)
    ctx.close()
def cross_progress(browser):
    ctx=context(browser);a=ctx.new_page();b=ctx.new_page();lesson(a)
    unit=a.locator('#unit-select option').nth(1).get_attribute('value')
    a.locator('#unit-select').select_option(unit);a.wait_for_timeout(250);lesson(b,suffix='?unit='+unit)
    a.locator('.reader-end [data-unit-complete]').click();a.wait_for_timeout(500)
    visible=b.locator('.reader-end [data-unit-complete]').get_attribute('aria-pressed')
    stored=state(b).get('units',{}).get('ml-problem',{}).get(unit)
    record('cross-tab-unit-control-updates',visible=='true',visible=visible,stored=stored)
    b.locator('.reader-end [data-unit-complete]').click();b.wait_for_timeout(400)
    after=state(a).get('units',{}).get('ml-problem',{}).get(unit)
    record('cross-tab-unit-click-matches-label',not(visible=='false' and after.get('completed')==False),before_label_pressed=visible,after=after)
    ctx.close()
def search(browser):
    ctx=context(browser);p=ctx.new_page();go(p)
    p.locator('#global-search').fill('softmax');p.locator('.search-results li').first.wait_for(timeout=60000);p.wait_for_function("!document.querySelector('#search-results').textContent.includes('搜尋段落中')",timeout=60000)
    record('search-body-has-section',p.locator('.search-results li').count()>0,first=p.locator('.search-results li').first.inner_text()[:350])
    a=p.locator('.search-results li a').first
    url=a.get_attribute('href');a.click();p.locator('#unit-select').wait_for()
    record('search-section-navigation','section=' in url and p.locator('.reader-layout').count()==1,href=url)
    p.locator('#global-search').fill('模型');p.locator('#more-search').wait_for(timeout=60000)
    counts=[]
    for i in range(6):
        counts.append(p.locator('.search-results li').count())
        if not p.locator('#more-search').count():break
        p.locator('#more-search').click();p.wait_for_function("!document.querySelector('#search-results').textContent.includes('搜尋段落中')",timeout=60000)
    record('search-pagination-progress',len(counts)<6 or counts[-1]>counts[-2] or not p.locator('#more-search').count(),counts=counts,more=p.locator('#more-search').count())
    p.locator('#global-search').fill('.*[]() <script>')
    p.wait_for_timeout(600)
    record('search-special-input-no-crash','內容載入失敗' not in p.locator('#main').inner_text())
    p.locator('#global-search').fill('softmax');p.wait_for_timeout(40);p.locator('#global-search').fill('zzzzNoSuchTerm987654321');p.wait_for_timeout(1000)
    record('search-rapid-input-no-stale-results','softmax' not in p.locator('#search-results').inner_text().lower(),body=p.locator('#search-results').inner_text()[:200])
    ctx.close()
def challenge(browser):
    ctx=context(browser);p=ctx.new_page();go(p,'#/challenges')
    p.locator('[data-challenge]').first.wait_for()
    count=p.locator('[data-challenge]').count();first=p.locator('[data-challenge]').first
    first.locator('summary').click()
    for box in first.locator('[data-challenge-check]').all():box.check()
    first.locator('[data-challenge-evidence]').fill('獨立驗收結果：test MSE=0.008\\n保留三組參數。')
    p.reload();p.locator('[data-challenge]').first.wait_for();first=p.locator('[data-challenge]').first
    record('challenge-save-reload',count==10 and first.locator('[data-challenge-score]').inner_text()=='100/100' and '獨立驗收' in first.locator('[data-challenge-evidence]').input_value(),challenges=count)
    link=first.locator('a[download]').first
    with p.expect_download() as d:link.click()
    path=ART/'downloaded-starter.py';d.value.save_as(str(path))
    record('challenge-starter-download',path.stat().st_size>100,bytes=path.stat().st_size)
    ctx.close()
def mobile(browser):
    ctx=context(browser);p=ctx.new_page();p.set_viewport_size({'width':390,'height':844});go(p)
    p.locator('#open-sidebar').click()
    record('mobile-menu-open',p.locator('#open-sidebar').get_attribute('aria-expanded')=='true')
    p.keyboard.press('Escape')
    record('mobile-menu-escape',p.locator('#open-sidebar').get_attribute('aria-expanded')=='false')
    for width in (390,320):
        p.set_viewport_size({'width':width,'height':844})
        for suffix in ('','#/lesson/ml-problem','#/notes','#/challenges'):
            go(p,suffix)
            if suffix.startswith('#/lesson'):p.locator('#unit-select').wait_for()
            overflow=p.evaluate('document.documentElement.scrollWidth-innerWidth')
            record('mobile-overflow:'+str(width)+':'+suffix,overflow<=1,overflow=overflow)
        snap(p,'mobile-'+str(width))
    ctx.close()
def offline(browser):
    ctx=context(browser);ctx.set_offline(True);p=ctx.new_page();base=(ROOT/'index.html').as_uri()
    go(p,base=base);record('offline-file-home',p.locator('#main h1').inner_text()=='今日學習')
    lesson(p,'attention-basics',base=base)
    record('offline-unvisited-lesson',p.locator('#unit-select').count()==1,math=p.locator('.katex').count())
    p.locator('#global-search').fill('softmax');p.locator('.search-results li').first.wait_for(timeout=60000);p.wait_for_function("!document.querySelector('#search-results').textContent.includes('搜尋段落中')",timeout=60000)
    record('offline-search',p.locator('.search-results li').count()>0)
    snap(p,'offline-reader');ctx.close()
def main():
    selected=set(sys.argv[1:])
    cases={'routes':routes,'reader':reader,'quiz':quiz,'cross_tab':cross_tab,'cross_progress':cross_progress,'reader_edges':reader_edges,'search':search,'challenge':challenge,'mobile':mobile,'offline':offline}
    with sync_playwright() as pw:
        browser=pw.chromium.launch(executable_path=str(BROWSER),headless=True)
        for name,fn in cases.items():
            if selected and name not in selected:continue
            try:fn(browser)
            except Exception as error:record('case-exception:'+name,False,error=str(error),trace=traceback.format_exc())
        browser.close()
    record('page-errors',not ERRORS,errors=ERRORS)
    filename='results-'+('-'.join(sorted(selected)) if selected else 'all')+'.json'
    (ART/filename).write_text(json.dumps(RESULTS,ensure_ascii=False,indent=2),encoding='utf8')
    print('RESULT_FILE '+str(ART/filename),flush=True)
if __name__=='__main__':main()

# Acceptance failures return a nonzero exit status.
if __name__ == "__main__":
    raise SystemExit(0 if all(row.get("passed") is True for row in RESULTS) else 1)
