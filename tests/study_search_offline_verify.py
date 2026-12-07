"""Final route, search, and offline acceptance after generated data is ready."""
import json,re,sys,time,traceback
import study_ui_verify as t
from playwright.sync_api import sync_playwright,expect
def budgets(browser):
    ctx=t.context(browser);p=ctx.new_page();t.go(p)
    p.locator('#plan-route').select_option('foundations');p.wait_for_timeout(200)
    counts=[]
    for value in (15,30,60):
        p.locator('[data-budget="'+str(value)+'"]').click()
        p.wait_for_function("(n)=>document.querySelector('.daily-heading h2')?.textContent.includes('約 '+n+' 分鐘')",arg=value,timeout=30000)
        n=p.locator('.daily-tasks li').count();counts.append(n)
        t.record('final-budget:'+str(value),p.locator('[data-budget="'+str(value)+'"]').get_attribute('aria-pressed')=='true',tasks=n,heading=p.locator('.daily-heading h2').inner_text(),plan=p.locator('.daily-tasks').inner_text())
    t.record('final-budget-fills-more-units',counts[2]>counts[0],task_counts=counts)
    p.reload();p.locator('#plan-route').wait_for();t.record('final-budget-reload',p.locator('[data-budget="60"]').get_attribute('aria-pressed')=='true')
    t.snap(p,'final-home-60-minutes');ctx.close()
def search_done(p,query):
    p.wait_for_function("(q)=>document.querySelector('#search-count')?.textContent.includes('「'+q+'」')",arg=query,timeout=90000)
def query(p,text):
    p.locator('#global-search').fill(text);search_done(p,text)
def search(browser):
    ctx=t.context(browser);p=ctx.new_page();t.go(p);start=time.perf_counter();query(p,'softmax')
    seconds=round(time.perf_counter()-start,3)
    t.record('final-search-cold',p.locator('.search-results li').count()>0,seconds=seconds,count=p.locator('.search-results li').count())
    first=p.locator('.search-results li a[href*="section="]').first;href=first.get_attribute('href');first.click();p.locator('#unit-select').wait_for();p.wait_for_timeout(300)
    target=p.evaluate("""()=>{const id=new URLSearchParams(location.hash.split('?')[1]||'').get('section');const el=document.getElementById(id==='sources'?'lesson-sources':'section-'+id);return {id,exists:!!el,top:el?.getBoundingClientRect().top}}""")
    t.record('final-search-precise-anchor',target['exists'] and target['id'] and abs(target['top'])<220,href=href,target=target)
    for term,kind,label in [('softmax','formula','公式'),('torch','code','程式碼'),('2025','source','來源')]:
        query(p,term);p.locator('#search-type').select_option(kind)
        p.wait_for_function("(label)=>document.querySelectorAll('.search-lesson').length>0 && [...document.querySelectorAll('.search-lesson')].every(x=>x.textContent.includes(label))",arg=label,timeout=90000)
        t.record('final-search-filter:'+kind,p.locator('.search-results li').count()>0,count=p.locator('.search-results li').count())
    source=p.locator('.search-results li a').first;source.click();p.locator('#unit-select').wait_for();p.wait_for_timeout(200)
    t.record('final-search-source-opens-details',p.locator('#lesson-sources').get_attribute('open') is not None)
    query(p,'模型');counts=[]
    for _ in range(6):
        before=p.locator('.search-results li').count();counts.append(before)
        if not p.locator('#more-search').count():break
        p.locator('#more-search').click()
        p.wait_for_function("(before)=>document.querySelectorAll('.search-results li').length>before",arg=before,timeout=90000)
    urls=p.locator('.search-results li a').evaluate_all('(xs)=>xs.map(x=>x.getAttribute("href"))')
    t.record('final-search-beyond-200',len(urls)>200 and all(b>a for a,b in zip(counts,counts[1:])),counts=counts,total=len(urls))
    t.record('final-search-no-duplicate-results',len(urls)==len(set(urls)),total=len(urls),unique=len(set(urls)))
    t.snap(p,'final-search-more-than-200')
    query(p,'.*[]() <script>')
    t.record('final-search-special-input',p.locator('.search-results li').count()==0 and '內容載入失敗' not in p.locator('#main').inner_text())
    p.locator('#global-search').fill('gaussian');p.wait_for_timeout(200);p.locator('#global-search').fill('zzzzNoSuchTerm987654321')
    search_done(p,'zzzzNoSuchTerm987654321');p.wait_for_timeout(300)
    t.record('final-search-new-query-wins',p.locator('.search-results li').count()==0 and 'gaussian' not in p.locator('#search-results').inner_text().lower())
    ctx.close()
def offline(browser):
    ctx=t.context(browser);ctx.set_offline(True);p=ctx.new_page();base=(t.ROOT/'index.html').as_uri()
    t.go(p,base=base);t.record('final-offline-file-home',p.locator('#main h1').inner_text()=='今日學習')
    t.lesson(p,'attention-basics',base=base)
    t.record('final-offline-unvisited-lesson-and-math',p.locator('#unit-select').count()==1 and p.locator('.katex').count()>0,math_count=p.locator('.katex').count())
    figure=p.locator('.reader figure img').first
    if figure.count():
        figure.scroll_into_view_if_needed();p.wait_for_function("()=>{const i=document.querySelector('.reader figure img');return i.complete&&i.naturalWidth>0}")
        t.record('final-offline-image',figure.evaluate('(i)=>i.complete&&i.naturalWidth>0'))
    p.locator('#lesson-note').fill('離線紀錄：公式、圖片、搜尋與續讀。');p.reload();p.locator('#lesson-note').wait_for()
    t.record('final-offline-note-reload',p.locator('#lesson-note').input_value()=='離線紀錄：公式、圖片、搜尋與續讀。')
    start=time.perf_counter();query(p,'softmax')
    t.record('final-offline-search',p.locator('.search-results li').count()>0,count=p.locator('.search-results li').count(),seconds=round(time.perf_counter()-start,3))
    t.snap(p,'final-offline-search');ctx.close()
def main():
    wanted=set(sys.argv[1:])
    cases={'routes':t.routes,'budgets':budgets,'search':search,'offline':offline}
    with sync_playwright() as pw:
        browser=pw.chromium.launch(executable_path=str(t.BROWSER),headless=True)
        for name,fn in cases.items():
            if wanted and name not in wanted:continue
            try:fn(browser)
            except Exception as e:t.record('final-case-exception:'+name,False,error=str(e),trace=traceback.format_exc())
        browser.close()
    t.record('final-page-errors',not t.ERRORS,errors=t.ERRORS)
    path=t.ART/('results-final-'+('-'.join(sorted(wanted)) if wanted else 'all')+'.json')
    path.write_text(json.dumps(t.RESULTS,ensure_ascii=False,indent=2),encoding='utf8');print('RESULT_FILE '+str(path),flush=True)
if __name__=='__main__':main()

# Acceptance failures return a nonzero exit status.
if __name__ == "__main__":
    raise SystemExit(0 if all(row.get("passed") is True for row in t.RESULTS) else 1)
