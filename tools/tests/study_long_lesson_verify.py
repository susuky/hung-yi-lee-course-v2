"""Independent long-lesson rendering checks, run after final metadata build."""
import json,traceback
import study_ui_verify as t
from playwright.sync_api import sync_playwright,expect

def run(browser):
    ctx=t.context(browser);p=ctx.new_page();t.go(p)
    lid='hidden-information-fall-2015'
    metadata=p.evaluate("(id)=>window.LESSONS.find(x=>x.id===id)",lid)
    first=metadata.get('firstUnit',{}).get('id')
    t.record('long-lesson-summary-unit',bool(first),lesson=lid,firstUnit=metadata.get('firstUnit'),unitCount=metadata.get('unitCount'))
    if not first:
        ctx.close();return
    t.lesson(p,lid,'?unit='+first)
    units=p.evaluate("(id)=>window.StudyEngine.unitsFor(window.LESSONS.find(x=>x.id===id)).map(x=>({id:x.id,title:x.title,minutes:x.minutes,sectionIds:x.sectionIds,sectionParts:x.sectionParts||[],fragments:(x.sectionFragments||[]).length}))",lid)
    maximum=max(x['minutes'] for x in units)
    t.record('long-lesson-unit-time',maximum<=30 and sum(x['minutes'] for x in units)==metadata['minutes'],units=len(units),maximum=maximum,total=sum(x['minutes'] for x in units),lessonMinutes=metadata['minutes'])
    choices=[u for u in units if u['fragments'] and 'worked-problems' in u['sectionIds']]
    chosen=choices[len(choices)//2] if choices else max(units,key=lambda x:x['minutes'])
    p.locator('#unit-select').select_option(chosen['id']);expect(p.locator('#unit-select')).to_have_value(chosen['id'])
    details=p.locator('.section-content details')
    for index in range(details.count()):
        detail=details.nth(index)
        if detail.get_attribute('open') is None:detail.locator('summary').first.click()
    p.wait_for_timeout(150)
    visible=p.locator('.reader > section[data-section]:not(#section-exercises)').evaluate_all('(xs)=>xs.map(x=>x.dataset.section)')
    duplicate=p.evaluate("""() => {const ids=[...document.querySelectorAll('[id]')].map(x=>x.id);return [...new Set(ids.filter((id,i)=>ids.indexOf(id)!==i))]}""")
    missing_refs=p.evaluate("""() => [...document.querySelectorAll('.section-content [aria-labelledby],.section-content [aria-describedby],.section-content [headers],.section-content label[for]')].flatMap(el=>['aria-labelledby','aria-describedby','headers','for'].flatMap(attr=>(el.getAttribute(attr)||'').split(/\\s+/).filter(Boolean).filter(id=>!document.getElementById(id)).map(id=>({attr,id}))))""")
    t.record('long-lesson-fragment-render',visible==chosen['sectionIds'] and len(' '.join(p.locator('.section-content').all_inner_texts()))>100,selected=chosen,visible=visible,preview=p.locator('.section-content').first.inner_text()[:250])
    t.record('long-lesson-fragment-ids',not duplicate and not missing_refs,duplicateIds=duplicate,missingReferences=missing_refs)
    math_errors=p.locator('.katex-error').all_text_contents()
    t.record('long-lesson-formulas',p.locator('.katex').count()>0 and not math_errors,count=p.locator('.katex').count(),errors=math_errors[:10])
    t.snap(p,'final-long-unit-desktop')
    p.locator('.reader-end [data-unit-complete]').click();p.reload();p.locator('#unit-select').wait_for()
    t.record('long-lesson-unit-complete-reload',p.locator('.reader-end [data-unit-complete]').get_attribute('aria-pressed')=='true',selected=p.locator('#unit-select').input_value())
    if p.locator('.lesson-pager .next').count() and 'unit=' in p.locator('.lesson-pager .next').get_attribute('href'):
        target=p.locator('.lesson-pager .next').get_attribute('href')
        p.locator('.lesson-pager .next').click();p.wait_for_timeout(250)
        t.record('long-lesson-next-unit',p.locator('#unit-select').input_value()!=chosen['id'],href=target,current=p.locator('#unit-select').input_value())
    p.set_viewport_size({'width':320,'height':780})
    p.locator('#unit-select').select_option(chosen['id']);expect(p.locator('#unit-select')).to_have_value(chosen['id']);p.wait_for_timeout(300)
    details=p.locator('.section-content details')
    for index in range(details.count()):
        detail=details.nth(index)
        if detail.get_attribute('open') is None:detail.locator('summary').first.click()
    p.wait_for_timeout(150)
    overflow=p.evaluate('document.documentElement.scrollWidth-innerWidth')
    t.record('long-lesson-mobile-overflow',overflow<=1,overflow=overflow,unit=chosen['id'])
    t.snap(p,'final-long-unit-mobile320')
    ctx.close()

if __name__=='__main__':
    with sync_playwright() as pw:
        browser=pw.chromium.launch(executable_path=str(t.BROWSER),headless=True,args=['--disable-gpu'])
        try:run(browser)
        except Exception as e:t.record('long-lesson-exception',False,error=str(e),trace=traceback.format_exc())
        t.record('long-lesson-page-errors',not t.ERRORS,errors=t.ERRORS)
        browser.close()
    destination=t.ART/'results-final-long-lesson.json'
    destination.write_text(json.dumps(t.RESULTS,ensure_ascii=False,indent=2),encoding='utf-8')
    print('RESULT_FILE',destination,flush=True)

# Acceptance failures return a nonzero exit status.
if __name__ == "__main__":
    raise SystemExit(0 if all(row.get("passed") is True for row in t.RESULTS) else 1)
