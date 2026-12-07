"""Verify a real section search result and retain preview/final timing."""
import json,time,traceback
import study_ui_verify as t
import study_search_offline_verify as final
from playwright.sync_api import sync_playwright
with sync_playwright() as pw:
    browser=pw.chromium.launch(executable_path=str(t.BROWSER),headless=True)
    ctx=t.context(browser);p=ctx.new_page()
    try:
        t.go(p);start=time.perf_counter();p.locator('#global-search').fill('softmax')
        p.locator('.search-results li').first.wait_for(timeout=30000)
        preview=round(time.perf_counter()-start,3)
        final.search_done(p,'softmax');completed=round(time.perf_counter()-start,3)
        resources=p.evaluate("()=>performance.getEntriesByType('resource').filter(x=>x.initiatorType==='script').sort((a,b)=>b.duration-a.duration).slice(0,8).map(x=>({url:x.name.split('/').slice(-2).join('/'),duration:Math.round(x.duration)}))")
        t.record('section-search-preview-and-final',True,preview_seconds=preview,final_seconds=completed,slowest_scripts=resources)
        item=p.locator('.search-results li a[href*="section="]').first;href=item.get_attribute('href');item.click()
        p.locator('#unit-select').wait_for();p.wait_for_timeout(350)
        target=p.evaluate("()=>{const id=new URLSearchParams(location.hash.split('?')[1]||'').get('section');const el=document.getElementById('section-'+id);return {id,exists:!!el,top:el?.getBoundingClientRect().top,title:el?.querySelector('h2')?.textContent}}")
        t.record('final-search-precise-anchor',target['exists'] and target['id'] and abs(target['top'])<220,href=href,target=target)
        t.snap(p,'final-search-section-anchor')
    except Exception as e:t.record('section-search-exception',False,error=str(e),trace=traceback.format_exc())
    t.record('section-search-page-errors',not t.ERRORS,errors=t.ERRORS)
    ctx.close();browser.close()
destination=t.ART/'results-final-search-anchor.json'
destination.write_text(json.dumps(t.RESULTS,ensure_ascii=False,indent=2),encoding='utf-8')
print('RESULT_FILE',destination,flush=True)

# Acceptance failures return a nonzero exit status.
if __name__ == "__main__":
    raise SystemExit(0 if all(row.get("passed") is True for row in t.RESULTS) else 1)
