from pathlib import Path
import sys,json,datetime
sys.path.insert(0,'C:/Users/hpisj/mambaforge/Lib/site-packages')
from playwright.sync_api import sync_playwright
R=Path(sys.argv[1]);P='20261123-codeswitch-complete-full';L='code-switching-language-model-monolingual-2020'
E=R/'.qa'/f'{P}-offline-stage';rows=[];findings=[];screens=[]
with sync_playwright()as p:
    b=p.chromium.launch(executable_path='C:/Program Files/Google/Chrome/Application/chrome.exe',headless=True,args=['--allow-file-access-from-files'])
    g=b.new_page()
    for width in [320,390,960]:
        g.set_viewport_size({'width':width,'height':900});g.goto((E/(L+'.html')).as_uri(),wait_until='load');g.evaluate('document.fonts.ready')
        g.evaluate('()=>document.querySelectorAll("details").forEach(e=>e.open=true)')
        math=g.locator('.katex-display .katex-html').evaluate_all('a=>a.map(e=>{const r=document.createRange();r.selectNodeContents(e);return{formula:e.textContent,width:r.getBoundingClientRect().width,available:e.closest(".katex-display").clientWidth}})')
        state=g.evaluate('()=>({width:document.documentElement.scrollWidth,errors:[...document.querySelectorAll(".katex-error")].map(e=>e.textContent),tables:document.querySelectorAll("tbody").length})')
        over=[x for x in math if x['width']>x['available']+1]
        row={'viewport':width,'formula_count':len(math),'formulas':math,'overflow':over,**state};rows.append(row)
        if over or state['errors']or state['width']>width+1:findings.append(row)
        g.locator('#worked-c04').scroll_into_view_if_needed();s=R/'.qa/codeswitch-offline-ui'/f'formulas-{width}.png';g.screenshot(path=str(s));screens.append(s.relative_to(R).as_posix())
    b.close()
report={'status':'PASS'if not findings else'FINDINGS','rows':rows,'findings':findings,'screenshots':screens,'finished':datetime.datetime.now(datetime.timezone.utc).isoformat()}
(R/'sources/notes'/f'{P}-offline-layout-review.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'status':report['status'],'formulas':len(rows[0]['formulas']),'findings':[{'width':r['viewport'],'overflow':r['overflow'],'errors':r['errors']}for r in findings]},ensure_ascii=False),flush=True)
if findings:raise SystemExit(1)
