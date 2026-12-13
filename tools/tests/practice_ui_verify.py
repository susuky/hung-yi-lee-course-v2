from __future__ import annotations
import json, sys
from pathlib import Path
import tempfile

ROOT=(Path(__file__).resolve().parents[2] / 'course')
sys.path.insert(0,str(ROOT.parent / '.qa/deps'))
from playwright.sync_api import sync_playwright, expect
URL=(ROOT/'index.html').as_uri()
OUT=Path(tempfile.mkdtemp(prefix='hylee-practice-test-'))
BROWSER=next(p for p in [Path('C:/Program Files/Google/Chrome/Application/chrome.exe'),Path('C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe')] if p.is_file())
errors,checks=[],[]
with sync_playwright() as p:
    browser=p.chromium.launch(executable_path=str(BROWSER),headless=True)
    context=browser.new_context(viewport={'width':1536,'height':1024},device_scale_factor=1)
    def open_lesson(lesson_id):
        page=context.new_page()
        page.on('pageerror',lambda e:errors.append(str(e)))
        page.on('console',lambda m:errors.append(m.text) if m.type=='error' else None)
        page.goto(URL+'#/lesson/'+lesson_id)
        expect(page.locator('.reader h1')).to_be_visible()
        page.locator('.reader img').evaluate_all('(images)=>images.forEach(img=>img.loading="eager")')
        page.wait_for_function('Array.from(document.querySelectorAll(".reader img")).every(img=>img.complete)')
        assert not page.locator('.reader img').evaluate_all('(images)=>images.filter(img=>!img.naturalWidth).map(img=>img.src)')
        return page
    zero_page=open_lesson('multi-gpu-training')
    zero=zero_page.locator('[data-lab="zero-memory"]')
    expect(zero).to_have_attribute('data-mounted','true')
    assert zero.locator('[data-total]').evaluate_all('(cells)=>cells.map(c=>Number(c.dataset.total))')==[128,56,44,32]
    zero.locator('[data-input="gpus"]').fill('8')
    assert zero.locator('[data-total]').evaluate_all('(cells)=>cells.map(c=>Number(c.dataset.total))')==[128,44,30,16]
    zero.locator('[data-input="gpus"]').fill('1')
    assert zero.locator('[data-total]').evaluate_all('(cells)=>cells.map(c=>Number(c.dataset.total))')==[128,128,128,128]
    zero.locator('[data-input="gpus"]').fill('4')
    zero.scroll_into_view_if_needed()
    zero_page.screenshot(animations='disabled',path=str(OUT/'practice-zero-desktop.png'))
    checks.append('ZeRO 8B: 4 GPUs 128/56/44/32 GB; 8 GPUs 128/44/30/16 GB; 1 GPU all 128 GB')
    rrf_page=open_lesson('rag-workshop')
    rrf=rrf_page.locator('[data-lab="rrf"]')
    expect(rrf).to_have_attribute('data-mounted','true')
    expect(rrf.locator('[data-output="selected"]')).to_have_text('送入 context：c1 → c5 → c4')
    rrf.locator('[data-input="top"]').fill('5')
    expect(rrf.locator('[data-output="selected"]')).to_have_text('送入 context：c1 → c5 → c4 → c3 → c2')
    rrf.locator('[data-input="sparse"]').fill('c1,c1')
    expect(rrf.locator('[data-output="error"]')).to_contain_text('不重複')
    expect(rrf.locator('[data-output="rows"] tr')).to_have_count(0)
    rrf.locator('[data-input="sparse"]').fill('c1,c2')
    rrf.locator('[data-input="dense"]').fill('c2,c3')
    rrf.locator('[data-input="k"]').fill('0')
    rrf.locator('[data-input="top"]').fill('3')
    expect(rrf.locator('[data-output="selected"]')).to_have_text('送入 context：c2 → c1 → c3')
    assert rrf.locator('[data-score]').evaluate_all('(cells)=>cells.map(c=>Number(c.dataset.score))')==[1.5,1,0.5]
    checks.append('RRF default top 3 and top 5, duplicate recovery, missing-rank zero contribution')
    shape_page=open_lesson('pytorch-training-loop')
    shape=shape_page.locator('[data-lab="tensor-shape"]')
    expect(shape).to_have_attribute('data-mounted','true')
    outputs={'transpose':'(2, 4, 3)','unsqueeze':'(2, 1, 3, 4)','squeeze':'(2, 3, 4)','flatten':'(2, 12)','linear':'(2, 3, 2)','cat':'(2, 6, 4)'}
    for op,expected in outputs.items():
        shape.locator('[data-input="op"]').select_option(op)
        expect(shape.locator('[data-output="shape"]')).to_have_text(expected)
    shape.locator('[data-input="batch"]').fill('1')
    shape.locator('[data-input="op"]').select_option('squeeze')
    expect(shape.locator('[data-output="shape"]')).to_have_text('(3, 4)')
    shape.locator('[data-input="op"]').select_option('linear')
    expect(shape.locator('[data-output="elements"]')).to_contain_text('共 10 個')
    checks.append('All six tensor operations with B=2, B=1 squeeze, Linear parameter count')
    checks.append('All three actual lesson pages mount their labs and load original images')
    for page,lab,name in [(zero_page,zero,'zero'),(rrf_page,rrf,'rrf'),(shape_page,shape,'tensor')]:
        page.set_viewport_size({'width':390,'height':844})
        lab.scroll_into_view_if_needed()
        dimensions=page.evaluate('({width:innerWidth,scroll:document.documentElement.scrollWidth})')
        assert dimensions['scroll']<=dimensions['width']+1,(name,dimensions)
        page.screenshot(animations='disabled',path=str(OUT/f'practice-{name}-mobile.png'))
    checks.append('390px: ZeRO/RRF/tensor controls remain inside viewport; wide tables scroll within container')
    context.close()
    browser.close()
assert not errors,errors
report={'ok':True,'checks':checks,'javascript_errors':errors,
        'lessons':['multi-gpu-training','rag-workshop','pytorch-training-loop']}
(OUT/'practice-ui-verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(report,ensure_ascii=False,indent=2))
