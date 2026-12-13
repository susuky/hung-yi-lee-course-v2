from __future__ import annotations
import json
import math
import sys
from pathlib import Path
import tempfile

ROOT = (Path(__file__).resolve().parents[2] / 'course')
sys.path.insert(0, str(ROOT.parent / '.qa' / 'deps'))
from playwright.sync_api import sync_playwright, expect

URL = (ROOT / 'index.html').as_uri()
QA = Path(tempfile.mkdtemp(prefix='hylee-content-test-'))
BROWSER = next(p for p in [Path('C:/Program Files/Google/Chrome/Application/chrome.exe'), Path('C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe')] if p.is_file())

def read_number(locator):
    return float(locator.inner_text().replace(',', ''))

def set_range(locator, value):
    locator.evaluate("(node,value)=>{node.value=String(value);node.dispatchEvent(new Event('input',{bubbles:true}));}", value)

def run():
    report = {'scheme': 'file', 'pages': [], 'checks': [], 'failures': []}
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=str(BROWSER), headless=True)
        context = browser.new_context(viewport={'width': 1536, 'height': 1024}, device_scale_factor=1)
        page = context.new_page()
        page.on('pageerror', lambda err: report['failures'].append({'javascript': str(err)}))
        page.goto(URL)
        lessons = page.evaluate("window.LESSONS.filter(x=>x.status==='ready').map(x=>({id:x.id,title:x.title}))")
        for lesson in lessons:
            page.set_viewport_size({'width': 1536, 'height': 1024})
            page.goto(URL+'#/lesson/'+lesson['id'])
            expect(page.locator('#main h1')).to_have_text(lesson['title'])
            page.locator('.reader img').evaluate_all("(images)=>images.forEach(image=>image.loading='eager')")
            page.wait_for_function("Array.from(document.querySelectorAll('.reader img')).every(x=>x.complete)", timeout=30000)
            missing = page.locator('.reader img').evaluate_all("(images)=>images.filter(x=>!x.naturalWidth).map(x=>x.getAttribute('src'))")
            errors = page.locator('.katex-error').evaluate_all("(items)=>items.map(x=>({text:x.textContent,error:x.getAttribute('title')}))")
            unmounted = page.locator('[data-lab]:not([data-mounted])').evaluate_all("(items)=>items.map(x=>x.dataset.lab)")
            count = page.locator('.reader img').count()
            math_count = page.locator('.katex').count()
            dimensions = page.evaluate('({width:innerWidth,scroll:document.documentElement.scrollWidth})')
            item = {'id': lesson['id'], 'images': count, 'math': math_count, 'desktop_width': dimensions['scroll']}
            if missing or errors or unmounted or dimensions['scroll'] > dimensions['width']+1:
                report['failures'].append({'id':lesson['id'],'images':missing,'katex':errors,'unmounted_labs':unmounted,'desktop':dimensions})
            page.set_viewport_size({'width':390,'height':844})
            page.wait_for_timeout(50)
            dimensions = page.evaluate('({width:innerWidth,scroll:document.documentElement.scrollWidth})')
            item['mobile_width'] = dimensions['scroll']
            if dimensions['scroll'] > dimensions['width']+1:
                overflow = page.locator('body *').evaluate_all("(items)=>items.filter(x=>x.getBoundingClientRect().right>innerWidth+1 && getComputedStyle(x).position!=='fixed').slice(0,12).map(x=>({tag:x.tagName,class:x.className,right:x.getBoundingClientRect().right}))")
                report['failures'].append({'id':lesson['id'],'mobile':dimensions,'elements':overflow})
            report['pages'].append(item)
        print(f"Scanned {len(lessons)} lessons, {sum(x['images'] for x in report['pages'])} images, {sum(x['math'] for x in report['pages'])} formulas.", flush=True)

        page.goto(URL+'#/lesson/position-encoding')
        assert page.locator('#section-rope .katex mtable mtr').count() == 2
        report['checks'].append('RoPE rotation matrix renders as two rows')

        page.set_viewport_size({'width':1536,'height':1024})
        page.goto(URL+'#/lesson/model-editing')
        edit = page.locator('[data-lab="rank-one-edit"]')
        expect(edit.locator('[data-probe="0"] [data-result]')).to_have_text('(1, 1)')
        expect(edit.locator('[data-probe="1"] [data-result]')).to_have_text('(0, 1)')
        expect(edit.locator('[data-probe="2"] [data-result]')).to_have_text('(1, 2)')
        edit.locator('[data-target="2"]').click()
        expect(edit.locator('[data-probe="0"] [data-result]')).to_have_text('(1, 2)')
        expect(edit.locator('[data-probe="1"] [data-result]')).to_have_text('(0, 1)')
        expect(edit.locator('[data-probe="2"] [data-result]')).to_have_text('(1, 3)')
        edit.locator('[data-reset]').click()
        report['checks'].append('Rank-one update: target mapping, unchanged orthogonal input, changed mixed input')

        page.goto(URL+'#/lesson/model-merging')
        merge = page.locator('[data-lab="task-vector"]')
        expect(merge.locator('[data-output="weights"]')).to_have_text('(1, 2, 1)')
        expect(merge.locator('[data-task="0"] [data-result]')).to_have_text('4')
        expect(merge.locator('[data-task="1"] [data-result]')).to_have_text('7')
        merge.locator('[data-input="scenario"]').select_option('separate')
        expect(merge.locator('[data-output="weights"]')).to_have_text('(1, 0, 1)')
        expect(merge.locator('[data-task="0"] [data-result]')).to_have_text('2')
        expect(merge.locator('[data-task="1"] [data-result]')).to_have_text('3')
        merge.locator('[data-coeff=".5"]').click()
        expect(merge.locator('[data-task="0"] [data-result]')).to_have_text('1')
        expect(merge.locator('[data-task="1"] [data-result]')).to_have_text('1.5')
        report['checks'].append('Task vector: slide 21 interference, slide 22 preserved outputs, weighted deltas')

        page.evaluate("""() => {
          const box=document.createElement('div');box.id='qa-new-labs';
          box.innerHTML=['diffusion-steps','flow-matching','speech-token'].map(name=>'<div data-lab="'+name+'"></div>').join('');
          document.querySelector('.reader').appendChild(box);window.LectureLabs.mount(box);
        }""")
        diffusion = page.locator('#qa-new-labs [data-lab="diffusion-steps"]')
        assert abs(read_number(diffusion.locator('[data-output="error"]')) + .15) < 1e-6
        reconstructed = diffusion.locator('[data-vector="2"] td').evaluate_all("(cells)=>cells.map(x=>Number(x.dataset.value))")
        assert all(abs(value - (original-.15)) < 1e-12 for value,original in zip(reconstructed,[0,0,1,1,1,1,0,0]))
        set_range(diffusion.locator('[data-input="alpha"]'), .05)
        set_range(diffusion.locator('[data-input="delta"]'), .5)
        assert abs(read_number(diffusion.locator('[data-output="error"]')) + math.sqrt(19)*.5) < 1e-6
        diffusion.locator('[data-perfect]').click()
        reconstructed = diffusion.locator('[data-vector="2"] td').evaluate_all("(cells)=>cells.map(x=>Number(x.dataset.value))")
        assert all(abs(value-original) < 1e-12 for value,original in zip(reconstructed,[0,0,1,1,1,1,0,0]))
        report['checks'].append('Diffusion: default and alpha boundary reconstruction error; zero noise-prediction error recovers x0')

        flow = page.locator('#qa-new-labs [data-lab="flow-matching"]')
        errors = []
        for n in [2,8,64]:
            flow.locator('[data-input="steps"]').select_option(str(n))
            endpoint = (1+1j*math.pi/(2*n))**n
            expected = abs(endpoint-1j)
            actual = read_number(flow.locator('[data-output="error"]'))
            assert abs(actual-expected)<1e-6,(n,actual,expected)
            errors.append(actual)
        assert errors[2] < errors[1] < errors[0]
        report['checks'].append('Flow: Euler endpoint checked against complex-power solution; error falls from 2 to 8 to 64 steps')
        flow.locator('[data-input="steps"]').select_option('8')
        flow.screenshot(path=str(QA/'ui-flow-lab.png'))

        speech = page.locator('#qa-new-labs [data-lab="speech-token"]')
        expect(speech.locator('[data-output="frames"]')).to_have_text('100 幀')
        expect(speech.locator('[data-output="tokens"]')).to_have_text('800 個')
        expect(speech.locator('[data-output="bitrate"]')).to_have_text('4 kbps')
        speech.locator('[data-input="duration"]').select_option('10')
        speech.locator('[data-input="rate"]').select_option('100')
        set_range(speech.locator('[data-input="books"]'), 1)
        expect(speech.locator('[data-output="frames"]')).to_have_text('1,000 幀')
        expect(speech.locator('[data-output="tokens"]')).to_have_text('1,000 個')
        expect(speech.locator('[data-output="bitrate"]')).to_have_text('1 kbps')
        report['checks'].append('Speech indices: duration/frame/codebook product, 10 bits/index, decimal kbps')

        page.set_viewport_size({'width':390,'height':844})
        dimensions = page.evaluate('({width:innerWidth,scroll:document.documentElement.scrollWidth})')
        assert dimensions['scroll']<=391,dimensions
        for lab in [diffusion,flow,speech]:
            lab.scroll_into_view_if_needed()
        report['checks'].append('New generative labs remain within 390px page width')

        page.goto(URL+'#/lesson/kv-cache')
        mobile_toc = page.locator('.mobile-toc')
        expect(mobile_toc).to_be_visible()
        mobile_toc.locator('summary').click()
        mobile_toc.locator('[data-scroll="exercises"]').click()
        expect(page.locator('#section-exercises h2')).to_be_in_viewport()
        report['checks'].append('Mobile contents opens and jumps to exercises')

        for width,height,route,shot in [
            (1536,1024,'#/','ui-home-desktop.png'),
            (1536,1024,'#/lesson/attention-basics','ui-reader-desktop.png'),
            (390,844,'#/','ui-home-mobile.png'),
            (390,844,'#/lesson/kv-cache','ui-reader-mobile.png'),
            (390,844,'#/sources','ui-sources-mobile.png'),
        ]:
            preview_context = browser.new_context(viewport={'width':width,'height':height}, device_scale_factor=1)
            preview_page = preview_context.new_page()
            preview_page.goto(URL+route)
            preview_page.wait_for_selector('#main h1')
            preview_page.wait_for_timeout(160)
            preview_page.screenshot(path=str(QA/shot))
            if route == '#/':
                assert preview_page.locator('.continue-row').count() == 0
            preview_context.close()
        report['screenshots_clean_context'] = True
        page.goto(URL+'#/sources')
        scope_note = page.evaluate("window.CATALOG.scope.coverage_note")
        assert scope_note
        page.locator('.scope-details summary').click()
        expect(page.locator('#source-scope p')).to_have_count(1)
        expect(page.locator('#source-scope')).to_have_text(scope_note)
        expect(page.locator('#source-scope')).to_be_visible()
        report['checks'].append('Source drawer shows the complete catalog coverage note once')
        context.close()
        browser.close()
    report['ok'] = not report['failures']
    (QA/'content-verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2))
    if report['failures']:
        raise SystemExit(1)

if __name__=='__main__':
    run()
