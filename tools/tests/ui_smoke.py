from __future__ import annotations
import json
import math
import sys
from pathlib import Path
import tempfile

ROOT = (Path(__file__).resolve().parents[2] / 'course')
sys.path.insert(0, str(ROOT.parent / '.qa' / 'deps'))
from playwright.sync_api import sync_playwright, expect

SCREENSHOTS = Path(tempfile.mkdtemp(prefix='hylee-ui-smoke-'))
SCREENSHOTS.mkdir(exist_ok=True)
URL = (ROOT / 'index.html').as_uri()
BROWSERS = [Path('C:/Program Files/Google/Chrome/Application/chrome.exe'), Path('C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe')]
BROWSER = next(path for path in BROWSERS if path.is_file())

def run():
    results = []
    failures = []
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=str(BROWSER), headless=True)
        context = browser.new_context(viewport={'width': 1536, 'height': 1024}, device_scale_factor=1)
        page = context.new_page()
        page.on('pageerror', lambda error: failures.append(str(error)))
        page.goto(URL)
        expect(page.locator('#main h1')).to_have_text('學習講義')
        page.screenshot(path=str(SCREENSHOTS / 'ui-home-desktop.png'))
        results.append('file:// 首頁與資料載入')

        page.goto(URL + '#/lesson/attention-basics')
        attention = page.locator('[data-lab="attention"]')
        expect(attention.locator('[data-output="vector"]')).to_have_text('[1.2033, 0.7967]')
        attention.locator('[data-uniform]').click()
        expect(attention.locator('[data-output="vector"]')).to_have_text('[1, 1]')
        attention.locator('[data-input="visible"]').select_option('1')
        expect(attention.locator('[data-output="vector"]')).to_have_text('[2, 0]')
        attention.locator('[data-reset-query]').click()
        attention.locator('details summary').click()
        attention.locator('[data-input="v0-0"]').fill('4')
        expect(attention.locator('[data-output="vector"]')).to_have_text('[2.0056, 0.7967]')
        attention.locator('[data-input="v0-0"]').fill('2')
        attention.locator('details summary').click()
        page.evaluate('window.scrollTo(0, 0)')
        page.wait_for_timeout(180)
        page.screenshot(path=str(SCREENSHOTS / 'ui-reader-desktop.png'))
        results.append('Attention：數值、均勻權重與因果遮罩')

        ready_ids = page.evaluate("window.LESSONS.filter(lesson => lesson.status === 'ready').map(lesson => lesson.id)")
        image_count = 0
        for identifier in ready_ids:
            page.goto(URL + '#/lesson/' + identifier)
            page.locator('.reader img').evaluate_all("(images) => images.forEach(image => image.loading = 'eager')")
            page.wait_for_function("Array.from(document.querySelectorAll('.reader img')).every(image => image.complete)", timeout=30000)
            images = page.locator('.reader img').evaluate_all("(images) => images.map(image => ({src:image.getAttribute('src'),loaded:image.complete && image.naturalWidth>0}))")
            missing = [image['src'] for image in images if not image['loaded']]
            assert not missing, (identifier, missing)
            image_count += len(images)
        results.append(f'{len(ready_ids)} 篇 ready 講義、{image_count} 張圖片可載入')

        page.goto(URL + '#/lesson/kv-cache')
        kv = page.locator('[data-lab="kv-cache"]')
        expect(kv.locator('[data-output="gib"]')).to_have_text('1 GiB')
        expect(kv.locator('[data-output="mib"]')).to_have_text('1,024 MiB')
        kv.locator('[data-preset="32"]').click()
        expect(kv.locator('[data-output="gib"]')).to_have_text('4 GiB')
        kv.locator('[data-double]').click()
        expect(kv.locator('[data-output="gib"]')).to_have_text('8 GiB')
        expect(kv.locator('[data-output="capacity"]')).to_have_text('16,384 tokens／序列')
        kv.locator('[data-preset="8"]').click()
        kv.locator('[data-input="tokens"]').fill('8192')
        kv.locator('[data-input="tokens"]').dispatch_event('input')
        kv.scroll_into_view_if_needed()
        page.screenshot(path=str(SCREENSHOTS / 'ui-kv-lab-desktop.png'))
        results.append('KV：1 GiB 初值、head/序列倍增、GiB/MiB 與容量換算')

        note = page.locator('#lesson-note')
        note.fill('驗收筆記：KV Cache 按 KV heads 計算。')
        page.wait_for_function("JSON.parse(localStorage.getItem('hylee-study-notes-v1')).notes['kv-cache']?.includes('驗收筆記')")
        complete = page.locator('.reader-end [data-complete]')
        complete.click()
        expect(complete).to_have_attribute('aria-pressed', 'true')
        page.reload()
        expect(page.locator('#lesson-note')).to_have_value('驗收筆記：KV Cache 按 KV heads 計算。')
        expect(page.locator('.reader-end [data-complete]')).to_have_attribute('aria-pressed', 'true')
        page.evaluate('window.scrollTo(0, 650)')
        page.wait_for_function("JSON.parse(localStorage.getItem('hylee-study-notes-v1')).positions['kv-cache'] > 500")
        page.goto(URL + '#/')
        expect(page.locator('.continue-row')).to_contain_text('KV Cache')
        page.locator('.continue-row a').first.click()
        page.wait_for_function('window.scrollY > 500')
        results.append('筆記、讀完標記、閱讀位置重載還原')

        figure = page.locator('.reader figure img').first
        original_image_url = figure.evaluate('(image) => image.src')
        figure.click()
        expect(page.locator('#image-dialog')).to_be_visible()
        expect(page.locator('#expanded-image')).to_have_attribute('src', original_image_url)
        page.locator('#close-image').click()
        expect(page.locator('#image-dialog')).not_to_be_visible()
        results.append('原圖放大與關閉')

        first_quiz = page.locator('.quiz').first
        if first_quiz.count():
            first_quiz.locator('input').first.check()
            first_quiz.locator('[data-check-quiz]').click()
            expect(first_quiz.locator('.quiz-feedback')).to_be_visible()
            results.append('練習題選答與因果解析')

        page.evaluate("""() => {
          const box=document.createElement('div');box.id='qa-labs';
          box.innerHTML=['gradient','forgetting','self-correction','agent-loop','rope','streaming-softmax'].map(name=>'<div data-lab="'+name+'"></div>').join('');
          document.querySelector('#main').appendChild(box);window.LectureLabs.mount(box);
        }""")
        gradient = page.locator('#qa-labs [data-lab="gradient"]')
        gradient.locator('[data-rate="1"]').click()
        expect(gradient.locator('[data-output="weight"]')).to_have_text('w = 3')
        expect(gradient.locator('[data-output="loss"]')).to_have_text('L(w) = 0')
        gradient.locator('[data-rate="2.1"]').click()
        expect(gradient.locator('[data-output="message"]')).to_contain_text('發散')
        forgetting = page.locator('#qa-labs [data-lab="forgetting"]')
        expect(forgetting.locator('[data-output="weight"]')).to_have_text('2')
        forgetting.locator('[data-lambda="0"]').click()
        expect(forgetting.locator('[data-output="old"]')).to_have_text('8')
        expect(forgetting.locator('[data-output="new"]')).to_have_text('0')
        correction = page.locator('#qa-labs [data-lab="self-correction"]')
        expect(correction.locator('[data-output="accuracy"]')).to_have_text('78.5%')
        correction.locator('[data-scenario="harm"]').click()
        expect(correction.locator('[data-output="accuracy"]')).to_have_text('75%')
        correction.locator('[data-scenario="perfect"]').click()
        expect(correction.locator('[data-output="accuracy"]')).to_have_text('95%')
        agent = page.locator('#qa-labs [data-lab="agent-loop"]')
        agent.locator('[data-run]').click()
        expect(agent.locator('.lab-result strong')).to_have_text('2 / 4 通過')
        agent.locator('input[value="2"]').check()
        agent.locator('[data-run]').click()
        expect(agent.locator('.lab-result strong')).to_have_text('4 / 4 通過')
        results.append('梯度收斂/發散、遺忘二次損失、自我修正機率、Agent 固定測試')
        rope = page.locator('#qa-labs [data-lab="rope"]')
        dot_before = float(rope.locator('[data-output="dot"]').inner_text())
        assert abs(dot_before - math.cos(1.5)) < 0.000001
        rope.locator('[data-shift="10"]').click()
        dot_after = float(rope.locator('[data-output="dot"]').inner_text())
        assert abs(dot_before - dot_after) < 0.000001
        streaming = page.locator('#qa-labs [data-lab="streaming-softmax"]')
        reference = sum(math.exp(score-4)*value for score,value in zip([1,2,3,4],[2,0,4,1])) / sum(math.exp(score-4) for score in [1,2,3,4])
        for size in ['1','2','4']:
            streaming.locator('[data-input="batch"]').select_option(size)
            result = float(streaming.locator('[data-output="result"]').inner_text())
            assert abs(result-reference) < 0.000001
            expect(streaming.locator('[data-output="difference"]')).to_have_text('與一次計算差值：0')
        results.append('RoPE 旋轉內積與共同平移不變、softmax 三種分批大小結果一致')


        page.goto(URL + '#/sources')
        page.locator('#source-type').select_option('courses')
        page.locator('#source-year').select_option('2026')
        assert page.locator('.source-list li').count() >= 1
        page.locator('#source-type').select_option('videos')
        page.locator('#source-query').fill('Attention')
        assert page.locator('.source-list li').count() >= 1
        results.append('來源類型、年度與關鍵字聯合篩選')

        page.locator('#global-search').fill('KV')
        page.wait_for_url('**#/search?q=KV')
        assert page.locator('.lesson-list li').count() >= 1
        results.append('全文搜尋與 hash 路由')

        page.set_viewport_size({'width': 390, 'height': 844})
        for route, shot in [('#/', 'ui-home-mobile.png'), ('#/lesson/kv-cache', 'ui-reader-mobile.png'), ('#/sources', 'ui-sources-mobile.png')]:
            page.goto(URL + route)
            page.wait_for_selector('#main h1')
            page.evaluate('window.scrollTo(0, 0)')
            page.wait_for_timeout(180)
            page.evaluate('document.activeElement.blur()')
            dimensions = page.evaluate('({width:innerWidth,scroll:document.documentElement.scrollWidth})')
            assert dimensions['scroll'] <= dimensions['width'] + 1, (route, dimensions)
            page.screenshot(path=str(SCREENSHOTS / shot))
        page.locator('#open-sidebar').click()
        expect(page.locator('#sidebar')).to_be_in_viewport()
        page.locator('#close-sidebar').click()
        assert not page.locator('body').evaluate("(el)=>el.classList.contains('sidebar-open')")
        results.append('390px 手機版：閱讀/首頁/來源無水平溢出、目錄可收合')
        assert not failures, failures
        results.append('無瀏覽器 JavaScript 錯誤')
        context.close()
        browser.close()
    report = {'ok': True, 'browser': str(BROWSER), 'scheme': 'file', 'desktop': [1536,1024], 'mobile': [390,844], 'checks': results, 'screenshots': [path.name for path in SCREENSHOTS.glob('ui-*.png')]}
    (SCREENSHOTS / 'ui-verification.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))

if __name__ == '__main__':
    run()
