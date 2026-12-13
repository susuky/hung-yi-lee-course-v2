"""Reader deep links, reloads and history restore their intended positions online and offline."""
from __future__ import annotations
import json
import os
from pathlib import Path
import sys

ROOT = (Path(__file__).resolve().parents[2] / 'course')
sys.path.insert(0, str(ROOT.parent / '.qa' / 'deps'))
from playwright.sync_api import sync_playwright

BASE = os.environ.get('LECTURE_BASE_URL', 'http://127.0.0.1:8795/').rstrip('/') + '/'
KEY = 'hylee-study-notes-v1'
LESSON_ID = 'income-classification-workshop-2019'
READER = '#/lesson/' + LESSON_ID
SHARED = READER + '?section=shared-covariance'
EXERCISES = READER + '?section=exercises'
BROWSER = next((str(path) for path in [
    Path('C:/Program Files/Google/Chrome/Application/chrome.exe'),
    Path('C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe')
] if path.exists()), None)


def snapshot(page):
    return page.evaluate("""(key) => ({
      url:location.href, y:scrollY, entry:history.state?.readerPosition,
      saved:JSON.parse(localStorage.getItem(key)||'{}').positions?.['income-classification-workshop-2019'],
      topbar:document.querySelector('.topbar')?.getBoundingClientRect().height,
      sectionY:document.getElementById('section-shared-covariance')?.getBoundingClientRect().top,
      exercisesY:document.getElementById('section-exercises')?.getBoundingClientRect().top
    })""", KEY)


def follow(page, href):
    # A normal incoming anchor creates a history entry; the reader TOC intentionally replaces one.
    page.evaluate("""(href) => {
      document.querySelector('[data-reader-position-link]')?.remove();
      const link=document.createElement('a');
      link.dataset.readerPositionLink='';
      link.href=href;
      link.textContent='Open reader link';
      link.style.cssText='position:fixed;top:8px;right:8px;z-index:100000;padding:8px;background:white;color:black';
      document.body.appendChild(link);
    }""", href)
    page.locator('[data-reader-position-link]').click()
    page.wait_for_function('(href) => location.hash===href', arg=href)
    page.evaluate("document.querySelector('[data-reader-position-link]')?.remove()")


def stable(page, href, expected=None, section=None):
    page.locator('#unit-select').wait_for(timeout=45000)
    page.evaluate('window.__readerPositionStable=null')
    page.wait_for_function("""({href,expected,section,key,lessonId}) => {
      if(location.hash!==href || !document.querySelector('#unit-select'))return false;
      const y=scrollY, entry=history.state?.readerPosition;
      const saved=JSON.parse(localStorage.getItem(key)||'{}').positions?.[lessonId];
      const target=section && document.getElementById('section-'+section);
      const offset=Math.ceil(document.querySelector('.topbar').getBoundingClientRect().height)+12;
      const atTarget=section ? Boolean(target)&&Math.abs(target.getBoundingClientRect().top-offset)<3
        : Math.abs(y-expected)<3;
      const visibleImages=[...document.querySelectorAll('.reader img')].filter(image=>{
        const box=image.getBoundingClientRect();return box.bottom>0&&box.top<innerHeight;
      });
      const ready=atTarget&&entry?.url===href&&entry.key===lessonId&&Math.abs(entry.y-y)<2
        &&Math.abs(saved-y)<2&&visibleImages.every(image=>image.complete)
        &&(!document.fonts||document.fonts.status==='loaded');
      if(!ready){window.__readerPositionStable=null;return false;}
      const before=window.__readerPositionStable;
      if(!before||Math.abs(before.y-y)>0.5)window.__readerPositionStable={y,at:performance.now()};
      return performance.now()-window.__readerPositionStable.at>=250;
    }""", arg=dict(href=href, expected=expected, section=section, key=KEY, lessonId=LESSON_ID), timeout=15000)
    return snapshot(page)


def move_and_save(page, href, distance):
    expected = page.evaluate("""(distance) => {
      const y=Math.min(document.documentElement.scrollHeight-innerHeight,scrollY+distance);
      scrollTo(0,y);return y;
    }""", distance)
    return stable(page, href, expected=expected)['y']


def run_case(browser, name, base, width, offline):
    context = browser.new_context(viewport={'width':width, 'height':900 if width>320 else 844},
                                  offline=offline, reduced_motion='reduce')
    errors = []
    page = context.new_page()
    page.on('pageerror', lambda error: errors.append(str(error)))
    checks, positions = [], {}
    phase = 'initial incoming section link'
    try:
        page.goto(base + '#/topics', wait_until='domcontentloaded')
        page.locator('#main h1').first.wait_for(timeout=45000)
        follow(page, SHARED)
        positions['shared_anchor'] = stable(page, SHARED, section='shared-covariance')['y']
        positions['shared_saved'] = move_and_save(page, SHARED, 900)
        assert positions['shared_saved'] - positions['shared_anchor'] > 850

        phase = 'reload section entry'
        page.reload(wait_until='domcontentloaded')
        stable(page, SHARED, expected=positions['shared_saved'])
        checks.append('a fresh section link lands below the toolbar, then reload restores its saved reading position')

        phase = 'new exercises link'
        follow(page, EXERCISES)
        positions['exercises_anchor'] = stable(page, EXERCISES, section='exercises')['y']
        positions['exercises_saved'] = move_and_save(page, EXERCISES, 650)
        assert positions['exercises_saved'] - positions['exercises_anchor'] > 600

        phase = 'back to shared-covariance history entry'
        page.go_back(wait_until='domcontentloaded')
        stable(page, SHARED, expected=positions['shared_saved'])
        phase = 'forward to exercises history entry'
        page.go_forward(wait_until='domcontentloaded')
        stable(page, EXERCISES, expected=positions['exercises_saved'])
        checks.append('back and forward restore the separate positions of two section history entries')

        phase = 'new same-section link after topics'
        follow(page, '#/topics')
        page.locator('#main h1').first.wait_for()
        follow(page, SHARED)
        positions['shared_new_link'] = stable(page, SHARED, section='shared-covariance')['y']
        assert abs(positions['shared_new_link'] - positions['shared_saved']) > 850
        checks.append('a new incoming link to the same section starts at its heading after leaving the reader')

        phase = 'ordinary reader resume without section'
        positions['plain_saved'] = move_and_save(page, SHARED, 700)
        follow(page, '#/topics')
        page.locator('#main h1').first.wait_for()
        follow(page, READER)
        stable(page, READER, expected=positions['plain_saved'])
        page.reload(wait_until='domcontentloaded')
        stable(page, READER, expected=positions['plain_saved'])
        checks.append('links without a section and their reloads retain the previous reading position')
        assert not errors, errors
        return dict(name=name, ok=True, checks=checks, positions=positions, page_errors=errors)
    except Exception as error:
        return dict(name=name, ok=False, phase=phase, error=str(error).split('Aria snapshot:')[0][:1500],
                    observed=snapshot(page), checks=checks, positions=positions, page_errors=errors)
    finally:
        context.close()


def run():
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=BROWSER, headless=True)
        try:
            results = []
            for settings in [
                ('HTTP desktop 1440', BASE, 1440, False),
                ('offline file mobile 320', (ROOT / 'index.html').as_uri(), 320, True)
            ]:
                result = run_case(browser, *settings)
                results.append(result)
                print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
        finally:
            browser.close()
    raise SystemExit(0 if all(result['ok'] for result in results) else 1)


if __name__ == '__main__':
    run()
