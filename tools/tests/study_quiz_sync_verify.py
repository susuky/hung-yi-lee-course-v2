"""Quiz UI stays consistent across tabs without replacing the reader or pending input."""
from __future__ import annotations
import json
import os
from pathlib import Path
import sys

ROOT = (Path(__file__).resolve().parents[2] / 'course')
sys.path.insert(0, str(ROOT.parent / '.qa' / 'deps'))
from playwright.sync_api import sync_playwright, expect

BASE = os.environ.get('LECTURE_BASE_URL', 'http://127.0.0.1:8795/').rstrip('/') + '/'
KEY = 'hylee-study-notes-v1'
LESSON_ID = 'ml2019-hw5-adversarial'
LESSON = json.loads((ROOT / 'content/lessons' / (LESSON_ID + '.json')).read_text(encoding='utf-8'))
BROWSER = next((str(path) for path in [
    Path('C:/Program Files/Google/Chrome/Application/chrome.exe'),
    Path('C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe')
] if path.exists()), None)


def quiz(page, index=0):
    return page.locator('.quiz[data-quiz="' + str(index) + '"]')


def stored(page):
    return page.evaluate('(key) => JSON.parse(localStorage.getItem(key) || "{}")', KEY)


def attempt(page, index=0):
    return next((record for record in stored(page).get('attempts', {}).values()
                 if record.get('lessonId') == LESSON_ID and record.get('exerciseIndex') == index), None)


def order(page, index=0):
    return quiz(page, index).locator('input').evaluate_all('(inputs) => inputs.map(input => Number(input.value))')


def choose(page, index, option):
    quiz(page, index).get_by_role('radio', name=option, exact=True).check()


def submit(page, index=0):
    quiz(page, index).locator('[data-check-quiz]').click()


def correct(index):
    exercise = LESSON['exercises'][index]
    return exercise['options'][int(exercise['answer'])]


def history(page, index, count):
    expect(quiz(page, index).locator('.quiz-history summary')).to_have_text('作答紀錄（' + str(count) + ' 次）')


def inspect(page):
    return page.evaluate("""() => ({
      progress:window.HyleeStudy?.getProgress(),
      quizzes:[...document.querySelectorAll('.quiz')].slice(0,3).map(quiz=>({
        index:quiz.dataset.quiz,selected:quiz.querySelector('input:checked')?.value,
        button:quiz.querySelector('[data-check-quiz]')?.textContent,
        answer:quiz.querySelector('.quiz-answer')?.textContent,
        history:quiz.querySelector('.quiz-history')?.textContent
      }))
    })""")


def open_lesson(page, reverse=False):
    first = LESSON['exercises'][0]
    key = LESSON_ID + '::id:' + first['id']
    values = list(range(len(first['options'])))
    if reverse:
        values.reverse()
    page.add_init_script("""(() => {
      if(location.protocol!=='http:' && location.protocol!=='https:')return;
      const {key,order}=__QUIZ_SEED__;
      const storageId='hylee-quiz-order:'+key;
      if(!sessionStorage.getItem(storageId))sessionStorage.setItem(storageId,JSON.stringify({
        attempt:new Date().toISOString().slice(0,10)+':0',order
      }));
    })();""".replace('__QUIZ_SEED__', json.dumps(dict(key=key, order=values))))
    page.goto(BASE + '#/lesson/' + LESSON_ID, wait_until='domcontentloaded')
    quiz(page).wait_for(timeout=45000)


def run():
    checks = []
    errors = []
    phase = 'load'
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=BROWSER, headless=True)
        context = browser.new_context(viewport={'width':1280, 'height':900})
        context.on('page', lambda page: page.on('pageerror', lambda error: errors.append(str(error))))
        a, b = context.new_page(), context.new_page()
        separate = None
        try:
            open_lesson(a)
            open_lesson(b, reverse=True)
            assert order(a) != order(b), 'the two tabs must exercise different option orders'
            b.locator('#lesson-note').fill('跨分頁作答時保留這份筆記')
            b.wait_for_function('(key) => JSON.parse(localStorage.getItem(key)).notes?.["ml2019-hw5-adversarial"] === "跨分頁作答時保留這份筆記"', arg=KEY)
            b.evaluate("""() => {
              window.__quizReader=document.querySelector('.reader');
              window.__quizOptions=document.querySelector('.quiz .quiz-options');
              window.__quizNote=document.querySelector('#lesson-note');
              const top=document.querySelector('.quiz').getBoundingClientRect().top+scrollY;
              scrollTo(0,top-100);
            }""")
            original_order = order(b)
            before_y = quiz(b).bounding_box()['y']

            phase = 'remote wrong answer'
            choose(a, 0, '正確類別的機率')
            submit(a)
            expect(quiz(b).locator('.quiz-feedback.incorrect')).to_be_visible(timeout=10000)
            expect(quiz(b).get_by_role('radio', name='正確類別的機率', exact=True)).to_be_checked()
            history(b, 0, 1)

            phase = 'remote corrected answer'
            choose(a, 0, '正確類別的交叉熵')
            submit(a)
            expect(quiz(b).locator('.quiz-feedback.correct')).to_be_visible(timeout=10000)
            expect(quiz(b).get_by_role('radio', name='正確類別的交叉熵', exact=True)).to_be_checked()
            history(b, 0, 2)
            assert attempt(b)['correct'] is True and len(attempt(b)['history']) == 2
            assert b.evaluate('window.HyleeStudy.getProgress().answered') == 1
            assert b.evaluate('window.HyleeStudy.getProgress().correct') == 1
            assert order(b) == original_order
            assert abs(quiz(b).bounding_box()['y'] - before_y) < 3
            assert b.evaluate('window.__quizReader===document.querySelector(".reader") && window.__quizOptions===document.querySelector(".quiz .quiz-options") && window.__quizNote===document.querySelector("#lesson-note")')
            expect(b.locator('#lesson-note')).to_have_value('跨分頁作答時保留這份筆記')
            checks.append('remote wrong then correct updates selection, explanation, two attempts and mastery without moving or replacing the reader')

            phase = 'pending selection with remote attempt'
            quiz(b).locator('.quiz-history summary').click()
            choose(b, 0, '正確類別的機率')
            pending_order = order(b)
            b.evaluate('window.__pendingRadio=document.querySelector(".quiz input:checked")')
            submit(a)
            history(b, 0, 3)
            expect(quiz(b).get_by_role('radio', name='正確類別的機率', exact=True)).to_be_checked()
            expect(quiz(b).locator('[data-check-quiz]')).to_have_text('送出答案')
            expect(quiz(b).locator('.quiz-answer')).to_be_empty()
            assert quiz(b).locator('.quiz-history').evaluate('(history) => history.open')
            assert b.evaluate('document.activeElement===window.__pendingRadio')
            assert order(b) == pending_order
            submit(b)
            history(a, 0, 4)
            expect(quiz(a).locator('.quiz-feedback.incorrect')).to_be_visible()
            expect(quiz(b).locator('.quiz-feedback.incorrect')).to_be_visible()
            assert attempt(a)['selected'] == LESSON['exercises'][0]['options'].index('正確類別的機率')
            checks.append('pending choice and focus survive remote history updates and are graded only after explicit submission')

            phase = 'two questions interleaved'
            choose(b, 0, correct(0))
            choose(a, 1, correct(1))
            submit(a, 1)
            history(b, 1, 1)
            expect(quiz(b, 1).locator('.quiz-feedback.correct')).to_be_visible()
            expect(quiz(b).get_by_role('radio', name=correct(0), exact=True)).to_be_checked()
            expect(quiz(b).locator('[data-check-quiz]')).to_have_text('送出答案')
            expect(quiz(b).locator('.quiz-answer')).to_be_empty()
            submit(b)
            history(a, 0, 5)
            assert len(attempt(a, 1)['history']) == 1 and len(attempt(b, 0)['history']) == 5
            assert b.evaluate('window.HyleeStudy.getProgress().answered') == 2
            checks.append('interleaved submissions retain both questions and leave unrelated pending selections untouched')

            phase = 'backup import while pending'
            separate = browser.new_context(viewport={'width':1280, 'height':900})
            c = separate.new_page()
            c.on('pageerror', lambda error: errors.append(str(error)))
            open_lesson(c)
            choose(c, 0, '正確類別的機率')
            submit(c)
            choose(c, 0, correct(0))
            submit(c)
            choose(c, 2, correct(2))
            submit(c, 2)
            payload = c.evaluate('window.HyleeStudy.exportState()')
            choose(b, 0, '正確類別的機率')
            result = a.evaluate('(payload) => window.HyleeStudy.importState(payload)', payload)
            assert result['saved'] is True
            history(b, 0, 7)
            history(b, 2, 1)
            expect(quiz(b, 2).get_by_role('radio', name=correct(2), exact=True)).to_be_checked()
            expect(quiz(b, 2).locator('.quiz-feedback.correct')).to_be_visible()
            expect(quiz(b).get_by_role('radio', name='正確類別的機率', exact=True)).to_be_checked()
            expect(quiz(b).locator('[data-check-quiz]')).to_have_text('送出答案')
            expect(quiz(b).locator('.quiz-answer')).to_be_empty()
            assert len(attempt(b, 1)['history']) == 1
            submit(b)
            history(b, 0, 8)
            assert attempt(b)['correct'] is False
            checks.append('imported real backups update untouched questions and merged histories while preserving a pending choice')

            phase = 'reload and shuffle'
            previous_order = order(b)
            b.reload(wait_until='domcontentloaded')
            quiz(b).wait_for(timeout=45000)
            history(b, 0, 8)
            assert sorted(order(b)) == sorted(previous_order) and order(b) != previous_order
            expect(quiz(b).get_by_role('radio', name='正確類別的機率', exact=True)).to_be_checked()
            expect(quiz(b).locator('.quiz-feedback.incorrect')).to_be_visible()
            assert len(attempt(b, 1)['history']) == 1 and len(attempt(b, 2)['history']) == 1
            expect(b.locator('#lesson-note')).to_have_value('跨分頁作答時保留這份筆記')
            assert not errors, errors
            checks.append('reload reshuffles display order while keeping semantic answer, grading, all histories and notes correct')
            print(json.dumps({'ok':True, 'checks':checks, 'page_errors':errors}, ensure_ascii=False, indent=2), flush=True)
        except Exception as error:
            print(json.dumps({'ok':False, 'phase':phase, 'error':str(error).split('Aria snapshot:')[0][:1500], 'observed':inspect(b), 'checks':checks, 'page_errors':errors}, ensure_ascii=False, indent=2), flush=True)
            raise SystemExit(1)
        finally:
            if separate:
                separate.close()
            context.close()
            browser.close()


if __name__ == '__main__':
    run()
