"""Review the actual extracted offline package with Chrome or NotebookClient."""
from pathlib import Path
import argparse, datetime, json, sys, tempfile, time, zipfile

ap = argparse.ArgumentParser()
ap.add_argument('root')
ap.add_argument('--mode', choices=['ui', 'notebooks'], required=True)
args = ap.parse_args()
ROOT = Path(args.root).resolve()
P = '20261123-speech-foundation-2023-full'
IDS = ['speech-foundation-representations-2023', 'speech-foundation-generation-2023', 'speech-foundation-whisper-usm-2023']
LAB = 'assets/labs/speech_foundation_2023'
QUESTION_COUNTS = dict(zip(IDS, [32, 40, 24]))
ZIP = ROOT / 'assets/labs/speech_foundation_2023/speech-foundation-2023-complete.zip'
DEST = Path(tempfile.mkdtemp(prefix='speech-' + args.mode + '-fresh-', dir=ROOT / '.qa'))
with zipfile.ZipFile(ZIP) as z:
    z.extractall(DEST)
OUT = ROOT / '.qa/speech-offline-ui'
OUT.mkdir(exist_ok=True)
report = {'status': 'RUNNING', 'mode': args.mode, 'archive': str(ZIP), 'fresh_extract': str(DEST), 'started': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'checks': [], 'findings': []}


def check(name, passed, detail=None):
    row = {'check': name, 'pass': bool(passed)}
    if detail is not None:
        row['detail'] = detail
    report['checks'].append(row)
    if not passed:
        report['findings'].append(row)


def save():
    path = ROOT / 'sources/notes' / (P + '-offline-' + args.mode + '-review.json')
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


if args.mode == 'notebooks':
    import subprocess
    def output_html(nb):
        return [[''.join(o.get('data', {}).get('text/html', '')) for o in c.get('outputs', []) if 'text/html' in o.get('data', {})] for c in nb['cells'] if c['cell_type'] == 'code']
    plan = json.loads((DEST / 'sources/notes' / (P + '-notebook-plan.json')).read_text(encoding='utf-8'))
    previous = {item['path']: output_html(json.loads((DEST / item['path']).read_text(encoding='utf-8'))) for item in plan}
    process = subprocess.run([sys.executable, '-u', '-X', 'utf8', str(DEST / '.qa/speech_execute_notebooks.py'), str(DEST)], cwd=DEST, check=False)
    execution = json.loads((DEST / 'sources/notes' / (P + '-notebook-execution.json')).read_text(encoding='utf-8'))
    check('six fresh kernels completed', process.returncode == 0 and execution['status'] == 'PASS')
    check('all code and figures', execution['code_cells'] == execution['executed_cells'] == 70 and execution['inline_png'] == 18 and execution['table_outputs'] == 725)
    for item in execution['notebooks']:
        rel = item['path']
        current = json.loads((DEST / rel).read_text(encoding='utf-8'))
        item['fresh_path'] = str(DEST / rel)
        item['persisted_tables_reproduced'] = output_html(current) == previous[rel]
        check(rel + ': complete table outputs reproduced', item['persisted_tables_reproduced'])
    report['notebooks'] = execution['notebooks']
    report['totals'] = {k: execution[k] for k in ['code_cells', 'executed_cells', 'inline_png', 'table_outputs']}
    report['execution_report'] = str(DEST / 'sources/notes' / (P + '-notebook-execution.json'))

else:
    from playwright.sync_api import sync_playwright
    report.update(viewports=[320, 390, 960], pages=[], option_clicks=0, image_viewers=0, screenshots=[])
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path='C:/Program Files/Google/Chrome/Application/chrome.exe', headless=True, args=['--allow-file-access-from-files'])
        for width in report['viewports']:
            context = browser.new_context(viewport={'width': width, 'height': 900}, device_scale_factor=1)
            page = context.new_page()
            js_errors = []
            page.on('pageerror', lambda e: js_errors.append(str(e)))
            for rel in ['index.html'] + [x + '.html' for x in IDS]:
                key = f'{rel}@{width}'
                page.goto((DEST / rel).as_uri(), wait_until='load', timeout=30000)
                page.evaluate('document.fonts.ready')
                page.evaluate('() => new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r)))')
                page.evaluate('''async()=>{const a=[...document.querySelectorAll('main img')];a.forEach(i=>i.loading='eager');await Promise.all(a.map(i=>i.decode().catch(()=>{})));}''')
                dimensions = page.evaluate('''()=>({viewport:innerWidth,body:document.body.scrollWidth,root:document.documentElement.scrollWidth,badImages:[...document.querySelectorAll('main img')].filter(i=>!i.complete||i.naturalWidth===0).map(i=>i.getAttribute('src')),math:document.querySelectorAll('.katex').length,mathErrors:[...document.querySelectorAll('.katex-error')].map(e=>e.textContent)})''')
                check(key + ': page width', max(dimensions['body'], dimensions['root']) <= width + 1, dimensions)
                check(key + ': all images', not dimensions['badImages'], dimensions['badImages'])
                check(key + ': math parse', not dimensions['mathErrors'], dimensions['mathErrors'])
                overflow = page.evaluate('''()=>[...document.querySelectorAll('main *')].filter(e=>{const s=getComputedStyle(e),r=e.getBoundingClientRect();if(s.display==='none'||s.visibility==='hidden'||!r.width||!r.height)return false;if(e.closest('details:not([open])')&&!e.closest('summary'))return false;if(r.right<=innerWidth+1&&r.left>=-1)return false;for(let p=e.parentElement;p&&p.tagName!=='MAIN';p=p.parentElement){const o=getComputedStyle(p).overflowX;if(o==='auto'||o==='scroll'||o==='hidden')return false;}return true}).map(e=>({tag:e.tagName,id:e.id,class:e.className,text:e.textContent.slice(0,80),left:e.getBoundingClientRect().left,right:e.getBoundingClientRect().right}))''')
                check(key + ': visible element overflow', not overflow, overflow)
                widths = page.evaluate('''()=>[...document.querySelectorAll('.katex-display .katex-html')].map(e=>{let r=document.createRange();r.selectNodeContents(e);const w=r.getBoundingClientRect().width;return {width:w,container:e.closest('.katex-display').clientWidth,text:e.textContent.slice(0,90)}})''')
                check(key + ': formula content width', all(x['width'] <= x['container'] + 1 for x in widths), widths)
                if rel == 'index.html':
                    check(key + ': three lessons', page.locator('.lesson-list article').count() == 3)
                    page.screenshot(path=str(OUT / f'speech-index-{width}.png'), full_page=False)
                    report['screenshots'].append(str(OUT / f'speech-index-{width}.png'))
                else:
                    questions = page.locator('#exercise-data').text_content()
                    questions = json.loads(questions)
                    check(key + ': expected questions', len(questions) == QUESTION_COUNTS[rel[:-5]])
                    for i, q in enumerate(questions):
                        article = page.locator('.exercise').nth(i)
                        for j in range(4):
                            button = article.locator('.quiz-option').nth(j)
                            button.click()
                            feedback = article.locator('.quiz-feedback').text_content()
                            expected = ('答對了。' if j == q['answer'] else '再想一想。') + q['option_explanations'][j]
                            correct_class = 'correct' if j == q['answer'] else 'wrong'
                            good = feedback == expected and correct_class in button.get_attribute('class') and article.locator('[aria-pressed="true"]').count() == 1 and button.get_attribute('aria-pressed') == 'true'
                            check(key + f': question {i+1} choice {j+1}', good, None if good else {'expected': expected, 'actual': feedback})
                            report['option_clicks'] += 1
                        article.locator('summary').click()
                        check(key + f': all explanations {i+1}', article.locator('details[open] p').count() == 4)
                        article.locator('summary').click()
                    images = page.locator('main .figure-trigger')
                    for i in range(images.count()):
                        trigger = images.nth(i)
                        trigger.scroll_into_view_if_needed()
                        before = page.evaluate('scrollY')
                        original = trigger.locator('img').evaluate('(i)=>({src:i.src,alt:i.alt,width:i.naturalWidth})')
                        trigger.click()
                        page.locator('#viewer-image').evaluate('(i)=>i.decode()')
                        opened = page.locator('dialog:modal').count() == 1
                        matches = page.locator('#viewer-image').evaluate('(i)=>({src:i.src,alt:i.alt,width:i.naturalWidth})') == original
                        page.locator('#viewer-size').click()
                        native = page.locator('#viewer-image').evaluate('(i)=>Math.abs(i.getBoundingClientRect().width-i.naturalWidth)<1')
                        page.locator('#viewer-size').click()
                        if i == 0:
                            page.screenshot(path=str(OUT / f'{rel[:-5]}-viewer-{width}.png'))
                            report['screenshots'].append(str(OUT / f'{rel[:-5]}-viewer-{width}.png'))
                        page.locator('#viewer-close').click()
                        restored = trigger.evaluate('(b)=>document.activeElement===b')
                        position = abs(page.evaluate('scrollY') - before) < 3
                        good = opened and matches and native and restored and position
                        check(key + f': image viewer {i+1}', good, None if good else dict(opened=opened,matches=matches,native=native,focus=restored,position=position))
                        report['image_viewers'] += 1
                    first = images.first
                    first.scroll_into_view_if_needed();first.focus();first.press('Enter')
                    check(key + ': keyboard viewer', page.locator('dialog:modal').count() == 1)
                    page.keyboard.press('Escape')
                    check(key + ': escape and focus', page.locator('dialog:modal').count() == 0 and first.evaluate('(b)=>document.activeElement===b'))
                    tables = page.locator('.table-scroll')
                    for i in range(tables.count()):
                        t = tables.nth(i)
                        if t.evaluate('(e)=>e.scrollWidth>e.clientWidth+20'):
                            t.focus();t.press('ArrowRight');page.wait_for_timeout(100)
                            check(key + ': keyboard table scroll', t.evaluate('(e)=>e.scrollLeft>0'))
                            break
                    target = 'follow-along-notebooks'
                    page.locator('#' + target).scroll_into_view_if_needed()
                    path = OUT / f'{rel[:-5]}-content-{width}.png'
                    page.screenshot(path=str(path));report['screenshots'].append(str(path))
                report['pages'].append({'file': rel, 'width': width, 'dimensions': dimensions, 'formulas': len(widths)})
                print(key, 'checked', flush=True)
                save()
            check(f'JavaScript errors @{width}', not js_errors, js_errors)
            context.close()
        for width in report['viewports']:
            context = browser.new_context(viewport={'width':width,'height':900})
            page = context.new_page()
            reader = 'assets/readers/' + P + '-sources.html'
            page.goto((DEST / reader).as_uri(), wait_until='load')
            page.evaluate('document.fonts.ready')
            page.locator('#source-filter').fill('VALL-E')
            filtered = page.evaluate("()=>({visible:[...document.querySelectorAll('.source-group')].filter(g=>!g.hidden).length,hidden:document.querySelectorAll('.source-group[hidden]').length})")
            check('source filter @'+str(width), filtered['visible'] > 0 and filtered['hidden'] > 0, filtered)
            page.locator('#source-filter').fill('')
            page.evaluate("()=>document.querySelectorAll('.source-group').forEach(g=>g.open=true)")
            page.evaluate("""async()=>{const a=[...document.querySelectorAll('main img')];a.forEach(i=>i.loading='eager');await Promise.all(a.map(i=>i.decode().catch(()=>{})));}""")
            state = page.evaluate("""()=>({images:document.querySelectorAll('main img').length,broken:[...document.querySelectorAll('main img')].filter(i=>!i.complete||!i.naturalWidth).map(i=>i.src),width:document.documentElement.scrollWidth})""")
            check('source reader all 790 images @'+str(width),state['images']==790 and not state['broken'] and state['width']<=width+1,state)
            reader_viewers=page.evaluate("""async()=>{
              let failures=[],count=0;
              for(const trigger of document.querySelectorAll('main .figure-trigger')){
                trigger.scrollIntoView({block:'center'});trigger.focus();let before=scrollY;let original=trigger.querySelector('img');trigger.click();let d=document.querySelector('#figure-viewer'),img=document.querySelector('#viewer-image');await img.decode();
                let opened=d.open&&img.src===original.src&&img.alt===original.alt;
                document.querySelector('#viewer-size').click();let native=Math.abs(img.getBoundingClientRect().width-img.naturalWidth)<1;
                document.querySelector('#viewer-size').click();document.querySelector('#viewer-close').click();
                let returned=document.activeElement===trigger&&Math.abs(scrollY-before)<3;
                if(!opened||!native||!returned)failures.push({index:count,opened,native,returned});count++;
              }return {count,failures};
            }""")
            check('source reader all viewers @'+str(width),reader_viewers['count']==790 and not reader_viewers['failures'],reader_viewers)
            report['image_viewers']+=reader_viewers['count']
            # Follow one actual source-to-lesson link and a lesson-to-source link.
            link=page.locator('.source-links a[href*=".html#"]').first
            href=link.get_attribute('href');link.click();page.wait_for_load_state('load')
            check('reader to lesson @'+str(width),page.url.startswith(DEST.as_uri()) and page.url.endswith(href.split('/')[-1]),{'href':href,'url':page.url})
            return_link=page.locator('a[href*="-sources.html#"]').first
            back=return_link.get_attribute('href');return_link.click();page.wait_for_load_state('load')
            check('lesson to original source @'+str(width),'-sources.html#' in page.url and page.evaluate('()=>{let e=document.getElementById(decodeURIComponent(location.hash.slice(1)));return !!e&&e.getBoundingClientRect().height>0}'),{'href':back,'url':page.url})
            page.locator('#video-2').evaluate('(e)=>e.open=true')
            page.locator('#video-2 figure').first.evaluate('(e)=>e.scrollIntoView({block:"start"})')
            page.evaluate('''async()=>{const a=[...document.querySelectorAll('#video-2 img')].slice(0,4);a.forEach(i=>i.loading='eager');await Promise.all(a.map(i=>i.decode()));await new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r)));}''')
            path=OUT/f'speech-source-reader-{width}.png';page.screenshot(path=str(path));report['screenshots'].append(str(path))
            if width==390:
                page.goto((DEST / 'index.html').as_uri(), wait_until='load')
                media=[]
                for i in range(2):
                    v=page.locator('video').nth(i)
                    meta=v.evaluate("""v=>new Promise(resolve=>{v.preload='metadata';v.addEventListener('loadedmetadata',()=>resolve({duration:v.duration,videoWidth:v.videoWidth,videoHeight:v.videoHeight}),{once:true});v.addEventListener('error',()=>resolve({error:v.error?.message}),{once:true});v.load();})""")
                    media.append(meta);check('local MP4 metadata '+str(i),'error'not in meta and meta['duration']>0 and meta['videoWidth']>0,meta)
                report['video_metadata']=media
            context.close()
        browser.close()

report['status'] = 'PASS' if not report['findings'] else 'FINDINGS'
report['finished'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
save()
print(json.dumps({'status':report['status'],'mode':args.mode,'checks':len(report['checks']),'findings':report['findings'],'fresh_extract':str(DEST)},ensure_ascii=False),flush=True)
if report['findings']:
    raise SystemExit(1)
