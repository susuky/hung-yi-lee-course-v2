from __future__ import annotations
import json
import sys
from pathlib import Path
from urllib.parse import quote
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'.qa/deps'))
from playwright.sync_api import sync_playwright,expect
URL=(ROOT/'index.html').as_uri()
EXPECTED={
'local-llm':['attention-basics','transformer-generation','kv-cache','flash-attention','position-encoding','long-context','latent-attention','cache-strategies','compression'],
'coding-agent':['agent-tool-loop','context-selection','context-memory','harness-feedback','evaluation-agent','agent-collaboration','self-correction','self-improving-experience','self-improving-training','agent-research'],
'train-small-model':['self-supervised','pretrain-alignment','finetuning-forgetting','model-editing','model-merging','reinforcement-basics','reasoning-scaling','reasoning-training','compression'],
'foundations':['ml-problem','training-diagnosis','generalization-validation','gradient-optimization','backpropagation','regularization-dropout','cnn','self-supervised','attention-basics','transformer-generation'],
'generation':['autoencoder-anomaly','diffusion-basics','generation-control','flow-matching'],
'speech':['speech-representation','speech-generation']}
def link(identifier,route):
    return f'#/lesson/{identifier}?route={route}'
def run():
    report={'ok':False,'routes':{},'checks':[],'javascript_errors':[]}
    with sync_playwright() as p:
        browser=p.chromium.launch(executable_path='C:/Program Files/Google/Chrome/Application/chrome.exe',headless=True)
        context=browser.new_context(viewport={'width':1536,'height':1024},reduced_motion='reduce')
        page=context.new_page()
        page.on('pageerror',lambda error:report['javascript_errors'].append(str(error)))
        page.goto(URL)
        titles=page.evaluate('Object.fromEntries(window.LESSONS.map(x=>[x.id,x.title]))')
        expect(page.locator('.home-stats')).to_contain_text('支影片來源')
        for route,ids in EXPECTED.items():
            count=page.locator(f'.home-columns a[href="#/route/{route}"] .list-count').inner_text()
            assert count.startswith(str(len(ids))+' 篇'),(route,count)
        report['checks'].append('Homepage route counts: 9 / 10 / 9 / 10 / 4 / 2')
        for route,ids in EXPECTED.items():
            page.goto(URL+'#/route/'+route)
            actual=page.locator('.lesson-list > li > a').evaluate_all('(anchors)=>anchors.map(a=>a.getAttribute("href"))')
            assert actual==[link(x,route) for x in ids],(route,actual)
            page.locator('.lesson-list > li > a').first.click()
            expect(page.locator('#main h1')).to_have_text(titles[ids[0]])
            expect(page.locator('.lesson-pager a.next')).to_have_attribute('href',link(ids[1],route))
            assert page.locator('.lesson-pager a:not(.next)').count()==0
            expect(page.locator(f'#breadcrumbs a[href="#/route/{route}"]')).to_be_visible()
            expect(page.locator('.reader-end > a')).to_have_attribute('href','#/route/'+route)

            contents=page.locator('.toc [data-scroll]').first
            section=contents.get_attribute('data-scroll')
            contents.click()
            assert page.evaluate('location.hash')==link(ids[0],route)+'&section='+section
            page.reload()
            expect(page.locator('#main h1')).to_have_text(titles[ids[0]])
            expect(page.locator(f'#breadcrumbs a[href="#/route/{route}"]')).to_be_visible()
            expect(page.locator('.lesson-pager a.next')).to_have_attribute('href',link(ids[1],route))

            page.goto(URL+link(ids[-1],route))
            expect(page.locator('#main h1')).to_have_text(titles[ids[-1]])
            expect(page.locator('.lesson-pager a:not(.next)')).to_have_attribute('href',link(ids[-2],route))
            assert page.locator('.lesson-pager a.next').count()==0

            middle=len(ids)//2
            page.goto(URL+link(ids[middle],route))
            expect(page.locator('#main h1')).to_have_text(titles[ids[middle]])
            expect(page.locator('.lesson-pager a:not(.next)')).to_have_attribute('href',link(ids[middle-1],route))
            if middle+1<len(ids):
                expect(page.locator('.lesson-pager a.next')).to_have_attribute('href',link(ids[middle+1],route))
            report['routes'][route]={'count':len(ids),'order':ids,'first_last_middle_pager':True,'section_and_reload_context':True}
        report['checks'].append('All six routes use the exact requested order and retain context in pagers, breadcrumbs, section links and reload')

        page.goto(URL+link('autoencoder-anomaly','generation'))
        page.locator('.lesson-pager a.next').click()
        expect(page.locator('#main h1')).to_have_text(titles['diffusion-basics'])
        assert page.evaluate('location.hash')==link('diffusion-basics','generation')
        page.locator('.lesson-pager a:not(.next)').click()
        expect(page.locator('#main h1')).to_have_text(titles['autoencoder-anomaly'])
        assert page.evaluate('location.hash')==link('autoencoder-anomaly','generation')
        page.goto(URL+'#/')
        expect(page.locator('.continue-row a').first).to_have_attribute('href',link('autoencoder-anomaly','generation'))
        page.locator('.continue-row a').first.click()
        expect(page.locator(f'#breadcrumbs a[href="#/route/generation"]')).to_be_visible()
        report['checks'].append('Actual next/previous crosses topic boundaries within generation; homepage resume preserves the route')

        page.goto(URL+'#/topic/'+quote('推論與架構'))
        assert page.locator('.lesson-list > li').count()==8
        actual=page.locator('.lesson-list > li > a').evaluate_all('(anchors)=>anchors.map(a=>a.getAttribute("href"))')
        assert all('?route=' not in url for url in actual)
        page.goto(URL+'#/lesson/kv-cache?route=speech')
        expect(page.locator('.reader-end > a')).to_have_text('回到主題')
        expect(page.locator('.lesson-pager a.next')).to_have_attribute('href','#/lesson/flash-attention')
        report['checks'].append('Topic browsing stays independent; an inapplicable route falls back to topic navigation')

        page.set_viewport_size({'width':390,'height':844})
        page.goto(URL+link('context-selection','coding-agent'))
        expect(page.locator('#breadcrumbs a[href="#/route/coding-agent"]')).to_be_visible()
        dimensions=page.evaluate('({width:innerWidth,scroll:document.documentElement.scrollWidth})')
        assert dimensions['scroll']<=391,dimensions
        toc=page.locator('.mobile-toc');toc.locator('summary').click();toc.locator('[data-scroll="exercises"]').click()
        assert page.evaluate('location.hash')==link('context-selection','coding-agent')+'&section=exercises'
        expect(page.locator('#section-exercises h2')).to_be_in_viewport()
        report['checks'].append('390px route breadcrumb fits; mobile contents preserves route when jumping')

        for width,height,route,filename in [
            (1536,1024,'#/','ui-home-desktop.png'),
            (390,844,'#/','ui-home-mobile.png'),
            (1536,1024,link('attention-basics','local-llm'),'ui-reader-desktop.png'),
            (390,844,link('kv-cache','local-llm'),'ui-reader-mobile.png')]:
            clean=browser.new_context(viewport={'width':width,'height':height},device_scale_factor=1,reduced_motion='reduce')
            shot=clean.new_page();shot.goto(URL+route);shot.wait_for_selector('#main h1');shot.wait_for_timeout(180)
            if route=='#/':assert shot.locator('.continue-row').count()==0
            shot.screenshot(path=str(ROOT/'.qa'/filename));clean.close()
        report['checks'].append('Final homepage and reader screenshots refreshed from clean contexts')
        assert not report['javascript_errors'],report['javascript_errors']
        context.close();browser.close()
    report['ok']=True
    (ROOT/'.qa/navigation-verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2))
if __name__=='__main__':
    run()
