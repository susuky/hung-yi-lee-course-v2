from pathlib import Path
import argparse,datetime,json,sys,tempfile,zipfile,subprocess
sys.path.insert(0,'C:/Users/hpisj/mambaforge/Lib/site-packages')

ap=argparse.ArgumentParser();ap.add_argument('root');ap.add_argument('--mode',choices=['ui','notebooks'],required=True);args=ap.parse_args()
ROOT=Path(args.root).resolve();P='20261123-codeswitch-complete-full'
IDS=['code-switching-language-model-monolingual-2020'];COUNTS=[40]
LAB='assets/labs/unpaired_codeswitch_2020';ZIP=ROOT/LAB/'codeswitch-complete.zip'
DEST=Path(tempfile.mkdtemp(prefix='codeswitch-'+args.mode+'-',dir=ROOT/'.qa'))
with zipfile.ZipFile(ZIP)as z:z.extractall(DEST)
expected_source_images=json.loads((ROOT/'sources/notes'/f'{P}-assembly.json').read_text(encoding='utf-8'))['reader_images']
OUT=ROOT/'.qa/codeswitch-offline-ui';OUT.mkdir(exist_ok=True)
report={'status':'RUNNING','mode':args.mode,'fresh_extract':str(DEST),'archive':str(ZIP),'checks':[],'findings':[],'screenshots':[]}
def check(name,passed,detail=None):
    row={'name':name,'pass':bool(passed)}
    if detail is not None:row['detail']=detail
    report['checks'].append(row)
    if not passed:report['findings'].append(row)
def save():
    (ROOT/'sources/notes'/f'{P}-offline-{args.mode}-review.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

def compare_values(expected,actual):
    import math
    result={'numeric_values':0,'labels':0,'relative_tolerance':1e-10,'absolute_tolerance':1e-10,'differences':[]}
    def walk(a,b,path):
        if isinstance(a,dict):
            if not isinstance(b,dict)or set(a)!=set(b):result['differences'].append(path+' keys');return
            for k in a:walk(a[k],b[k],path+'.'+k)
        elif isinstance(a,list):
            if not isinstance(b,list)or len(a)!=len(b):result['differences'].append(path+' length');return
            for i,(x,y)in enumerate(zip(a,b)):walk(x,y,path+'['+str(i)+']')
        elif isinstance(a,(int,float))and not isinstance(a,bool):
            result['numeric_values']+=1
            if not isinstance(b,(int,float))or not math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-10):result['differences'].append(path)
        else:
            result['labels']+=1
            if a!=b:result['differences'].append(path)
    walk(expected,actual,'result');return result

if args.mode=='notebooks':
    def html_output(nb):return [[''.join(o.get('data',{}).get('text/html','')) for o in c.get('outputs',[]) if 'text/html' in o.get('data',{})] for c in nb['cells'] if c['cell_type']=='code']
    nbs=['notebooks/'+IDS[0]+('-custom'if v=='custom'else'')+'.ipynb'for v in ['default','custom']]
    before={rel:html_output(json.loads((DEST/rel).read_text(encoding='utf-8')))for rel in nbs}
    path=str(DEST/'execute_codeswitch_notebooks.py')
    child="import sys,runpy;sys.path.insert(0,'C:/Users/hpisj/mambaforge/Lib/site-packages');sys.path.insert(0,"+repr(str(DEST))+");sys.argv=["+repr(path)+","+repr(str(DEST))+"];runpy.run_path("+repr(path)+",run_name='__main__')"
    result=subprocess.run([sys.executable,'-u','-S','-X','utf8','-c',child],cwd=DEST,check=False)
    execution=json.loads((DEST/'sources/notes'/f'{P}-notebook-execution.json').read_text(encoding='utf-8'))
    check('two fresh kernels',result.returncode==0 and execution['status']=='PASS' and len(execution['notebooks'])==2)
    for rel in nbs:check(rel+' complete table outputs',html_output(json.loads((DEST/rel).read_text(encoding='utf-8')))==before[rel])
    all_runs=execution['notebooks'];totals={k:sum(r[k]for r in all_runs)for k in ['code_cells','inline_png','html_blocks','html_tables','numeric_output_values_compared','labels_compared']}
    check('two kernels and all code outputs',len(all_runs)==2 and totals['code_cells']==20 and totals['inline_png']==8 and totals['html_blocks']==14 and totals['html_tables']==748 and totals['numeric_output_values_compared']==56680 and totals['labels_compared']==3698 and all(not r['errors']for r in all_runs),totals)
    report.update(totals=totals,runs=all_runs)

else:
    from playwright.sync_api import sync_playwright
    report.update(viewports=[320,390,960],option_clicks=0,image_viewers=0,pages=[])
    with sync_playwright()as p:
        browser=p.chromium.launch(executable_path='C:/Program Files/Google/Chrome/Application/chrome.exe',headless=True,args=['--allow-file-access-from-files'])
        for width in report['viewports']:
            context=browser.new_context(viewport={'width':width,'height':900});page=context.new_page();errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
            for rel in ['index.html']+[x+'.html'for x in IDS]:
                key=rel+'@'+str(width);page.goto((DEST/rel).as_uri(),wait_until='load',timeout=60000);page.evaluate('document.fonts.ready')
                page.evaluate("""async()=>{const all=[...document.querySelectorAll('main img')];all.forEach(i=>i.loading='eager');await Promise.all(all.map(i=>i.decode().catch(()=>{})));await new Promise(r=>requestAnimationFrame(r));}""")
                state=page.evaluate("""()=>({width:Math.max(document.body.scrollWidth,document.documentElement.scrollWidth),images:document.querySelectorAll('main img').length,broken:[...document.querySelectorAll('main img')].filter(i=>!i.complete||!i.naturalWidth).map(i=>i.src),mathErrors:[...document.querySelectorAll('.katex-error')].map(i=>i.textContent),audioWidths:[...document.querySelectorAll('audio')].map(e=>({width:e.getBoundingClientRect().width,parent:e.parentElement.clientWidth}))})""")
                check(key+' width',state['width']<=width+1,state);check(key+' images',not state['broken']);check(key+' formulas parse',not state['mathErrors']);check(key+' audio fits',all(a['width']<=a['parent']+1 for a in state['audioWidths']))
                if rel=='index.html':
                    check(key+' one lesson',page.locator('.lesson-list article').count()==1)
                    shot=OUT/f'index-{width}.png';page.screenshot(path=str(shot));report['screenshots'].append(str(shot))
                    if width==390:
                        metadata=page.locator('video').evaluate_all("""async videos=>await Promise.all(videos.map(v=>new Promise(resolve=>{v.preload='metadata';v.onloadedmetadata=()=>resolve({duration:v.duration,width:v.videoWidth,height:v.videoHeight});v.onerror=()=>resolve({error:v.error?.message});v.load()})))""")
                        check('complete local video',len(metadata)==1 and all(z.get('duration',0)>0 and z.get('width',0)>0 for z in metadata),metadata)
                else:
                    idx=IDS.index(rel[:-5]);questions=json.loads(page.locator('#exercise-data').text_content());check(key+' MC count',len(questions)==COUNTS[idx])
                    options=page.evaluate("""all=>{let q=JSON.parse(document.querySelector('#exercise-data').textContent),fail=[],count=0;const chosen=all?q.map((_,i)=>i):[0,q.length-1];for(const i of chosen){let a=document.querySelectorAll('.exercise')[i];for(let j=0;j<4;j++){let b=a.querySelectorAll('.quiz-option')[j];b.click();let f=a.querySelector('.quiz-feedback'),expected=(j===q[i].answer?'答對了。':'再想一想。')+q[i].option_explanations[j];if(f.textContent!==expected||f.hidden||!b.classList.contains(j===q[i].answer?'correct':'wrong')||a.querySelectorAll('[aria-pressed="true"]').length!==1)fail.push({i,j});count++}}return{count,fail}}""",width==390)
                    check(key+' option feedback',not options['fail'],options);report['option_clicks']+=options['count']
                    viewers=page.evaluate("""async all=>{let ts=[...document.querySelectorAll('main .figure-trigger')];if(!all)ts=[ts[0],ts.at(-1)];let fail=[],count=0;for(const t of ts){t.scrollIntoView({block:'center'});t.focus();const before=scrollY,original=t.querySelector('img');t.click();const d=document.querySelector('#figure-viewer'),im=document.querySelector('#viewer-image');await im.decode();let opened=d.open&&im.src===original.src&&im.alt===original.alt;document.querySelector('#viewer-size').click();let native=Math.abs(im.getBoundingClientRect().width-im.naturalWidth)<1;document.querySelector('#viewer-size').click();document.querySelector('#viewer-close').click();let returned=document.activeElement===t&&Math.abs(scrollY-before)<3;if(!opened||!native||!returned)fail.push({count,opened,native,returned});count++}return{count,fail}}""",width==390)
                    check(key+' image viewers',not viewers['fail'],viewers);report['image_viewers']+=viewers['count']
                    first=page.locator('main .figure-trigger').first;first.scroll_into_view_if_needed();first.focus();first.press('Enter');check(key+' keyboard opens image',page.locator('dialog:modal').count()==1)
                    shot=OUT/f'{rel[:-5]}-viewer-{width}.png';page.screenshot(path=str(shot));report['screenshots'].append(str(shot));page.keyboard.press('Escape');check(key+' escape focus',first.evaluate('(e)=>document.activeElement===e'))
                    wide=page.locator('.table-scroll').all()
                    for t in wide:
                        if t.evaluate('(e)=>e.scrollWidth>e.clientWidth+20'):
                            t.evaluate('(e)=>{for(let p=e;p;p=p.parentElement)if(p.tagName==="DETAILS")p.open=true}');t.focus();t.press('ArrowRight');page.wait_for_timeout(100);check(key+' keyboard table scroll',t.evaluate('(e)=>e.scrollLeft>0'));break
                    page.locator('#recompute-lab').scroll_into_view_if_needed();shot=OUT/f'{rel[:-5]}-content-{width}.png';page.screenshot(path=str(shot));report['screenshots'].append(str(shot))
                report['pages'].append({'page':rel,'width':width,'state':state});print(key,'checked',flush=True);save()
            reader='assets/readers/'+P+'-sources.html';page.goto((DEST/reader).as_uri(),wait_until='load');page.evaluate('document.fonts.ready');page.locator('#source-filter').fill('MUSE')
            check('source filter '+str(width),page.locator('.source-group[hidden]').count()>0 and page.locator('.source-group:not([hidden])').count()>0)
            page.locator('#source-filter').fill('');page.evaluate("()=>document.querySelectorAll('.source-group').forEach(g=>g.open=true)")
            state=page.evaluate("""async()=>{const a=[...document.querySelectorAll('main img')];a.forEach(i=>i.loading='eager');await Promise.all(a.map(i=>i.decode().catch(()=>{})));return{count:a.length,bad:a.filter(i=>!i.naturalWidth).map(i=>i.src),width:document.documentElement.scrollWidth,notes:document.querySelectorAll('.speaker-notes').length}}""")
            check('all source images '+str(width),state['count']==expected_source_images and not state['bad']and state['width']<=width+1,state)
            for sid in ['uc2020-codeswitch-video','uc2020-codeswitch-icassp-v1','uc2020-codeswitch-icassp-v2']:
                t=page.locator('#'+sid+' .figure-trigger').first;t.scroll_into_view_if_needed();t.click();page.locator('#viewer-image').evaluate('(i)=>i.decode()');page.locator('#viewer-size').click();check(sid+' source native '+str(width),page.locator('#viewer-image').evaluate('(i)=>Math.abs(i.getBoundingClientRect().width-i.naturalWidth)<1'));page.locator('#viewer-close').click();report['image_viewers']+=1
            link=page.locator('.source-links a').first;link.click();page.wait_for_load_state('load');check('source to lesson '+str(width),IDS[0]+'.html#'in page.url)
            back=page.locator('a[href*="-sources.html#"]').first;back.click();page.wait_for_load_state('load');check('lesson to source '+str(width),page.evaluate('()=>{const e=document.getElementById(decodeURIComponent(location.hash.slice(1)));return !!e&&e.getBoundingClientRect().height>0}'))
            page.locator('#uc2020-codeswitch-icassp-v1').evaluate('(e)=>e.open=true');page.locator('#uc2020-codeswitch-icassp-v1-page-3').scroll_into_view_if_needed();page.locator('#uc2020-codeswitch-icassp-v1 img').evaluate_all("async a=>{a.forEach(i=>i.loading='eager');await Promise.all(a.map(i=>i.decode()))}");shot=OUT/f'source-reader-{width}.png';page.screenshot(path=str(shot));report['screenshots'].append(str(shot))
            check('JavaScript errors '+str(width),not errors,errors);context.close();save()
        browser.close()
report['status']='PASS'if not report['findings']else'FINDINGS';report['finished']=datetime.datetime.now(datetime.timezone.utc).isoformat();save()
print(json.dumps({'status':report['status'],'checks':len(report['checks']),'findings':report['findings'],'fresh_extract':str(DEST)},ensure_ascii=False),flush=True)
if report['findings']:raise SystemExit(1)

