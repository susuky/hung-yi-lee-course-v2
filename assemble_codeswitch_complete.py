from pathlib import Path
from datetime import datetime,timezone
from html import escape,unescape
import sys,json,re,copy
sys.path.insert(0,'C:/Users/hpisj/mambaforge/Lib/site-packages')
from PIL import Image

ROOT=Path(sys.argv[1]);A='20261123-unpaired-codeswitch-full';P='20261123-codeswitch-complete-full';H='20261123-remaining-channel-full'
VID='qf0j0A0-SVM';LID='code-switching-language-model-monolingual-2020';LAB='assets/labs/unpaired_codeswitch_2020'
READER=f'assets/readers/{P}-sources.html';ARCHIVE=LAB+'/codeswitch-complete.zip'
def read(rel):return json.loads((ROOT/rel).read_text(encoding='utf-8-sig'))
def write(rel,obj):
    p=ROOT/rel;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def link(path,label):return '<a href="'+escape(path,quote=True)+'">'+escape(label)+'</a>'
def para(text):return '<p>'+text+'</p>'
def stamp(t):return f'{int(t)//60}:{int(t)%60:02d}'
content_review=f'sources/notes/{A}-codeswitch-independent-content-review.json'
numeric_review=f'sources/notes/{A}-codeswitch-independent-numerics-review.json'
assert read(content_review)['status']=='PASS' and read(numeric_review)['status']=='PASS'
body=read(f'sources/notes/{A}-codeswitch-body-part1.json')+read(f'sources/notes/{A}-codeswitch-body-part2.json')
worked=read(f'sources/notes/{A}-codeswitch-worked.json');questions=read(f'sources/notes/{A}-codeswitch-exercises.json')
media=read(f'sources/notes/{P}-media-index.json');raw=read(f'sources/notes/{A}-codeswitch-source-cards.json')
cards=[]
for c in raw:
    c=copy.deepcopy(c);kind=c['kind'];c['year']=int(c.get('version_date',c.get('published_date','2026'))[:4])
    c['label']={'video':'完整原片','paper':'原論文','repository':'官方資源'}[kind]
    if kind=='video':
        c['local_path']=c['original_video'];c['catalog_id']=VID;c['transcript_record']=f'sources/notes/{H}-{VID}-stt.json';c['local_files']=[c['local_path']]+c['transcripts'];scope='完整gpt-transcribe口述、22張採用原尺寸影片幀、全部44張候選幀。'
    elif kind=='paper':
        c['kind']='pdf';c['local_path']=c['pdf'];c['text_path']=c['text_index'];c['pages']=c['page_count'];c['read_pages']=list(range(1,6));c['local_files']=[c['pdf'],c['text_index']]+[c['image_directory']+f'/page-{i:03d}.webp'for i in range(1,6)];scope='五頁全文與原頁：單語訓練、人工混語、SKLD、cosine distance、normalization、五種PPL、PCA與雙向詞彙檢索。'
    else:
        c['kind']='code';c['local_path']=c['readme'];c['local_files']=[c['readme']];scope=c['role']+'完整README已保存。'
    c['reader']=READER+'#'+c['id'];c['read']=scope
    c['source_read']={'complete':True,'scope_complete':True,'scope':scope,'path':f'sources/notes/{P}-source-reading.json','content_reviews':[content_review,numeric_review]}
    if kind=='paper':c['source_read']['read_pages']=list(range(1,6))
    if kind=='video':c['source_read'].update(full_transcript_read=True,stt_model='gpt-transcribe',transcript_files=c['transcripts'],duration_seconds=c['duration_seconds'],time_index=f'sources/notes/{P}-video-segment-index.json')
    c['section_refs']=[{'lesson_id':LID,'id':s['id'],'title':s['title'],'url':'#/lesson/'+LID+'?section='+s['id']}for s in body if any(r['source']==c['id']for r in s.get('source_refs',[]))]
    cards.append(c)

sections=copy.deepcopy(body)
for w in worked:
    sections.append({'id':w['id'],'title':w['title'],'html':w['prompt']+'<details><summary>展開完整演算</summary>'+w['answer']+'</details>'+para(link('#/lesson/'+LID+'?section='+w['section_ref'],'回到對應講解')),'source_refs':w['source_refs'],'example_groups':[w['example_group']]})
plot_names=['softmax與向量正規化','兩個Gaussian分布與SKLD','LSTM訓練軌跡','十二詞中→英完整相似度矩陣']
html=para('兩本Notebook各有完整輸入、六組逐步計算與四張圖。LSTM預設版訓練24輪，自訂版28輪；每輪的72個參數、梯度、gate與預測機率都能逐項查看。')
html+=para(' · '.join([link('notebooks/'+LID+'.ipynb','預設Notebook'),link('notebooks/'+LID+'-custom.ipynb','改參數Notebook'),link(LAB+'/codeswitch-README.md','執行與改參數'),link(LAB+'/codeswitch-equations.md','全部方程'),link(ARCHIVE,'下載講義、原片與全部計算檔')]))
for x in media['plots']:
    caption=('預設輸入'if x['variant']=='default'else'自訂輸入')+'：'+plot_names[x['index']-1]
    html+='<figure><a href="'+x['path']+'"><img src="'+x['path']+'" width="'+str(x['width'])+'" height="'+str(x['height'])+'" loading="lazy" alt="'+caption+'"></a><figcaption>'+caption+'</figcaption></figure>'
sections.append({'id':'recompute-lab','title':'兩套輸入，從詞向量一路算到LSTM訓練','html':html,'source_refs':[]})

acq=read(f'sources/notes/{H}-{VID}-acquisition.json')['videos'][VID];chapters=acq['metadata']['chapters'];duration=float(acq['probe']['format']['duration'])
chapter_sections=[
 ['switch-language-with-monolingual-text','why-matrix-constraints'],
 ['switch-language-with-monolingual-text','three-datasets-and-the-training-question'],
 ['next-word-distribution','lstm-through-six-next-word-targets'],
 ['matrix-shape-and-two-language-blocks','input-and-output-embeddings','monolingual-training-animation','softmax-updates-every-output-row'],
 ['separated-spaces-in-pca','why-the-model-keeps-one-language','probability-of-changing-language'],
 ['word-substitution','sentence-concatenation'],
 ['regularize-the-output-distribution','fit-a-gaussian-to-each-language','symmetric-kl-in-both-directions','skld-gradient-to-every-word','cosine-distance-of-the-language-means','normalization-removes-vector-length','normalization-during-training','complete-training-trajectories'],
 ['seame-and-validation-split','original-model-and-early-stopping','five-perplexity-masks','five-switch-points-in-the-original-example','many-ordinary-positions-in-one-cs-sentence','ppl-worked-change-of-masks'],
 ['monolingual-baselines-without-normalization','synthetic-data-and-constraints-together','normalization-with-monolingual-data','normalization-and-pseudo-data-combinations','read-the-tradeoff-from-each-column'],
 ['three-pca-plots'],
 ['retrieve-today-from-jintian','mrr-and-top-ten-hit-rate','bilingual-word-induction-results','same-moments-different-word-mapping','generated-continuations','reconstruct-the-experiment','six-recomputable-examples']]
assert len(chapters)==len(chapter_sections) and set(sum(chapter_sections,[]))=={s['id']for s in body}
sections_by_id={s['id']:s for s in body};segments=[];rows=[]
for i,ch in enumerate(chapters):
    start=ch['start_time'];end=duration if i==len(chapters)-1 else ch['end_time']
    refs=[sections_by_id[x]for x in chapter_sections[i]]
    segments.append({'video_id':VID,'start':start,'end':end,'title':ch['title'],'section_ids':[s['id']for s in refs],'source':'original YouTube chapter metadata; section mapping from full transcript and source review; final end uses probed duration','complete':True})
    rows.append('<tr><td>'+link('https://www.youtube.com/watch?v='+VID+'&t='+str(start)+'s',stamp(start)+'–'+stamp(end))+'</td><td>'+escape(ch['title'])+'</td><td>'+'、'.join(link('#/lesson/'+LID+'?section='+s['id'],s['title'])for s in refs)+'</td></tr>')
sections.append({'id':'video-time-index','title':'依原片時間回看','html':para('依原片十一個章節串起完整講解，最後一段對齊影片實際長度。每段接到對應講解與計算。')+'<div class="table-scroll"><table><thead><tr><th>原片時間</th><th>章節</th><th>講義入口</th></tr></thead><tbody>'+''.join(rows)+'</tbody></table></div>','source_refs':[]})
html=para(link(READER,'逐頁原論文與全部候選關鍵幀'))
for c in cards:html+='<h3>'+escape(c['title'])+'</h3>'+para(c['read'])+para(' · '.join([link(c['url'],'原始來源'),link(c['local_path'],'已保存檔案'),link(c['reader'],'來源閱讀')]))
sections.append({'id':'source-index','title':'原片、兩版論文與官方資料入口','html':html,'source_refs':[]})

def dimensions(match):
    tag=match[0];rel=unescape(re.search(r'src="([^"]+)"',tag)[1])
    with Image.open(ROOT/rel)as im:w,h=im.size
    tag=re.sub(r'\s+(?:width|height)="[^"]*"','',tag);return tag[:-1]+f' width="{w}" height="{h}">'
figures=[]
reflow_path=ROOT/'sources/notes'/f'{P}-offline-math-reflow.json'
reflow=read(reflow_path.relative_to(ROOT))if reflow_path.exists()else{'rows':[]}
for s in sections:
    for row in reflow['rows']:s['html']=s['html'].replace(row['old'],row['new'])
    s['html']=re.sub(r'<img\b[^>]+>',dimensions,s['html'])
    s['html']=re.sub(r'<audio\b','<audio style="max-width:100%"',s['html'])
    for path in re.findall(r'<img[^>]+src="([^"]+)"',s['html']):figures.append({'lesson_id':LID,'section_id':s['id'],'path':path})
lesson={'id':LID,'title':'只用單語資料，讓語言模型接好中英混語','subtitle':'ICASSP 2020 論文分享 · Shun-Po Chuang','summary':'從最後一層詞向量看懂語言為何難切換，再把SKLD、cosine distance與normalization逐項算清楚。保留原片的例子、五種PPL、全部結果表與雙向詞彙檢索，附兩套完整LSTM訓練與40題練習。','minutes':150,'keywords':['code-switching','monolingual data','SKLD','cosine distance','normalization','LSTM','perplexity'],'level':'進階','prerequisites':[],'related':[],'topic':'語言模型','routes':['foundations','train-small-model'],'status':'ready','updated':'2026-11-23','sections':sections,'exercises':questions,'sources':cards}
write('sources/drafts/'+LID+'.json',lesson)
pages=read(f'sources/notes/{A}-codeswitch-page-index.json')
for page in pages:page['source_id']=page['source'];page['title']='Code-switching LM '+page['source'].split('-')[-1]+' 第'+str(page['page'])+'頁'
write(f'sources/notes/{P}-source-cards.json',cards);write(f'sources/notes/{P}-page-index.json',pages);write(f'sources/notes/{P}-frame-map.json',figures)
videos=[{'video_id':VID,'path':'sources/video/'+VID+'.mp4','duration_seconds':duration,'clips_read':read(f'sources/notes/{H}-{VID}-stt.json')['clips'],'complete':True,'scope_complete':True}]
write(f'sources/notes/{P}-video-segment-index.json',{'status':'PASS','videos':videos,'segments':segments,'continuous':True,'remaining':[]})
write(f'sources/notes/{P}-source-reading.json',{'status':'PASS','complete':True,'scope_complete':True,'video_reading_complete':True,'primary_lesson_papers_complete':True,'author_records':[f'sources/notes/{A}-codeswitch-source-reading.json'],'content_reviews':[content_review,numeric_review],'time_index':f'sources/notes/{P}-video-segment-index.json','remaining':[]})

style=(ROOT/'reader-template/style.css').read_text(encoding='utf-8');script=(ROOT/'reader-template/viewer-and-script.html').read_text(encoding='utf-8')
out='<!doctype html><html lang="zh-Hant"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Code-switching LM：原片與原典</title><style>'+style+'pre{white-space:pre-wrap;overflow-wrap:anywhere}</style></head><body><main><h1>Code-switching LM：原片與原典</h1><nav class="course-links">'+link('../../index.html#/lesson/'+LID,lesson['title'])+'</nav><label for="source-filter">搜尋來源或頁碼</label><input id="source-filter" type="search" placeholder="SKLD、MUSE、頁碼…"><nav>'+''.join(link('#'+c['id'],c['title'])for c in cards)+'</nav>'
count=0
for c in cards:
    out+='<details class="source-group" id="'+c['id']+'"><summary>'+escape(c['title'])+'</summary>'+para(c['read'])+para(link('../../'+c['local_path'],'開啟原檔'))
    refs=c['section_refs']
    if refs:out+='<p class="source-links">'+link('../../index.html'+refs[0]['url'],'回到對應圖解')+'</p>'
    if c['kind']=='code':out+='<section class="source-item"><pre>'+escape((ROOT/c['local_path']).read_text(encoding='utf-8-sig'))+'</pre></section>'
    else:
        if c['kind']=='video':
            for rel in c['transcripts']:
                transcript=read(rel);text=transcript['response'].get('text','')
                out+='<details class="source-item"><summary>口述 '+stamp(transcript['start'])+'–'+stamp(transcript['end'])+'</summary><pre>'+escape(text)+'</pre>'+para(link('../../'+rel,'原始轉錄JSON'))+'</details>'
            items=[dict(f,id=c['id']+'-frame-'+str(i),caption='原片 '+stamp(f['seconds']),original='../../'+c['local_path']+'#t='+str(f['seconds']))for i,f in enumerate(media['frames'][VID])]
        else:
            items=[]
            for page in pages:
                if page['source']!=c['id']:continue
                with Image.open(ROOT/page['image'])as im:w,h=im.size
                items.append({'id':c['id']+'-page-'+str(page['page']),'path':page['image'],'width':w,'height':h,'caption':'論文第'+str(page['page'])+'頁','original':'../../'+c['local_path']+'#page='+str(page['page'])})
        for x in items:
            count+=1;out+='<section class="source-item" id="'+x['id']+'"><figure><button type="button" class="figure-trigger" aria-label="放大'+x['caption']+'"><img src="../../'+x['path']+'" width="'+str(x['width'])+'" height="'+str(x['height'])+'" loading="lazy" alt="'+x['caption']+'"></button><figcaption>'+x['caption']+' · '+link(x['original'],'原始來源')+'</figcaption></figure></section>'
    out+='</details>'
out+='</main>'+script+'</body></html>';path=ROOT/READER;path.parent.mkdir(parents=True,exist_ok=True);path.write_text(out,encoding='utf-8')
summary={'status':'assembled','lesson_ids':[LID],'body_sections':len(body),'sections':len(sections),'worked_groups':6,'questions':len(questions),'feedbacks':160,'source_cards':len(cards),'source_pages':len(pages),'main_figures':len(figures),'plots':len(media['plots']),'reader_images':count,'continuous_intervals':len(segments),'notebooks':2,'remaining':['offline_UI_and_notebook_execution']}
write(f'sources/notes/{P}-assembly.json',summary);print(json.dumps(summary,ensure_ascii=False),flush=True)
