from mockingjay_common import *
from html.parser import HTMLParser
import copy,re

NOTES=ROOT/'sources/notes'
B='20261123-remaining-channel-full'
LAB='assets/labs/conference_asr_separation_2020'
DATA=LAB+'/mockingjay'
READING=f'sources/notes/{P}-mockingjay-source-reading.json'
DURATION=900.005442
body=json.loads((NOTES/f'{P}-mockingjay-body.json').read_text())
worked=json.loads((NOTES/f'{P}-mockingjay-worked-problems.json').read_text())
quiz=json.loads((NOTES/f'{P}-mockingjay-exercises.json').read_text())
byid={s['id']:s for s in body}
def route(sid):return '#/lesson/'+LID+'?section='+sid
def refs(ids):return [{'lesson_id':LID,'id':sid,'title':byid[sid]['title'] if sid in byid else '完整原片、論文與作者程式','url':route(sid)} for sid in ids]
def backlinks(rr):return ' · '.join('<a href="../../index.html'+escape(x['url'],quote=True)+'">'+escape(x['title'])+'</a>' for x in rr)

# The original player chapters preserve the exact chapter boundaries.
acq=json.loads((NOTES/f'{B}-{VID}-acquisition.json').read_text())['videos'][VID]
chapters=copy.deepcopy(acq['metadata']['chapters']);chapters[-1]['end_time']=DURATION
chapter_sections=[
 ['learn-from-speech-before-labels','continuous-frames-and-hidden-representations'],
 ['future-prediction-and-current-frame'],
 ['walk-through-c-f-g-i','selected-frame-l1'],
 ['one-draw-for-the-whole-utterance','dynamic-mask-on-each-visit'],
 ['eighty-mel-plus-delta','read-four-spectrogram-panels'],
 ['long-and-locally-smooth','stack-three-consecutive-frames','mask-a-contiguous-span'],
 ['base-and-large-change-four-settings','projection-and-position','encoder-block-and-reconstruction-head','five-hundred-thousand-pretrain-steps'],
 ['freeze-the-encoder','weighted-sum-of-all-layers','fine-tune-both-encoder-and-head'],
 ['seventy-two-phone-classes','sixty-three-speakers','mosei-sentiment-transfer','compare-representations-with-the-same-task-head'],
 ['all-six-methods-three-tasks','choose-the-representation-for-the-task'],
 ['six-label-budgets','base-above-mel-at-every-budget','large-does-not-win-every-column','weighted-sum-gains-five-point-seven-five','frozen-ws-with-point-one-percent-labels','two-epochs-and-five-hundred-thousand-steps','fine-tune-with-twenty-one-minutes','apc-at-full-and-low-resource','all-thirty-six-phone-values','where-the-unlabeled-hours-enter']
]
segments=[]
for i,(c,ids) in enumerate(zip(chapters,chapter_sections)):
    segments.append({'id':f'{VID}-chapter-{i+1:02d}','video_id':VID,'start':c['start_time'],'end':c['end_time'],
        'original_title':c['title'],'title':byid[ids[0]]['title'],'primary_section':ids[0],'section_refs':refs(ids),
        'url':f'https://www.youtube.com/watch?v={VID}&t={int(c["start_time"])}s',
        'source_path':f'sources/video/{VID}.mp4','basis':'原播放器章節邊界；完整口述與相鄰原幀對照。'})

class Images(HTMLParser):
    def __init__(self):super().__init__();self.rows=[];self.current=None;self.capture=False
    def handle_starttag(self,tag,attrs):
        a=dict(attrs)
        if tag=='img':self.current={'path':a['src'],'alt':a.get('alt',''),'caption':''};self.rows.append(self.current)
        if tag=='figcaption':self.capture=True
    def handle_endtag(self,tag):
        if tag=='figcaption':self.capture=False
    def handle_data(self,t):
        if self.capture and self.current:self.current['caption']+=t
figures=[]
for sec in body:
    parser=Images();parser.feed(sec['html'])
    for row in parser.rows:
        row.update(section_id=sec['id'],section_title=sec['title'],section_url=route(sec['id']))
        if '/frames/' in row['path']:
            row.update(source='video-'+VID,seconds=int(re.search(r'(\d+)\.webp$',row['path']).group(1)))
        else:row.update(source=SID,page=int(re.search(r'(\d+)\.webp$',row['path']).group(1)))
        figures.append(row)

PLOT_INSERTS={
 'bidirectional-attention-in-four-rows':('attention','同一組初值下，雙向注意力的每一列可分配給四個時間位置；causal 對照將右上三角設為零。數字與表中的每個 Aᵢⱼ 相同。','雙向與 causal 四格注意力矩陣'),
 'raw-and-normalized-layer-weights':('layer-mixture','兩條支路起始混合相同。一步 SGD 後，raw 與 softmax 權重走向不同位置，右圖同時顯示 BCE 的變化。','三層權重與更新前後 BCE'),
 'three-downstream-training-traces':('training','左圖逐次追蹤聲學重建 L1；右圖用相同標籤與新 head，比較凍結、微調和初始 encoder。每個點都有完整梯度及參數表。','四次重建更新與三路六次分類更新'),
 'all-thirty-six-phone-values':('label-budgets','左圖依原數字重畫六條 phone accuracy 曲線；右圖以同標註預算的 Mel 作基準，直接比較百分點差。橫軸採對數刻度。','六種方法的原始 accuracy 與相對 Mel 差值')
}
for sid,(name,caption,alt) in PLOT_INSERTS.items():
    path=f'{DATA}/figures/default/{name}.png';sec=byid[sid]
    sec['html']+=fig(path,caption,alt)
    figures.append({'path':path,'alt':alt,'caption':caption,'section_id':sid,'section_title':sec['title'],'section_url':route(sid),'source':'mockingjay-teaching-lab','mode':'default'})
save(f'sources/notes/{P}-mockingjay-figures.json',figures)

frames=copy.deepcopy(json.loads((ROOT/f'sources/frames/{VID}.json').read_text())['frames'])
for t in [790,870,874,876]:frames.append({'path':f'assets/frames/{VID}/frame-exact-{t:06d}.webp','seconds':t,'video_url':f'https://www.youtube.com/watch?v={VID}&t={t}s','exact':True})
frames.sort(key=lambda x:x['seconds'])
for f in frames:
    ids=[x['section_id'] for x in figures if x['path']==f['path']]
    seg=next(s for s in segments if s['start']<=f['seconds']<s['end'])
    f['section_refs']=refs(ids) if ids else seg['section_refs']
    f['primary_section']=ids[0] if ids else seg['primary_section']
    f['reader']=READER+'#frame-'+Path(f['path']).stem
save(f'sources/notes/{P}-mockingjay-video-index.json',{'video_id':VID,'duration':DURATION,'segments':segments,'frames':frames})

PAGE_TITLES={
 1:'研究問題、CPC／APC 與 masked acoustic modeling',
 2:'同句遮罩分支、連續遮罩、堆疊與雙向 encoder',
 3:'Base／Large 設定、預訓練與下游使用方式',
 4:'下游兩任務表、完整低資源曲線與未來方向',
 5:'參考文獻：表徵學習、Transformer、LibriSpeech 與 MOSEI'}
pages=[]
for pg in range(1,6):
    ids=[s['id'] for s in body if any(x.get('source')==SID and x.get('page')==pg for x in s['source_refs'])]
    if not ids:ids=['source-index']
    pages.append({'source':SID,'page':pg,'title':PAGE_TITLES[pg],
        'path':f'assets/papers/conference_asr_separation/{SID}/page-{pg:03d}.webp',
        'source_path':f'sources/papers/{P}-{SID}.pdf','section_refs':refs(ids),'primary_section':ids[0],
        'reader':READER+f'#{SID}-page-{pg}'})
save(f'sources/notes/{P}-mockingjay-page-index.json',pages)

code_files=['README.md','LICENSE','utility/mam.py','utility/audio.py','downstream/model.py','mockingjay/model.py','mockingjay/solver.py','config/mockingjay_libri.yaml','config/mockingjay_libri_MelBase.yaml','example_extract.py','example_finetune.py','acquisition.json']
cards=[
 {'id':'video-'+VID,'title':acq['metadata']['title'],'label':'完整原片','kind':'video','year':2020,'video_id':VID,
  'url':acq['url'],'local_path':f'sources/video/{VID}.mp4','duration_seconds':DURATION,'upload_date':'2020-05-03',
  'reader':READER+'#video-'+VID,'transcript_record':f'sources/notes/{B}-{VID}-stt.json','frames_manifest':f'sources/frames/{VID}.json','reading_record':READING,
  'read':'3 段 gpt-transcribe 全部口述、6 張候選幀總覽、28 張原尺寸幀。完整涵蓋遮罩動畫、三種下游接法、三任務表與六個低資源動畫階段；原片結尾為總結。',
  'section_refs':refs(list(dict.fromkeys(sid for ids in chapter_sections for sid in ids)))},
 {'id':SID,'title':'Mockingjay: Unsupervised Speech Representation Learning with Deep Bidirectional Transformer Encoders','label':'原論文','kind':'paper','year':2020,
  'url':'https://arxiv.org/pdf/1910.12638v2','local_path':f'sources/papers/{P}-{SID}.pdf','pages':5,'version':'arXiv 1910.12638v2 · 2020-02-02',
  'reader':READER+f'#{SID}-page-1','text_path':f'sources/text/{P}-{SID}.json','reading_record':READING,
  'read':'5 頁全文與原尺寸頁面全部閱讀。完整保留模型設定、遮罩政策、訓練設定、原表小數位、全部低資源曲線及文獻。',
  'section_refs':refs([s['id'] for s in body if any(x.get('source')==SID for x in s['source_refs'])])},
 {'id':'mockingjay-original-code','title':'Mockingjay-Speech-Representation：作者舊版程式','label':'作者程式','kind':'code','year':2020,
  'url':'https://github.com/andi611/Mockingjay-Speech-Representation','local_path':'sources/code/mockingjay-original/README.md','reader':READER+'#mockingjay-original-code',
  'files':['sources/code/mockingjay-original/'+x for x in code_files],'reading_record':READING,
  'read':'完整閱讀 README、mam.py、audio.py、下游模型及兩份範例；另讀模型架構、遮罩 loss、兩份 YAML 前 90 行，以及 solver 的堆疊／tile／forward。講義逐項對照區間起點、計分位置、raw／softmax 加權和範例設定。',
  'section_refs':refs([s['id'] for s in body if any(x.get('source')=='mockingjay-original-code' for x in s['source_refs'])])},
 {'id':'mockingjay-teaching-lab','title':'六組逐步演算與兩本可改參數 Notebook','label':'教學實作','kind':'code','year':2026,
  'url':route('reproducible-lab'),'local_path':DATA+'/README.md','reader':READER+'#mockingjay-teaching-lab',
  'files':[LAB+'/mockingjay.py',LAB+'/mockingjay_display.py',LAB+'/mockingjay_plots.py',LAB+'/mockingjay-equations.md']+
      [DATA+'/'+x for x in ['inputs-default.json','inputs-custom.json','results-default.json','results-custom.json','notebook-results-default.json','notebook-results-custom.json']]+
      ['notebooks/mockingjay-2020.ipynb','notebooks/mockingjay-2020-custom.ipynb'],
  'read':'堆疊與遮罩、注意力全梯度、兩種跨層混合、預訓練與三路微調、參數／MAC／時程，以及全部原圖數值比較。兩本 Notebook 皆已實際執行。',
  'section_refs':refs(['six-experiments-you-can-change'])}
]
save(f'sources/notes/{P}-mockingjay-source-cards.json',cards)

# Assemble the draft without changing the frozen body, exercises or numeric results.
sections=copy.deepcopy(body)
wh=''
for w in worked:
    ans=w['answer'].replace('href="#'+w['section_id']+'"','href="'+route(w['section_id'])+'"')
    wh+='<section id="'+w['id']+'"><h3>'+escape(w['title'])+'</h3>'+w['prompt']+'<details open><summary>完整推導與答案</summary>'+ans+'</details></section>'
sections.append({'id':'worked-problems','title':'六題完整演算：從影格到全部更新','html':wh})
labhtml=p('兩本 Notebook 各含六組完整輸入、前向值、梯度、逐次更新與四張圖。可以直接改參數重跑。')+p(
 '<a href="notebooks/mockingjay-2020.ipynb" download>預設參數 Notebook</a> · <a href="notebooks/mockingjay-2020-custom.ipynb" download>自訂參數 Notebook</a> · <a href="'+DATA+'/README.md">執行與改參數說明</a> · <a href="'+LAB+'/mockingjay-equations.md">全部方程</a>')
labhtml+=table(['題組','計算內容'],[['J01','堆疊、同句遮罩與舊程式起點'],['J02','22 個注意力與重建參數的完整梯度'],['J03','raw／softmax 跨層混合'],['J04','每輪預訓練及三路分類更新'],['J05','形狀、參數、MAC與學習率'],['J06','全部原表與跨預算比較']])
sections.append({'id':'reproducible-lab','title':'打開 Notebook，沿同一張表改參數','html':labhtml})
timeline=p('原片的十一個章節連續涵蓋整支影片。每列可直接回到講解，或選讀對應的原片段落。')
timeline+='<div class="table-scroll" tabindex="0" role="region" aria-label="原片章節"><table><thead><tr><th scope="col">時間</th><th scope="col">主題</th><th scope="col">講義</th></tr></thead><tbody>'
for s in segments:
    timeline+='<tr><th scope="row"><a href="'+escape(s['url'],quote=True)+'">'+f'{int(s["start"])//60}:{int(s["start"])%60:02d}–{int(s["end"])//60}:{int(s["end"])%60:02d}'+'</a></th><td>'+escape(s['title'])+'</td><td>'+ ' · '.join('<a href="'+escape(x['url'],quote=True)+'">'+escape(x['title'])+'</a>' for x in s['section_refs'])+'</td></tr>'
timeline+='</tbody></table></div>'
sections.append({'id':'video-timeline','title':'原片章節與講義位置','html':timeline})
sourcehtml=p('<a href="'+READER+'">原片全部候選幀、五頁論文與完整轉錄</a>。原頁和圖片都有回到相應講解的入口。')
for c in cards:
    sourcehtml+='<h3>'+escape(c['title'])+'</h3>'+p(c['read'])+p('<a href="'+escape(c['url'],quote=True)+'">原始來源</a> · <a href="'+c['local_path']+'">已保存檔案</a> · <a href="'+c['reader']+'">來源閱讀頁</a>')
sections.append({'id':'source-index','title':'完整原片、論文與作者程式','html':sourcehtml})
for q in quiz:q['section_refs']=[q['section_id']]
draft={'id':LID,'title':'Mockingjay：把錄音變成能少量微調的語音表示','subtitle':'ICASSP 2020 論文分享 · Andy T. Liu',
 'summary':'從 C／F／G／I 的遮罩動畫開始，完整算過堆疊、雙向注意力、跨層混合與逐輪微調。保留三個下游任務、全部低資源數表，以及原論文與作者舊碼的實際差異。',
 'minutes':130,'keywords':['Mockingjay','masked acoustic model','語音表徵','雙向注意力','自監督學習','低資源','微調'],
 'level':'進階','prerequisites':[],'related':[],'topic':'語音與音訊','routes':[],'status':'ready','updated':'2026-11-23',
 'sources':cards,'sections':sections,'exercises':quiz}
save(f'sources/drafts/{LID}.json',draft)

reader='<!doctype html><html lang="zh-Hant"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Mockingjay 原片與論文</title><style>body{max-width:1050px;margin:auto;padding:20px;font:17px/1.7 system-ui,sans-serif;color:#172c36;background:#f5f7f8}a{color:#006b78;overflow-wrap:anywhere}section{margin:2.2rem 0;padding:1rem;background:white;border-radius:10px}img,video{max-width:100%;height:auto}figure{margin:1rem 0}figcaption{margin-top:.5rem}pre{white-space:pre-wrap;overflow-wrap:anywhere}h1,h2,h3{line-height:1.3}nav{display:flex;gap:1rem;flex-wrap:wrap}button,a{touch-action:manipulation}</style><h1>Mockingjay：原片與論文</h1><nav><a href="../../index.html'+route('learn-from-speech-before-labels')+'">回到講義</a><a href="#paper">論文</a><a href="#video-'+VID+'">原片與關鍵幀</a><a href="#transcripts">完整轉錄</a><a href="#mockingjay-original-code">作者程式</a></nav>'
reader+='<h2 id="paper">五頁原論文</h2>'
for row in pages:
    reader+='<section id="'+SID+'-page-'+str(row['page'])+'"><h3>第 '+str(row['page'])+' 頁：'+escape(row['title'])+'</h3><p>'+backlinks(row['section_refs'])+'</p><figure><a href="../../'+row['path']+'"><img loading="lazy" src="../../'+row['path']+'" alt="'+escape(row['title'],quote=True)+'"></a><figcaption>'+escape(row['title'])+'</figcaption></figure><p><a href="../../'+row['source_path']+'#page='+str(row['page'])+'">PDF 原頁</a></p></section>'
reader+='<section id="video-'+VID+'"><h2>完整原片</h2><video controls preload="none" src="../../sources/video/'+VID+'.mp4"></video><p><a href="https://www.youtube.com/watch?v='+VID+'">YouTube 原片</a> · <a href="../../index.html'+route('video-timeline')+'">章節索引</a></p></section>'
for row in frames:
    cap=next((x['caption'] for x in figures if x['path']==row['path']),byid[row['primary_section']]['title'])
    reader+='<section id="frame-'+Path(row['path']).stem+'"><h3>'+f'{int(row["seconds"])//60}:{int(row["seconds"])%60:02d}'+' · '+escape(byid[row['primary_section']]['title'])+'</h3><p>'+backlinks(row['section_refs'])+'</p><figure><a href="../../'+row['path']+'"><img loading="lazy" src="../../'+row['path']+'" alt="'+escape(FRAME_ALTS.get(row['seconds'],byid[row['primary_section']]['title']),quote=True)+'"></a><figcaption>'+cap+'</figcaption></figure><p><a href="'+escape(row['video_url'],quote=True)+'">選讀這段原片</a></p></section>'
reader+='<h2 id="transcripts">完整原始轉錄</h2>'
rd=json.loads((ROOT/READING).read_text())
for path in rd['transcripts']:
    x=json.loads((ROOT/path).read_text());response=x.get('response',x);txt=response.get('text','') if isinstance(response,dict) else str(response)
    reader+='<section><h3>'+escape(Path(path).name)+'</h3><p><a href="../../'+path+'">原始 API 回傳</a> · <a href="../../index.html'+route('video-timeline')+'">回到章節</a></p><pre>'+escape(txt)+'</pre></section>'
reader+='<section id="mockingjay-original-code"><h2>作者舊版程式</h2>'+p(cards[2]['read'])+'<ul>'
for path in cards[2]['files']:reader+='<li><a href="../../'+path+'">'+escape(path.replace('sources/code/mockingjay-original/',''))+'</a></li>'
reader+='</ul><p>'+backlinks(cards[2]['section_refs'])+'</p></section><section id="mockingjay-teaching-lab"><h2>可重算實作</h2><p>'+backlinks(refs(['six-experiments-you-can-change']))+'</p><p><a href="../../notebooks/mockingjay-2020.ipynb">預設 Notebook</a> · <a href="../../notebooks/mockingjay-2020-custom.ipynb">自訂 Notebook</a></p></section></html>'
dest=ROOT/READER;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_text(reader,encoding='utf-8')
save(f'sources/notes/{P}-mockingjay-assembly.json',{'status':'ASSEMBLED','draft':f'sources/drafts/{LID}.json','reader':READER,
 'body_sections':len(body),'sections':len(sections),'exercises':len(quiz),'option_feedback':sum(len(q['option_explanations']) for q in quiz),
 'worked':len(worked),'figures':len(figures),'source_cards':len(cards),'paper_pages':len(pages),'video_segments':len(segments),'source_reader_frames':len(frames),
 'formula_markup':'HTML-escaped TeX','raw_body_source':f'sources/notes/{P}-mockingjay-body.json'})
print('ASSEMBLED',len(sections),'sections',len(figures),'figures',len(frames),'reader frames')
