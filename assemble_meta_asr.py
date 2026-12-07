from lesson_common import *
from html.parser import HTMLParser

LID='meta-learning-low-resource-asr-2020';VID='goav0eXKPwg';SID='meta-asr-icassp2020'
READER=f'assets/readers/{P}-meta-asr-sources.html';LAB='assets/labs/conference_asr_separation_2020'
def read(path):return json.loads((ROOT/path).read_text(encoding='utf-8'))
body=read(f'sources/notes/{P}-meta-asr-body.json');by={x['id']:x for x in body}
worked=read(f'sources/notes/{P}-meta-asr-worked-problems.json');exercises=read(f'sources/notes/{P}-meta-asr-exercises.json')
def ref(s):return {'lesson_id':LID,'id':s['id'],'title':s['title'],'url':f'#/lesson/{LID}?section={s["id"]}'}

chapter_sections=[
 ['learn-a-starting-point-for-a-new-language'],
 ['the-input-is-now-a-dataset','what-related-tasks-contribute'],
 ['supervised-learning-starts-with-examples','the-input-is-now-a-dataset'],
 ['support-and-query-inside-each-language'],
 ['meta-test-is-adaptation-on-a-new-task'],
 ['five-things-that-could-be-meta-learned','the-task-unit-follows-the-application'],
 ['the-task-unit-follows-the-application','why-initialization-for-end-to-end-asr'],
 ['maml-scores-the-model-after-adaptation'],
 ['write-the-inner-step-with-a-learning-rate','the-meta-objective-and-the-outer-step'],
 ['multilingual-pretraining-and-adaptation'],
 ['multiasr-scores-the-current-parameters'],
 ['read-the-two-loss-landscapes'],
 ['read-less-overfitting-through-the-target-curve'],
 ['babel-sources-and-targets-in-the-recording','all-twenty-eight-recording-flp-values','the-kurmanji-cell-and-the-always-claim','what-one-learning-curve-point-means'],
 ['vietnamese-checkpoint-curve','swahili-checkpoint-curve'],
 ['future-work-and-a-useful-next-experiment']]
titles=['研究與講者','Meta learning：學習如何學習','監督學習與資料集到模型','Meta-train：inner learn／test','Meta-test：新任務適應',
 '可學習對象與應用','任務單位與低資源ASR','MAML的少步適應','MetaASR目標與局部更新','跨語言預訓練與適應','MultiASR目標',
 '兩張loss曲面示意','評估方向：結果與來源過擬合','BABEL設定、FLP表與曲線讀法','Vi／Sw的LLP曲線','結論、未來方向與片尾']
acq=read(f'sources/notes/20261123-remaining-channel-full-{VID}-acquisition.json')['videos'][VID]
video_index=[]
for i,ch in enumerate(acq['metadata']['chapters']):
    rows=[ref(by[sid]) for sid in chapter_sections[i]]
    video_index.append({'video_id':VID,'start':ch['start_time'],'end':862.435556 if i==15 else ch['end_time'],
      'title':titles[i],'original_player_title':ch['title'],'source_path':f'sources/video/{VID}.mp4',
      'transcript_record':f'sources/notes/20261123-remaining-channel-full-{VID}-stt.json',
      'section_refs':rows,'primary_section':rows[0],
      'basis':'完整3段口述與原章節；5張contact涵蓋45候選幀，23張採用幀逐張原尺寸核讀。原論文補充與教學算例另標頁碼。'})
save(f'sources/notes/{P}-meta-asr-video-index.json',video_index)

cards=[
 {'id':'video-'+VID,'title':acq['metadata']['title'],'label':'完整原片','kind':'video','year':2020,
  'url':f'https://www.youtube.com/watch?v={VID}','video_id':VID,'local_path':f'sources/video/{VID}.mp4',
  'duration_seconds':862.435556,'upload_date':'2020-05-03','slide_date':'2020-04-17','reader':READER+'#video-'+VID,
  'transcript_record':f'sources/notes/20261123-remaining-channel-full-{VID}-stt.json',
  'frames_manifest':f'sources/frames/{VID}.json','reading_record':f'sources/notes/{P}-meta-asr-source-reading.json',
  'read':'3段完整gpt-transcribe口述、5張候選幀總覽、23張採用原尺寸幀。完整保留meta learning定義、MAML／MultiASR、BABEL設定、FLP全部數表、Vi／Sw曲線與未來方向。',
  'section_refs':[ref(s) for s in body if any(r['source']=='video-'+VID for r in s['source_refs'])]},
 {'id':SID,'title':'Meta Learning for End-to-End Low-Resource Speech Recognition','label':'arXiv v1完整論文','kind':'pdf','year':2019,
  'url':'https://arxiv.org/pdf/1910.12094v1','local_path':f'sources/papers/{P}-{SID}.pdf','reader':READER+f'#{SID}-page-1',
  'pages':5,'text_path':f'sources/text/{P}-{SID}.json','read_pages':[1,2,3,4,5],
  'reading_record':f'sources/notes/{P}-meta-asr-source-reading.json',
  'read':'2019年10月26日v1，5頁全文與原頁完整閱讀。保留CTC架構、FOMAML、cross-validation、FLP／LLP兩表56值及兩張Swahili曲線。影片Te／v1 Gn、LLP描述與表格差異逐項列出。',
  'section_refs':[ref(s) for s in body if any(r['source']==SID for r in s['source_refs'])]},
 {'id':'meta-asr-code-readme','title':'MetaASR-CrossAccent：作者公開程式說明','label':'作者README','kind':'code','year':2020,
  'url':'https://github.com/sunprinceS/MetaASR-CrossAccent','local_path':'sources/code/meta-asr-crossaccent/README.md',
  'reader':READER+'#meta-asr-code-readme','read':'完整README已讀。公開範例使用cross-accent，列出FOMAML／Reptile／multi-task接口、適應與測試流程，以及Transformer／VGG-BLSTM模型。',
  'reading_record':f'sources/notes/{P}-meta-asr-source-reading.json','section_refs':[ref(by['the-public-code-and-the-recomputable-example'])]},
 {'id':'meta-asr-publication','title':'作者發表頁與ICASSP出版資訊','label':'版本與出版入口','kind':'website','year':2020,
  'url':'https://sunprinces.github.io/portfolio/publication/metaasr/','doi':'10.1109/ICASSP40776.2020.9053112',
  'publication_pages':'7844–7848','official_conference_url':'https://cmsworkshops.com/icassp2020/Papers/ViewPaper_MS.asp?PaperNum=2575',
  'institution_url':'https://scholars.lib.ntu.edu.tw/entities/publication/5a677402-8d0d-4c88-a0db-2cbf267b3fdf',
  'read':'作者頁的PDF連到arXiv。ICASSP與NTU出版記錄列2020年、7844–7848頁及DOI；本篇逐頁來源為已保存的arXiv v1。',
  'reading_record':f'sources/notes/{P}-meta-asr-source-reading.json','section_refs':[ref(by['keep-the-recording-and-v1-versions-visible'])]}
]
save(f'sources/notes/{P}-meta-asr-source-cards.json',cards)
pages=read(f'sources/text/{P}-{SID}.json')
page_titles=['低資源動機、跨語言初始化與曲面示意','共享encoder、語言頭、CTC與任務學習','Meta梯度、FOMAML、實驗設定與FLP表','LLP原表、Swahili曲線與結論','參考文獻']
page_index=[]
for pg in pages:
    rs=[ref(s) for s in body if any(x['source']==SID and x.get('page')==pg['page'] for x in s['source_refs'])]
    if not rs:rs=[{'lesson_id':LID,'id':'source-index','title':'完整原片、論文與作者程式','url':f'#/lesson/{LID}?section=source-index'}]
    page_index.append({'source_id':SID,'page':pg['page'],'title':page_titles[pg['page']-1],'image':pg['image'],
       'reader':READER+f'#{SID}-page-{pg["page"]}','full_text_read':True,'section_refs':rs,'primary_section':rs[0]})
save(f'sources/notes/{P}-meta-asr-page-index.json',page_index)

wh=''
for w in worked:
    wh+=f'<section id="{w["id"]}"><h3>{escape(w["title"])}</h3>'+w['prompt']+'<details><summary>展開完整演算</summary>'+w['answer']+'</details>'+p(f'<a href="#/lesson/{LID}?section={w["section_id"]}">回到對應講解</a>')+'</section>'
worked_section={'id':'worked-examples','title':'六題完整演算：CTC、兩層梯度與跨語言驗證','html':wh,'source_refs':[x for w in worked for x in w['source_refs']]}
lh=p('兩本Notebook包含完整輸入、六組逐步表格與四張計算圖。把共享encoder、語言輸出頭與inner更新拆開，可以追到每個參數的梯度；每個checkpoint的目標適應也完整保留。')
lh+=p(f'<a href="notebooks/{LID}.ipynb">預設版Notebook</a> · <a href="notebooks/{LID}-custom.ipynb">改參數版Notebook</a> · <a href="{LAB}/README-meta-asr.md">執行與改參數</a> · <a href="{LAB}/meta-asr-equations.md">全部方程</a>')
lab_section={'id':'recompute-lab','title':'改初值與任務，再跑一次兩層更新','html':lh,'source_refs':[]}
th=p('十六段涵蓋原片全長，保留原播放器章節與實際講解的連結。CTC／Hessian推導及算例另接原論文頁碼。')
th+='<div class="table-scroll"><table><thead><tr><th>原片時間</th><th>內容</th><th>講義入口</th></tr></thead><tbody>'
for row in video_index:
    a,b=row['start'],row['end'];th+=f'<tr><td><a href="https://www.youtube.com/watch?v={VID}&amp;t={int(a)}s">{int(a)//60}:{int(a)%60:02d}–{int(b)//60}:{int(b)%60:02d}</a></td><td>{escape(row["title"])}</td><td>'+'、'.join(f'<a href="{x["url"]}">{escape(x["title"])}</a>' for x in row['section_refs'])+'</td></tr>'
th+='</tbody></table></div>'
time_section={'id':'video-time-index','title':'依原片時間回看','html':th,'source_refs':[]}
sh=p(f'<a href="{READER}">完整原片關鍵幀、逐頁論文與作者README</a>。每張圖與原頁都能回到對應講解。')
for c in cards:
    sh+='<h3>'+escape(c['title'])+'</h3>'+p(c['read'])+p(f'<a href="{c["url"]}">原始來源</a>'+(f' · <a href="{c["local_path"]}">已保存檔案</a>' if c.get('local_path') else '')+(f' · <a href="{c["reader"]}">逐頁閱讀</a>' if c.get('reader') else ''))
source_section={'id':'source-index','title':'完整原片、論文與作者程式','html':sh,'source_refs':[]}
draft={'id':LID,'title':'MetaASR：讓新語言從好調整的起點出發','subtitle':'ICASSP 2020論文分享 · Jui-Yang Hsu',
 'summary':'把CTC所有對齊、MAML與FOMAML的梯度、共享encoder與語言頭的兩層更新逐步算完。完整對照原片與arXiv兩版設定、三份原表與曲線，並實際追蹤每個checkpoint的目標適應。',
 'minutes':130,'keywords':['MetaASR','MAML','FOMAML','CTC','low-resource ASR','multilingual transfer','CER'],
 'level':'進階','prerequisites':[],'related':[],'topic':'語音與音訊','routes':['foundations','train-small-model'],
 'status':'ready','updated':'2026-11-23','sources':cards,'sections':body+[worked_section,lab_section,time_section,source_section],'exercises':exercises}
save(f'sources/drafts/{LID}.json',draft)

# The reader uses its own complete template.
from meta_asr_reader_template import HEADER as header, TAIL as tail
content=[header,'<h1>MetaASR：原片與原典</h1>',f'<p><a href="../../#/lesson/{LID}?section=source-index">返回講義</a></p><nav>']
content.extend(f'<a href="#{c["reader"].split("#")[-1]}">{escape(c["label"])}</a>' for c in cards if c.get('reader'))
content.append('</nav>')
content.append(f'<section id="video-{VID}"><h2>完整原片與45張候選幀</h2><p><a href="../../sources/video/{VID}.mp4">播放已保存原片</a> · <a href="../../#/lesson/{LID}?section=video-time-index">回到時間索引</a></p></section>')
frames=read(f'sources/frames/{VID}.json')['frames']
for fr in frames:
    sec=float(fr['seconds']);row=next((x for x in video_index if x['start']<=sec<x['end']),video_index[-1])
    content.append(f'<section id="video-{VID}-{int(sec*1000)}"><h3>{int(sec)//60}:{int(sec)%60:02d} · {escape(row["title"])}</h3><img src="../../{fr["path"]}" alt="MetaASR原片{sec:g}秒完整畫面" loading="lazy"><p>'+' · '.join(f'<a href="../../{x["url"]}">{escape(x["title"])}</a>' for x in row['section_refs'])+'</p></section>')
for pg in page_index:
    n=pg['page'];content.append(f'<section id="{SID}-page-{n}"><h2>arXiv v1 · 第{n}頁</h2><h3>{escape(pg["title"])}</h3><img src="../../{pg["image"]}" alt="{escape(pg["title"],quote=True)}" loading="lazy"><p>'+' · '.join(f'<a href="../../{x["url"]}">{escape(x["title"])}</a>' for x in pg['section_refs'])+f'</p><details><summary>原頁文字</summary><pre>{escape(pages[n-1]["text"])}</pre></details></section>')
readme=(ROOT/'sources/code/meta-asr-crossaccent/README.md').read_text(encoding='utf-8')
content.append('<section id="meta-asr-code-readme"><h2>作者程式README</h2>'+f'<p><a href="../../#/lesson/{LID}?section=the-public-code-and-the-recomputable-example">回到程式說明</a> · <a href="../../sources/code/meta-asr-crossaccent/README.md">開啟原始Markdown</a></p><pre>'+escape(readme)+'</pre></section>')
reader=''.join(content)+'</main>'+tail
(ROOT/READER).write_text(reader,encoding='utf-8')

class Scan(HTMLParser):
    def __init__(self):super().__init__();self.ids=set();self.links=[];self.images=[]
    def handle_starttag(self,t,a):
        a=dict(a)
        if a.get('id'):self.ids.add(a['id'])
        if a.get('href'):self.links.append(a['href'])
        if t=='img' and a.get('src'):self.images.append(a['src'])
s,rs=Scan(),Scan()
for sec in draft['sections']:s.ids.add(sec['id']);s.feed(sec['html'])
rs.feed(reader);errors=[]
for href in s.links:
    if href.startswith(f'#/lesson/{LID}?section=') and href.split('section=')[1] not in s.ids:errors.append(href)
    if href.startswith(READER+'#') and href.split('#',1)[1] not in rs.ids:errors.append(href)
for href in rs.links:
    if href.startswith(f'../../#/lesson/{LID}?section=') and href.split('section=')[1] not in s.ids:errors.append(href)
for ex in exercises:
    if ex['section_id'] not in s.ids:errors.append(ex['id'])
assert not errors,errors
assert video_index[0]['start']==0 and video_index[-1]['end']==862.435556
assert all(a['end']==b['start'] for a,b in zip(video_index,video_index[1:]))
report={'status':'PASS','draft':f'sources/drafts/{LID}.json','body_sections':len(body),'total_sections':len(draft['sections']),
 'mc':len(exercises),'worked':len(worked),'figures':len(s.images),'source_cards':len(cards),'pdf_pages':len(page_index),
 'video_segments':len(video_index),'reader_images':len(rs.images),'semantic_anchor_errors':errors}
save(f'sources/notes/{P}-meta-asr-assembly.json',report);print(json.dumps(report,ensure_ascii=False))
