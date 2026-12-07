from lesson_common import *
from html.parser import HTMLParser
import re

LID='interrupted-cascaded-pit-2020'
VID='RUhkc6ihyYI'
SID='pit-icassp2020'
READER=f'assets/readers/{P}-sources.html'
LAB='assets/labs/conference_asr_separation_2020'


def read(path):return json.loads((ROOT/path).read_text(encoding='utf-8'))


body=read(f'sources/notes/{P}-pit-body.json')
worked=read(f'sources/notes/{P}-pit-worked-problems.json')
exercises=read(f'sources/notes/{P}-pit-exercises.json')
by_id={s['id']:s for s in body}


def ref(s):return {'lesson_id':LID,'id':s['id'],'title':s['title'],'url':f'#/lesson/{LID}?section={s["id"]}'}


groups=[
 (0,24,'研究問題：PIT與配對',['two-voices-one-mixture']),
 (24,125,'標籤模糊、逐句PIT與隱式分群',['two-output-channels-two-matchings','pit-selects-the-smaller-total-cost','each-mixture-has-its-own-assignment','the-implicit-two-clusters']),
 (125,237,'能量與speaker embedding固定配對',['preassign-by-energy','speaker-embeddings-with-a-pair-constraint','the-first-fixed-assignment-results']),
 (237,348,'配對切換與早期訓練曲線',['one-mixture-switches-back-and-forth','count-consecutive-epoch-switches']),
 (348,529,'保存配對、重新初始化與L快照比較',['keep-the-assignments-restart-the-network','the-snapshot-L-and-the-training-axis','read-the-L-sweep','all-eleven-label-difference-bars']),
 (529,649,'三階段曲線與兩段PIT切換比較',['the-three-stage-training-curve','pit-with-a-better-initial-model']),
 (649,712.295329,'結論與模型名稱對照，接頻道片尾',['the-recording-and-paper-model-names'])]
acq=read(f'sources/notes/20261123-remaining-channel-full-{VID}-acquisition.json')['videos'][VID]
video_index=[]
for i,(start,end,title,ids) in enumerate(groups):
    basis='完整口述、播放器章節與原尺寸影格對照。'
    video_index.append({'video_id':VID,'start':start,'end':end,'title':title,
                        'original_player_title':acq['metadata']['chapters'][i]['title'],
                        'source_path':f'sources/video/{VID}.mp4','transcript_record':f'sources/notes/20261123-remaining-channel-full-{VID}-stt.json',
                        'section_refs':[ref(by_id[x]) for x in ids],'primary_section':ref(by_id[ids[0]]),'basis':basis})
save(f'sources/notes/{P}-pit-video-index.json',video_index)

cards=[
 {'id':'hylee-publications','title':'李宏毅實驗室論文目錄','label':'官方研究目錄','kind':'website','year':2020,
  'url':'https://speech.ee.ntu.edu.tw/~hylee/publication.php','read':'本篇ICASSP研究的官方研究目錄入口。','section_refs':[ref(body[0])]},
 {'id':'video-'+VID,'title':acq['metadata']['title'],'label':'完整原片','kind':'video','year':2020,
  'url':f'https://www.youtube.com/watch?v={VID}','video_id':VID,'duration_seconds':712.295329,'upload_date':'2020-05-04',
  'local_path':f'sources/video/{VID}.mp4','reader':READER+'#video-'+VID,
  'transcript_record':f'sources/notes/20261123-remaining-channel-full-{VID}-stt.json','frames_manifest':f'sources/frames/{VID}.json',
  'reading_record':f'sources/notes/{P}-pit-source-reading.json',
  'read':'2段完整gpt-transcribe口述、5張候選幀總覽與14張採用原尺寸幀已讀。保留原片全部配對示範、固定方法、切換曲線、L快照比較與三階段結果。結論後接致謝與頻道片尾。',
  'section_refs':[ref(s) for s in body if any(x['source']=='video-'+VID for x in s['source_refs'])]},
 {'id':SID,'title':'Interrupted and Cascaded Permutation Invariant Training for Speech Separation','label':'完整原論文','kind':'pdf','year':2020,
  'url':'https://arxiv.org/pdf/1910.12706v1','local_path':f'sources/papers/{P}-{SID}.pdf','reader':READER+f'#{SID}-page-1',
  'pages':5,'text_path':f'sources/text/{P}-{SID}.json','read_pages':[1,2,3,4,5],
  'read':'arXiv v1，2019年10月28日。5頁全文與原頁全部已讀；保留Eq.1、三張原圖、八列內部比較與六列前人結果。模型名稱及L=40數值已逐項對回原片。',
  'reading_record':f'sources/notes/{P}-pit-source-reading.json','section_refs':[ref(s) for s in body]}]
save(f'sources/notes/{P}-pit-source-cards.json',cards)
pages=read(f'sources/text/{P}-{SID}.json')
titles=['來源通道配對、PIT與研究動機','固定能量、受限聚類、三階段方法與Eq.1','相鄰切換、L快照與三階段設定','完整訓練曲線、Table 1／2與結論','參考文獻']
page_index=[]
for pg in pages:
    refs=[ref(s) for s in body if any(x['source']==SID and x.get('page')==pg['page'] for x in s['source_refs'])]
    if not refs:refs=[{'lesson_id':LID,'id':'source-index','title':'回到原片與完整論文','url':f'#/lesson/{LID}?section=source-index'}]
    page_index.append({'source_id':SID,'page':pg['page'],'title':titles[pg['page']-1],'image':pg['image'],
                       'reader':READER+f'#{SID}-page-{pg["page"]}','full_text_read':True,'section_refs':refs,'primary_section':refs[0]})
save(f'sources/notes/{P}-pit-page-index.json',page_index)

wh=''
for w in worked:
    wh+=f'<section id="{w["id"]}"><h3>{escape(w["title"])}</h3>'+w['prompt']+'<details><summary>展開完整演算</summary>'+w['answer']+'</details>'+p(f'<a href="#/lesson/{LID}?section={w["section_id"]}">回到對應講解</a>')+'</section>'
worked_section={'id':'worked-examples','title':'六題完整演算：配對、投影、聚類與三階段訓練','html':wh,'source_refs':[x for w in worked for x in w['source_refs']]}
lh=p('兩本Notebook列出六題的完整輸入與中間表。四筆小模型把18個參數的每次更新完整列出，再與相同總更新數的連續PIT比較。四張實跑圖已放在對應正文，可以從圖回頭展開每一步。')
lh+=p(f'<a href="notebooks/{LID}.ipynb">預設版Notebook</a> · <a href="notebooks/{LID}-custom.ipynb">改參數版Notebook</a> · <a href="{LAB}/README-cascaded-pit.md">執行與改參數</a> · <a href="{LAB}/cascaded-pit-equations.md">完整方程</a>')
lab_section={'id':'recompute-lab','title':'改配對、波形與訓練初值，再跑一次','html':lh,'source_refs':[]}
th=p('七個連續時段涵蓋原片全長，逐段連回實際講解。數值例與原表補充各自保留論文頁碼。')
th+='<div class="table-scroll"><table><thead><tr><th>原片時間</th><th>內容</th><th>講義入口</th></tr></thead><tbody>'
for row in video_index:
    a,b=row['start'],row['end']
    th+=f'<tr><td><a href="https://www.youtube.com/watch?v={VID}&amp;t={int(a)}s">{int(a)//60}:{int(a)%60:02d}–{int(b)//60}:{int(b)%60:02d}</a></td><td>{escape(row["title"])}</td><td>'+ '、'.join(f'<a href="{x["url"]}">{escape(x["title"])}</a>' for x in row['section_refs'])+'</td></tr>'
th+='</tbody></table></div>'
time_section={'id':'video-time-index','title':'依原片時間回看','html':th,'source_refs':[]}
sh=p(f'<a href="{READER}#video-{VID}">完整原片關鍵幀與逐頁論文</a>。每張圖與原頁都能回到對應講解。')
for c in cards:
    sh+='<h3>'+escape(c['title'])+'</h3>'+p(c['read'])+p(f'<a href="{c["url"]}">原始來源</a>'+(f' · <a href="{c["local_path"]}">已保存檔案</a>' if c.get('local_path') else '')+(f' · <a href="{c["reader"]}">逐頁閱讀</a>' if c.get('reader') else ''))
source_section={'id':'source-index','title':'回到原片與完整論文','html':sh,'source_refs':[]}
draft={'id':LID,'title':'PIT的配對怎麼選：從標籤交換到三階段語音分離','subtitle':'ICASSP 2020論文分享 · Gene-Ping Yang',
       'summary':'逐一算完來源與輸出通道的配對、投影分數及受限聚類，接著保存PIT標籤、重新初始化，再恢復動態配對。完整保留原片曲線與原表，並用18參數網路追完所有梯度與更新。',
       'minutes':120,'keywords':['PIT','speech separation','label assignment','SDR','clustering','TasNet','cascaded training'],
       'level':'進階','prerequisites':[],'related':[],'topic':'語音與音訊',
       'routes':['foundations','train-small-model'],'status':'ready','updated':'2026-11-23','sources':cards,
       'sections':body+[worked_section,lab_section,time_section,source_section],'exercises':exercises}
save(f'sources/drafts/{LID}.json',draft)

reader_path=ROOT/READER;reader=reader_path.read_text(encoding='utf-8')
reader=re.sub(r'<!-- BEGIN pit -->.*?<!-- END pit -->','',reader,flags=re.S)
reader=re.sub(r'<!-- NAV pit -->.*?<!-- END NAV pit -->','',reader,flags=re.S)
nav='<!-- NAV pit -->'+''.join('<a href="#'+c['reader'].split('#')[-1]+'">'+escape(c['label']+'：'+c['title'])+'</a>' for c in cards if c.get('reader'))+'<!-- END NAV pit -->'
reader=reader.replace('</nav>',nav+'</nav>',1)
frames=read(f'sources/frames/{VID}.json')['frames']
content=['<!-- BEGIN pit -->',f'<section id="video-{VID}"><h2>PIT三階段語音分離：完整原片與關鍵幀</h2><p><a href="../../#/lesson/{LID}?section=source-index">返回講義</a> · <a href="../../sources/video/{VID}.mp4">播放已保存原片</a></p></section>']
for fr in sorted(frames,key=lambda x:x['seconds']):
    t=float(fr['seconds']);row=next((x for x in video_index if x['start']<=t<x['end']),video_index[-1])
    content.append(f'<section id="video-{VID}-{int(t*1000)}"><h3>{int(t)//60}:{int(t)%60:02d} · {escape(row["title"])}</h3><img src="../../{fr["path"]}" alt="PIT原片{t:g}秒完整畫面" loading="lazy"><p>'+' · '.join(f'<a href="../../{x["url"]}">{escape(x["title"])}</a>' for x in row['section_refs'])+'</p></section>')
for pg in page_index:
    n=pg['page'];content.append(f'<section id="{SID}-page-{n}"><h2>PIT原論文 · 第{n}頁</h2><h3>{escape(pg["title"])}</h3><img src="../../{pg["image"]}" alt="{escape(pg["title"],quote=True)}" loading="lazy"><p>'+' · '.join(f'<a href="../../{x["url"]}">{escape(x["title"])}</a>' for x in pg['section_refs'])+f'</p><details><summary>原頁文字</summary><pre>{escape(pages[n-1]["text"])}</pre></details></section>')
content.append('<!-- END pit -->');reader=reader.replace('</main>',''.join(content)+'</main>',1);reader_path.write_text(reader,encoding='utf-8')


class Scan(HTMLParser):
    def __init__(self):super().__init__();self.ids=set();self.links=[];self.images=[]
    def handle_starttag(self,t,a):
        a=dict(a)
        if 'id' in a:self.ids.add(a['id'])
        if 'href' in a:self.links.append(a['href'])
        if t=='img' and a.get('src'):self.images.append(a['src'])


s,rs=Scan(),Scan()
for sec in draft['sections']:s.ids.add(sec['id']);s.feed(sec['html'])
rs.feed(reader);errors=[]
for href in s.links:
    if href.startswith(f'#/lesson/{LID}?section=') and href.split('section=')[1] not in s.ids:errors.append(href)
    if href.startswith(READER+'#') and href.split('#',1)[1] not in rs.ids:errors.append(href)
for ex in exercises:
    if ex['section_id'] not in s.ids:errors.append(ex['id'])
assert not errors,errors
report={'status':'PASS','draft':f'sources/drafts/{LID}.json','body_sections':len(body),'total_sections':len(draft['sections']),
        'mc':len(exercises),'worked':len(worked),'figures':len(s.images),'source_cards':len(cards),'pdf_pages':len(page_index),
        'video_segments':len(video_index),'own_reader_images':len(frames)+len(pages),'family_reader_images':len(rs.images),
        'semantic_anchor_errors':errors}
save(f'sources/notes/{P}-pit-assembly.json',report);print(json.dumps(report,ensure_ascii=False))
