from lesson_common import *
from html.parser import HTMLParser
import re

LID='adversarial-spoofing-defense-2020'
VID='sKwz5GvxGgI'
SID='asv-defense-icassp2020'
READER=f'assets/readers/{P}-sources.html'
LAB='assets/labs/conference_asr_separation_2020'


def read(path):return json.loads((ROOT/path).read_text(encoding='utf-8'))


body=read(f'sources/notes/{P}-antispoof-body.json')
worked=read(f'sources/notes/{P}-antispoof-worked-problems.json')
exercises=read(f'sources/notes/{P}-antispoof-exercises.json')
by_id={s['id']:s for s in body}


def ref(s):return {'lesson_id':LID,'id':s['id'],'title':s['title'],'url':f'#/lesson/{LID}?section={s["id"]}'}


groups=[
 (0,31,'研究問題：保護ASV的反偽造模型',['a-protector-for-speaker-verification']),
 (31,48,'報告路線：攻擊、兩種防禦與實驗',['a-protector-for-speaker-verification']),
 (48,146,'三種偽造來源與真假分類',['replay-synthesis-and-conversion','spoof-or-bonafide']),
 (146,244,'擾動讓spoof被判為non-spoof',['a-small-delta-changes-the-label']),
 (244,323,'固定模型、對輸入求梯度與範圍限制',['fix-the-model-change-the-input','the-box-around-the-original-input']),
 (323,386,'PGD的符號、步長與投影',['the-slide-pgd-loop','read-the-objective-before-the-sign']),
 (386,468,'前置濾波與三個3×3規則',['a-filter-before-the-classifier','three-filters-on-one-window']),
 (468,594,'交替對抗訓練與實驗設定',['alternate-finding-and-fixing','the-target-changes-only-in-the-inner-loop','make-the-clean-adversarial-mixture-explicit','the-actual-data-split','spectrogram-and-pgd-settings','two-countermeasure-models']),
 (594,742,'SENet與VGG完整結果、聆聽觀察',['the-complete-senet-table','the-spectrogram-and-listening-observation','smoothing-before-adversarial-training','what-adversarial-training-changes','why-combining-defenses-needs-the-full-column','the-complete-vgg-table']),
 (742,767.326621,'結論與後續防禦研究',['the-next-experiment-the-authors-propose'])]
acq=read(f'sources/notes/20261123-remaining-channel-full-{VID}-acquisition.json')['videos'][VID]
video_index=[]
for i,(start,end,title,ids) in enumerate(groups):
    basis='完整口述、播放器章節與原尺寸影格對照。'
    if start==468:basis+='播放器標Adversarial Training；540秒原幀已進入Experiment setup，因此本段同時保留訓練與資料設定。'
    if start==594:basis+='播放器標SENet；732秒短暫完整VGG表已另抽原幀並逐格讀完，一併列入。'
    video_index.append({'video_id':VID,'start':start,'end':end,'title':title,
                        'original_player_title':acq['metadata']['chapters'][i]['title'],
                        'source_path':f'sources/video/{VID}.mp4','transcript_record':f'sources/notes/20261123-remaining-channel-full-{VID}-stt.json',
                        'section_refs':[ref(by_id[x]) for x in ids],'primary_section':ref(by_id[ids[0]]),'basis':basis})
save(f'sources/notes/{P}-antispoof-video-index.json',video_index)

cards=[
 {'id':'hylee-publications','title':'李宏毅實驗室論文目錄','label':'官方研究目錄','kind':'website','year':2020,
  'url':'https://speech.ee.ntu.edu.tw/~hylee/publication.php','read':'官方2020年目錄列出本篇ICASSP研究與作者。','section_refs':[ref(body[0])]},
 {'id':'video-'+VID,'title':acq['metadata']['title'],'label':'完整原片','kind':'video','year':2020,
  'url':f'https://www.youtube.com/watch?v={VID}','video_id':VID,'duration_seconds':767.326621,'upload_date':'2020-05-04',
  'local_path':f'sources/video/{VID}.mp4','reader':READER+'#video-'+VID,
  'transcript_record':f'sources/notes/20261123-remaining-channel-full-{VID}-stt.json','frames_manifest':f'sources/frames/{VID}.json',
  'reading_record':f'sources/notes/{P}-antispoof-source-reading.json',
  'read':'3段完整口述、5張候選幀總覽與18張原尺寸幀已讀；採用16張原片圖，含補取的732秒VGG完整結果表。影片以結論與致謝結束。',
  'section_refs':[ref(s) for s in body if any(x['source']=='video-'+VID for x in s['source_refs'])]},
 {'id':SID,'title':'Defense Against Adversarial Attacks on Spoofing Countermeasures of ASV','label':'完整原論文','kind':'pdf','year':2020,
  'url':'https://arxiv.org/pdf/2003.03065v1','local_path':f'sources/papers/{P}-{SID}.pdf','reader':READER+f'#{SID}-page-1',
  'pages':5,'text_path':f'sources/text/{P}-{SID}.json','read_pages':[1,2,3,4,5],
  'read':'arXiv v1，2020年3月6日。5頁全文與原頁已讀；保留Algorithm1/2、18列架構表及20個原始準確率，並逐段對回口述。',
  'reading_record':f'sources/notes/{P}-antispoof-source-reading.json','section_refs':[ref(s) for s in body]}]
save(f'sources/notes/{P}-antispoof-source-cards.json',cards)
pages=read(f'sources/text/{P}-{SID}.json')
titles=['ASV保護層、LA/PA與研究動機','PGD原演算法與完整VGG架構','濾波、對抗訓練演算法與資料設定','兩個完整結果表、威脅設定與未來方向','參考文獻']
page_index=[]
for pg in pages:
    refs=[ref(s) for s in body if any(x['source']==SID and x.get('page')==pg['page'] for x in s['source_refs'])]
    if not refs:refs=[{'lesson_id':LID,'id':'source-index','title':'回到原片與完整論文','url':f'#/lesson/{LID}?section=source-index'}]
    page_index.append({'source_id':SID,'page':pg['page'],'title':titles[pg['page']-1],'image':pg['image'],
                       'reader':READER+f'#{SID}-page-{pg["page"]}','full_text_read':True,'section_refs':refs,'primary_section':refs[0]})
save(f'sources/notes/{P}-antispoof-page-index.json',page_index)

wh=''
for w in worked:
    wh+=f'<section id="{w["id"]}"><h3>{escape(w["title"])}</h3>'+w['prompt']+'<details><summary>展開完整演算</summary>'+w['answer']+'</details>'+p(f'<a href="#/lesson/{LID}?section={w["section_id"]}">回到對應講解</a>')+'</section>'
worked_section={'id':'worked-examples','title':'六題完整演算：輸入、梯度、濾波與訓練','html':wh,'source_refs':[x for w in worked for x in w['source_refs']]}
lh=p('兩本Notebook都列出六題的完整初值、中間表與四張圖。從預設版的target=1開始看PGD，再開改參數版看target=0；濾波矩陣、混合訓練與成本計算也都有可改的輸入。')
lh+=p(f'<a href="notebooks/{LID}.ipynb">預設版Notebook</a> · <a href="notebooks/{LID}-custom.ipynb">改參數版Notebook</a> · <a href="{LAB}/README-antispoof.md">執行與改參數</a> · <a href="{LAB}/antispoof-equations.md">完整方程</a>')
captions={'pgd-direction':'九格小例的PGD：左側追真人機率，中間比較目標CE下降更新與加號候選，右側追投影後的最大絕對擾動。',
          'three-filters':'同一張5×5特徵矩陣，依序經mean、Gaussian與median的valid濾波；四圖使用同一色階，各格另標實際值。',
          'filter-aware-gradient':'左側把三種輸入放進原分類器與含濾波的管線；右側比較w與Sᵀw，接回輸入梯度的變化。',
          'adversarial-training':'左側追每輪clean、adversarial與混合loss，以及同批資料更新後的loss；右側列四個參數的完整更新軌跡。'}
for name,caption in captions.items():lh+=fig(f'{LAB}/antispoof/figures/default/{name}.png',caption)
lab_section={'id':'recompute-lab','title':'改一格輸入，再把整條路徑跑一次','html':lh,'source_refs':[]}
th=p('十個時段涵蓋完整原片。原播放器把實驗設定接在對抗訓練段內，也把短暫VGG結果接在SENet段內，這裡依實際內容列出入口。')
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
draft={'id':LID,'title':'反偽造模型也會判錯：從PGD到濾波與對抗訓練','subtitle':'ICASSP 2020論文分享 · Haibin Wu',
       'summary':'先把輸入梯度、符號與投影逐格算完，再把三種濾波接進分類器，跑完clean/adv交替訓練。保留SENet與VGG全部原表數字，以及原片的聆聽觀察與實驗脈絡。',
       'minutes':105,'keywords':['ASV','anti-spoofing','PGD','adversarial training','spatial smoothing','SENet','VGG'],
       'level':'進階','prerequisites':[],'related':['asr-word-embedding-2020','worse-wer-better-bleu-2020'],'topic':'語音與音訊',
       'routes':['foundations','train-small-model'],'status':'ready','updated':'2026-11-23','sources':cards,
       'sections':body+[worked_section,lab_section,time_section,source_section],'exercises':exercises}
save(f'sources/drafts/{LID}.json',draft)

reader_path=ROOT/READER;reader=reader_path.read_text(encoding='utf-8')
reader=re.sub(r'<!-- BEGIN antispoof -->.*?<!-- END antispoof -->','',reader,flags=re.S)
reader=re.sub(r'<!-- NAV antispoof -->.*?<!-- END NAV antispoof -->','',reader,flags=re.S)
nav='<!-- NAV antispoof -->'+''.join('<a href="#'+c['reader'].split('#')[-1]+'">'+escape(c['label']+'：'+c['title'])+'</a>' for c in cards if c.get('reader'))+'<!-- END NAV antispoof -->'
reader=reader.replace('</nav>',nav+'</nav>',1)
frames=read(f'sources/frames/{VID}.json')['frames']
frames+= [{'seconds':s,'path':f'assets/frames/{VID}/frame-exact-{s}.webp'} for s in [728,732,736]]
content=['<!-- BEGIN antispoof -->',f'<section id="video-{VID}"><h2>反偽造防禦：完整原片與關鍵幀</h2><p><a href="../../#/lesson/{LID}?section=source-index">返回講義</a> · <a href="../../sources/video/{VID}.mp4">播放已保存原片</a></p></section>']
for fr in sorted(frames,key=lambda x:x['seconds']):
    t=float(fr['seconds']);row=next((x for x in video_index if x['start']<=t<x['end']),video_index[-1])
    content.append(f'<section id="video-{VID}-{int(t*1000)}"><h3>{int(t)//60}:{int(t)%60:02d} · {escape(row["title"])}</h3><img src="../../{fr["path"]}" alt="反偽造原片{t:g}秒完整畫面" loading="lazy"><p>'+' · '.join(f'<a href="../../{x["url"]}">{escape(x["title"])}</a>' for x in row['section_refs'])+'</p></section>')
for pg in page_index:
    n=pg['page'];content.append(f'<section id="{SID}-page-{n}"><h2>反偽造防禦原論文 · 第{n}頁</h2><h3>{escape(pg["title"])}</h3><img src="../../{pg["image"]}" alt="{escape(pg["title"],quote=True)}" loading="lazy"><p>'+' · '.join(f'<a href="../../{x["url"]}">{escape(x["title"])}</a>' for x in pg['section_refs'])+f'</p><details><summary>原頁文字</summary><pre>{escape(pages[n-1]["text"])}</pre></details></section>')
content.append('<!-- END antispoof -->');reader=reader.replace('</main>',''.join(content)+'</main>',1);reader_path.write_text(reader,encoding='utf-8')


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
save(f'sources/notes/{P}-antispoof-assembly.json',report);print(json.dumps(report,ensure_ascii=False))
