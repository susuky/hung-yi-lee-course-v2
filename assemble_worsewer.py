from lesson_common import *
from datetime import datetime, timezone
from html.parser import HTMLParser

LID = 'worse-wer-better-bleu-2020'
VID = 'OybkIdSNKSc'
READER = f'assets/readers/{P}-sources.html'
LAB = 'assets/labs/conference_asr_separation_2020'

def read(name):
    return json.loads((ROOT/name).read_text(encoding='utf-8'))

body = read(f'sources/notes/{P}-worsewer-body.json')
worked = read(f'sources/notes/{P}-worsewer-worked-problems.json')
exercises = read(f'sources/notes/{P}-worsewer-exercises.json')
video_index = read(f'sources/notes/{P}-worsewer-video-index.json')
by_id = {s['id']:s for s in body}

def ref(s):
    return {'lesson_id':LID,'id':s['id'],'title':s['title'],
            'url':f'#/lesson/{LID}?section={s["id"]}'}

source_defs = [
    ('worse-wer-bleu-acl2020','Worse WER, but Better BLEU? Leveraging Word Embedding as Intermediate in Multitask End-to-End Speech Translation',
     'https://aclanthology.org/2020.acl-main.533.pdf',2020,6,
     'ACL 2020 正式會議版，5998–6003頁。全文6頁、全部5張結果表與架構圖已讀。',list(range(1,7))),
    ('bleu-acl2002','BLEU: a Method for Automatic Evaluation of Machine Translation',
     'https://aclanthology.org/P02-1040.pdf',2002,8,
     '原論文第1–5頁：截斷n-gram、語料層級計分、長度懲罰與幾何平均。',list(range(1,6))),
    ('muse-iclr2018','Word Translation Without Parallel Data',
     'https://arxiv.org/pdf/1710.04087v3',2018,14,
     'ICLR 2018／arXiv v3，第1–5頁已讀；本篇使用第3–4頁的Procrustes與CSLS。',list(range(1,6))),
]
cards = [{
    'id':'hylee-publications','title':'李宏毅實驗室論文目錄','label':'官方研究目錄',
    'kind':'website','year':2020,'url':'https://speech.ee.ntu.edu.tw/~hylee/publication.php',
    'read':'2020年論文清單列出本篇ACL研究及作者。','section_refs':[ref(body[0])]}
]
cards.append({'id':f'video-{VID}','title':'[ACL 2020] Worse WER, but Better BLEU? (Speaker: Shun-Po Chuang)',
              'label':'完整原片','kind':'video','year':2020,'url':f'https://www.youtube.com/watch?v={VID}',
              'video_id':VID,'duration_seconds':404.120091,'upload_date':'2020-07-15',
              'local_path':f'sources/video/{VID}.mp4','reader':READER+f'#video-{VID}',
              'transcript_record':f'sources/notes/20261123-remaining-channel-full-{VID}-stt.json',
              'frames_manifest':f'sources/frames/{VID}.json',
              'reading_record':f'sources/notes/{P}-worsewer-source-reading.json',
              'read':'兩段完整口述、三張候選幀總覽與16張原尺寸關鍵幀已讀。',
              'section_refs':[ref(s) for s in body if any(r['source']==f'video-{VID}' for r in s['source_refs'])]})
page_index=[]
page_titles={
 'worse-wer-bleu-acl2020':['翻譯目標與詞向量動機','三角模型、CD與CS目標','訓練設定與全部BLEU結果','空間幾何、詞彙檢索、WER與後續提案','參考文獻','SE模型與兩種文字語料的比較'],
 'bleu-acl2002':['自動翻譯評估與多參考答案','截斷n-gram精確率','語料加總與不同n-gram階數','短句與長度懲罰','BLEU公式與人工評分實驗'],
 'muse-iclr2018':['跨語言詞向量對齊','監督式映射與對抗訓練','正交Procrustes與CSLS','近鄰校正與實驗設定','詞彙翻譯與句子檢索結果']}
for sid,title,url,year,n,read_text,read_pages in source_defs:
    sections=[s for s in body if any(r['source']==sid for r in s['source_refs'])]
    card={'id':sid,'title':title,'label':'原論文' if sid=='worse-wer-bleu-acl2020' else '公式原典',
          'kind':'pdf','year':year,'url':url,'local_path':f'sources/papers/{P}-{sid}.pdf',
          'reader':READER+f'#{sid}-page-1','pages':n,'text_path':f'sources/text/{P}-{sid}.json',
          'read':read_text,'read_pages':read_pages,'section_refs':[ref(s) for s in sections],
          'reading_record':f'sources/notes/{P}-worsewer-source-reading.json'}
    cards.append(card)
    pages=read(card['text_path'])
    for pg in pages:
        actual=[s for s in sections if any(r.get('page')==pg['page'] and r['source']==sid for r in s['source_refs'])]
        refs=[ref(s) for s in actual] or [{'lesson_id':LID,'id':'source-index','title':'回到原片與原典','url':f'#/lesson/{LID}?section=source-index'}]
        title_list=page_titles[sid]
        page_index.append({'source_id':sid,'page':pg['page'],'title':title_list[pg['page']-1] if pg['page']<=len(title_list) else f'原論文第{pg["page"]}頁',
                           'image':pg['image'],'reader':READER+f'#{sid}-page-{pg["page"]}',
                           'full_text_read':pg['page'] in read_pages,'section_refs':refs,'primary_section':refs[0]})
save(f'sources/notes/{P}-worsewer-source-cards.json',cards)
save(f'sources/notes/{P}-worsewer-page-index.json',page_index)

worked_html=''
for w in worked:
    worked_html+=f'<section id="{w["id"]}"><h3>{escape(w["title"])}</h3>'+w['prompt']+'<details><summary>展開完整演算</summary>'+w['answer']+'</details>'+p(f'<a href="#/lesson/{LID}?section={w["section_id"]}">回到對應講解</a>')+'</section>'
worked_section={'id':'worked-examples','title':'六題完整演算：從逐字比對做到詞向量對齊','html':worked_html,
                'source_refs':[r for w in worked for r in w['source_refs']]}

lab_html=p('先開預設版，六題的輸入、每個中間矩陣與答案都已列好。再開改參數版，看更換句子、溫度、來源損失權重與對齊資料之後，結果如何跟著改。')
lab_html+=p('<a href="notebooks/worse-wer-better-bleu-2020.ipynb">預設版 Notebook</a> · <a href="notebooks/worse-wer-better-bleu-2020-custom.ipynb">改參數版 Notebook</a> · <a href="'+LAB+'/README-worsewer.md">執行與改參數</a>')
captions={
 'cosine-head':'同一個投影初值，分別做一次CD與CS更新。箭頭追蹤輸出向量，右側比較各自目標在更新前後的數值。',
 'temperature':'固定四個cosine分數，只改溫度。小溫度把機率集中到原本分數最高的meal；正值溫度保留原有排名。',
 'triangle-gradients':'上排是兩組attention與一次共同更新；下排把來源狀態收到的辨識梯度、翻譯梯度與兩者總和逐格排在一起。',
 'procrustes':'已知配對0–2用來求映射，3–5留作檢索評估。左圖顯示原來兩個空間的方向差異，右圖顯示同一個正交映射套到所有六點。'}
for name,caption in captions.items():
    lab_html+=fig(f'{LAB}/worsewer/figures/default/{name}.png',caption)
lab_section={'id':'recompute-lab','title':'改一個參數，重算整條路徑','html':lab_html,'source_refs':[]}
time_html=p('時間表涵蓋原片從開頭到404.120091秒；點主題可回到對應講解。')
time_html+='<div class="table-scroll"><table><thead><tr><th>原片區間</th><th>主題</th><th>講義入口</th></tr></thead><tbody>'
for row in video_index:
    a,b=row['start'],row['end']
    time_html+=f'<tr><td><a href="https://www.youtube.com/watch?v={VID}&amp;t={int(a)}s">{int(a)//60}:{int(a)%60:02d}–{int(b)//60}:{int(b)%60:02d}</a></td><td>{escape(row["title"])}</td><td>'+ '、'.join(f'<a href="{x["url"]}">{escape(x["title"])}</a>' for x in row['section_refs'])+'</td></tr>'
time_html+='</tbody></table></div>'
time_section={'id':'video-time-index','title':'依原片時間回看','html':time_html,'source_refs':[]}
source_html=p(f'<a href="{READER}">打開原片關鍵幀與逐頁原典</a>。每張原頁下方都有返回講義的入口。')
for c in cards:
    source_html+='<h3>'+escape(c['title'])+'</h3>'+p(c['read'])+p(f'<a href="{c["url"]}">原始來源</a>'+ (f' · <a href="{c["local_path"]}">已保存檔案</a>' if c.get('local_path') else '')+(f' · <a href="{c["reader"]}">逐頁閱讀</a>' if c.get('reader') else ''))
source_section={'id':'source-index','title':'回到原片與原典','html':source_html,'source_refs':[]}
draft={'title':'字聽錯更多，翻譯卻更好？從WER、BLEU走到詞向量與三角模型',
       'subtitle':'ACL 2020論文分享 · Shun-Po Chuang',
       'summary':'沿原片的food／foot例子，逐步看懂固定詞向量、cosine-softmax、兩條attention與聯合梯度。原論文五張結果表全部展開，再實算WER、BLEU、Procrustes與CSLS。',
       'minutes':100,'keywords':['speech translation','WER','BLEU','word embedding','cosine softmax','triangle model','CSLS','Procrustes'],
       'id':LID,'level':'進階','prerequisites':[],'related':[],'topic':'語音與音訊','routes':['foundations','train-small-model'],
       'status':'ready','updated':'2026-11-23','sources':cards,
       'sections':body+[worked_section,lab_section,time_section,source_section],'exercises':exercises}
save(f'sources/drafts/{LID}.json',draft)

css='''body{margin:0;font-family:system-ui,"Microsoft JhengHei",sans-serif;line-height:1.7;color:#162c36;background:#f4f6f7}main{max-width:1100px;margin:auto;padding:20px}h1{font-size:1.7rem}section{background:white;border-radius:12px;padding:16px;margin:20px 0;scroll-margin-top:12px}a{color:#086879;overflow-wrap:anywhere}img{display:block;width:100%;height:auto;cursor:zoom-in}nav{display:flex;flex-wrap:wrap;gap:10px}details{margin-top:12px}pre{white-space:pre-wrap;overflow-wrap:anywhere}dialog{border:0;padding:0;max-width:98vw;max-height:96vh;width:96vw}dialog::backdrop{background:#000b}.controls{display:flex;gap:8px;padding:10px;position:sticky;top:0;background:white}.view{overflow:auto;max-height:85vh;text-align:center}.view img{margin:auto;width:100%;max-width:100%;cursor:auto}.view.native img{width:auto;max-width:none}button{font:inherit;padding:8px 12px;cursor:pointer}button:focus-visible,a:focus-visible{outline:3px solid #c67815}small{color:#47606b}'''
reader=['<!doctype html><html lang="zh-Hant"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>原片與原典｜WER、BLEU與詞向量</title><style>'+css+'</style><main>',
        '<h1>原片與原典</h1><p><a href="../../#/lesson/'+LID+'?section=source-index">返回講義</a></p><nav>']
for c in cards:
    if c.get('reader'):reader.append('<a href="#'+c['reader'].split('#')[-1]+'">'+escape(c['label']+'：'+c['title'])+'</a>')
reader.append('</nav><section id="video-'+VID+'"><h2>完整原片與關鍵幀</h2><p><a href="../../sources/video/'+VID+'.mp4">播放已保存原片</a></p></section>')
frames=read(f'sources/frames/{VID}.json')['frames']
frames+= [{'path':f'assets/frames/{VID}/frame-exact-{t}.webp','seconds':t} for t in [286,290,292]]
for f in sorted(frames,key=lambda x:x['seconds']):
    sec=float(f['seconds']); row=next((x for x in video_index if x['start']<=sec<x['end']),video_index[-1])
    reader.append(f'<section id="video-{VID}-{int(sec*1000)}"><h3>{int(sec)//60}:{int(sec)%60:02d} · {escape(row["title"])}</h3><img src="../../{f["path"]}" alt="原片{sec:g}秒的完整畫面" loading="lazy"><p>'+ ' · '.join(f'<a href="../../{x["url"]}">{escape(x["title"])}</a>' for x in row['section_refs'])+'</p></section>')
for page in page_index:
    sid=page['source_id']; pg=page['page']; meta=next(c for c in cards if c['id']==sid)
    text=read(meta['text_path'])[pg-1]['text']
    reader.append(f'<section id="{sid}-page-{pg}"><h2>{escape(meta["title"])} · 第{pg}頁</h2><h3>{escape(page["title"])}</h3><img src="../../{page["image"]}" alt="{escape(page["title"],quote=True)}" loading="lazy"><p>'+ ' · '.join(f'<a href="../../{x["url"]}">{escape(x["title"])}</a>' for x in page['section_refs'])+f'</p><details><summary>原頁文字</summary><pre>{escape(text)}</pre></details></section>')
reader.append('''</main><dialog id="viewer"><div class="controls"><button id="fit">符合畫面</button><button id="native">原尺寸</button><button id="close">返回原頁</button></div><div class="view"><img alt=""></div></dialog><script>const d=document.querySelector('#viewer'),v=d.querySelector('.view'),im=v.querySelector('img');let trigger;document.querySelectorAll('main img').forEach(x=>{x.tabIndex=0;x.addEventListener('click',()=>{trigger=x;im.src=x.src;im.alt=x.alt;v.classList.remove('native');d.showModal()});x.addEventListener('keydown',e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();x.click()}})});document.querySelector('#fit').onclick=()=>v.classList.remove('native');document.querySelector('#native').onclick=()=>{v.classList.add('native');requestAnimationFrame(()=>v.scrollLeft=(v.scrollWidth-v.clientWidth)/2)};document.querySelector('#close').onclick=()=>d.close();d.addEventListener('close',()=>trigger?.focus());</script></html>''')
(ROOT/READER).parent.mkdir(parents=True,exist_ok=True)
(ROOT/READER).write_text(''.join(reader),encoding='utf-8')

class Scan(HTMLParser):
    def __init__(self):super().__init__();self.ids=set();self.links=[];self.images=[]
    def handle_starttag(self,tag,attrs):
        a=dict(attrs)
        if 'id' in a:self.ids.add(a['id'])
        if 'href' in a:self.links.append(a['href'])
        if tag=='img' and a.get('src'):self.images.append(a['src'])
scan=Scan()
for s in draft['sections']:scan.ids.add(s['id']);scan.feed(s['html'])
readscan=Scan();readscan.feed(''.join(reader))
errors=[]
for h in scan.links:
    if h.startswith(f'#/lesson/{LID}?section=') and h.split('section=')[1] not in scan.ids:errors.append(h)
    if h.startswith(READER+'#') and h.split('#',1)[1] not in readscan.ids:errors.append(h)
for q in exercises:
    if q['section_id'] not in scan.ids:errors.append(q['id'])
assert not errors,errors
save(f'sources/notes/{P}-worsewer-assembly.json',{'status':'PASS','draft':f'sources/drafts/{LID}.json','body_sections':len(body),'total_sections':len(draft['sections']),
     'mc':len(exercises),'worked':len(worked),'figures':len(scan.images),'source_cards':len(cards),'pdf_pages':len(page_index),'video_segments':len(video_index),
     'reader_images':len(readscan.images),'local_semantic_anchor_errors':errors,'note':'檔案實體與手機版面另外以Windows成品檢查。'})
print(json.dumps({'sections':len(draft['sections']),'figures':len(scan.images),'pages':len(page_index),'reader_images':len(readscan.images)},ensure_ascii=False))
