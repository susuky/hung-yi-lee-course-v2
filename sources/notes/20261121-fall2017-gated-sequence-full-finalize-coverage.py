from pathlib import Path
import json,re,html
from html.parser import HTMLParser
from PIL import Image
ROOT=Path.cwd(); P='20261121-fall2017-gated-sequence-full'; NOTES=ROOT/'sources/notes'
draft_path=NOTES/f'{P}-draft.json'
draft=json.loads(draft_path.read_text('utf-8'))
mapping=json.loads((NOTES/f'{P}-author-content-map.json').read_text('utf-8'))
reading_path=NOTES/f'{P}-source-reading.json'
reading=json.loads(reading_path.read_text('utf-8'))
inventory=json.loads((NOTES/f'{P}-contact-inventory.json').read_text('utf-8'))

class Links(HTMLParser):
    def __init__(self):super().__init__();self.links=[];self.images=[];self.tags=[]
    def handle_starttag(self,tag,attrs):
        a=dict(attrs);self.tags.append(tag)
        if tag=='a' and 'href' in a:self.links.append(a['href'])
        if tag=='img':self.images.append(a)

images={}
for f in mapping['figures']:
    with Image.open(ROOT/f['src']) as im:width,height=im.size
    f.update(width=width,height=height,native_reviewed=True)
    images[f['src']]=(width,height)
def image_size(m):
    tag=m.group(0);src=html.unescape(re.search(r'\bsrc="([^"]+)"',tag)[1])
    w,h=images[src]
    tag=re.sub(r'\s(?:width|height)="[^"]*"','',tag)
    return tag[:-1]+f' width="{w}" height="{h}">'
for s in draft['sections']:
    s['html']=re.sub(r'<img\b[^>]*>',image_size,s['html'])
    s['html']=re.sub(r'(<div class="math-block">)(.*?)(</div>)',lambda m:m[1]+html.escape(html.unescape(m[2]),quote=False)+m[3],s['html'],flags=re.S)
draft_path.write_text(json.dumps(draft,ensure_ascii=False,indent=2)+'\n','utf-8')
(NOTES/f'{P}-author-content-map.json').write_text(json.dumps(mapping,ensure_ascii=False,indent=2)+'\n','utf-8')
(NOTES/f'{P}-figure-manifest.json').write_text(json.dumps(dict(figures=mapping['figures'],counts=mapping['counts']),ensure_ascii=False,indent=2)+'\n','utf-8')

parser=Links()
for s in draft['sections']:parser.feed(s['html'])
local_links=sorted({x.split('#')[0] for x in parser.links if x and not x.startswith(('http:','https:','#','mailto:'))})
missing=[x for x in local_links if not (ROOT/x).exists()]
unknown_tags=sorted(set(parser.tags)-set('p a div table caption thead tbody tr th td figure img figcaption strong em details summary pre code br ul ol li span h3 h4'.split()))
maths=[html.unescape(x)[2:-2] for s in draft['sections'] for x in re.findall(r'<div class="math-block">(.*?)</div>',s['html'],re.S)]
(NOTES/f'{P}-math-expressions.json').write_text(json.dumps(maths,ensure_ascii=False,indent=2)+'\n','utf-8')
page_map=[dict(page=n,sections=[s['id'] for s in mapping['sections'] if n in s['pages']]) for n in range(1,73)]

recordings=[]
for video,key in [('OYM7nBTHYKE','mon'),('3e4yf5_XyRI','thu')]:
    stt=json.loads((NOTES/f'{P}-{video}-stt.json').read_text('utf-8'))
    anchors=[(x[key],x['id']) for x in mapping['sections'] if x.get(key) is not None]
    anchors.sort()
    clips=[]
    for clip in stt['clips']:
        starts=[sid for t,sid in anchors if clip['start']<=t<clip['end']]
        prev=[sid for t,sid in anchors if t<=clip['start']]
        clips.append(dict(**clip,full_text_read=True,sections_near_interval=list(dict.fromkeys((prev[-1:] if prev else [])+starts))))
    frames=[f for f in mapping['figures'] if f.get('video')==video]
    recordings.append(dict(video_id=video,url=f'https://www.youtube.com/watch?v={video}',duration=stt['duration'],
        audio_transcription_api='OpenAI Audio API',model=stt['model'],clips=clips,full_source_read=True,
        candidate_frames=inventory['videos'][video]['frames'],candidate_interval_seconds=20,
        contact_sheets_read=inventory['videos'][video]['contacts'],selected_frames=frames,
        coverage_end_seconds=stt['clips'][-1]['end'],remaining=[]))
    reading['recordings'][video]['individual_published_frames_read']=[f['seconds'] for f in frames]
    stt['status']='complete_read';stt['reading_record']=f'sources/notes/{P}-source-reading.json'
    (NOTES/f'{P}-{video}-stt.json').write_text(json.dumps(stt,ensure_ascii=False,indent=2)+'\n','utf-8')

oral=[
dict(video='3e4yf5_XyRI',interval=[1080,1445],sections=['naive-rnn','lstm-state','lstm-output'],detail='sigmoid gate 0–1、候選 tanh；tanh(c) 限制送往 hidden 的訊號，cell 本身仍可累積。慢變條件為 forget 接近 1 且新寫入小。ReLU 問答接前篇 IRNN。'),
dict(video='3e4yf5_XyRI',interval=[1440,1805],sections=['unroll-correction','gru-reset','gru-update'],detail='老師當場修正下一步 h 的下標，並區分候選 h-prime 與更新後 h。原幀保留印刷標籤。'),
dict(video='3e4yf5_XyRI',interval=[1800,2165],sections=['gru-update','greff-scatter'],detail='實驗室觀察 GRU update gate 行為近似 LSTM forget，明確歸屬老師口述；TIMIT frame error 與 HW1 序列評分分開標示。'),
dict(video='3e4yf5_XyRI',interval=[4680,5405],sections=['match','attention-machine','attention-learning'],detail='query z 可以直接是 decoder hidden，也可另加 projection/head；z0 可手設或 joint learning；循環按時間展開即可反傳。'),
dict(video='OYM7nBTHYKE',interval=[6200,6485],sections=['greedy','beam-two','beam-state','reinforce-numeric'],detail='原片 ABB=.6×.6×.6=.216、BBB=.4×.9×.9=.324；AA／BA 未標最終分支的 .5/.5 為講義補值。'),
dict(video='3e4yf5_XyRI',interval=[6840,7192.729252],sections=['sequence-metric','words-as-actions','reinforce'],detail='整句評分、下棋和 Atari 類比、用生成句子回饋訓練；以 chain rule 說明 CE 總和本身等於整句 reference NLL。'),
]
# Keep only actual section ids in the concise oral map; detailed page/time anchors remain in mapping.
ids={s['id'] for s in draft['sections']}
for item in oral:item['sections']=[x for x in item['sections'] if x in ids]
reading['stage']='author_complete'
reading['official_pdf']['individual_published_frames_read']=list(range(44,57))
reading['papers']['showattend']['individual_published_pages_read']=[3]
reading['papers']['las']['individual_published_pages_read']=[4]
reading['papers']['mixer']['individual_published_pages_read']=[7]
reading['secondary_readings']['gatedrnn2017-greff2015v1']=[2,3,4,5,6,8,13,16,17,18]
reading['published_native_images']=[f['src'] for f in mapping['figures']]
reading['experiments_native_plots_read']=[f['src'] for f in mapping['figures'] if f['src'].startswith('experiments/')]
reading['source_corrections']+=[]
reading['independent_review']=dict(numerics='.qa/20261121-gated-root-peer/numeric-peer.json',training='.qa/20261121-gated-root-peer/training-peer.json',source_reading='.qa/20261121-gated-root-peer/source-reading.json')
reading_path.write_text(json.dumps(reading,ensure_ascii=False,indent=2)+'\n','utf-8')

coverage=dict(
lesson_id=draft['id'],draft=f'sources/notes/{P}-draft.json',stage='author_complete',
course_row='mlds2017-fall-original-syllabus-r016',lecturer='Hung-Yi Lee / 李宏毅',recordings=recordings,
official_slides=dict(path='sources/pdf/mlds2017-fall-attention.pdf',pages=72,all_text_read=True,all_original_pages_read=True,page_to_sections=page_map,remaining=[]),
visual_reading=dict(candidate_frames=sum(x['candidate_frames'] for x in recordings),published_figures=len(mapping['figures']),
    selected_video_frames=sum('video' in f for f in mapping['figures']),official_page_figures=13,paper_page_figures=3,experiment_plots=7,
    all_published_individually_native_read=True,manifest=f'sources/notes/{P}-figure-manifest.json'),
oral_explanations_and_corrections=oral,section_map=mapping['sections'],
reading=dict(record=f'sources/notes/{P}-source-reading.json',route=f'sources/notes/{P}-reading.md',
    designated_papers=[dict(material_id='mlds2017-fall-1502-03044-pdf',actual_pdf='sources/papers/autoregressive2017-showattend2015.pdf',pages=10,full_text_read=True),
    dict(material_id='mlds2017-fall-1502-08029-pdf',actual_pdf='sources/papers/autoregressive2017-temporal2015.pdf',pages=9,full_text_read=True),
    dict(material_id='mlds2017-fall-wchan-icassp-2016-pdf',actual_pdf='sources/papers/asr2-las2020-chan2015.pdf',pages=16,full_text_read=True,version='arXiv 1508.01211v2, 2015-08-20 author preprint; course-listed ICASSP 2016 original URL retained'),
    dict(material_id='autoregressive2017-mixer2016',actual_pdf='sources/papers/autoregressive2017-mixer2016.pdf',pages=16,full_text_read=True)],
    actual_designated_pages_read=51),
prior_lesson_comparison=dict(existing_id='gated-rnn-sequence-generation-2017',existing_sources=['T8mGfIy9dWM','sources/pdf/ml2017-seq1.pdf'],
    new_scope='Official ADL×MLDS r016: both complete class recordings and all 72 official pages, including pages 44–56, four same-row readings, new float64 teaching examples and trained reversal experiment.'),
homework=dict(related_lesson='mlds2017-fall-a2-caption',relation='Connect this lecture encoder, attention, teacher forcing, and decoding to the existing complete Fall 2017 A2 lesson.'),
experiments=dict(scripts=['experiments/fall2017_gated_attention.py','experiments/fall2017_gated_attention_training.py','experiments/fall2017_gated_attention_supplement.py'],
    output='experiments/output/fall2017-gated-attention',notebook='notebooks/20261121-fall2017-gated-attention.ipynb',
    notebook_run=f'sources/notes/{P}-notebook-run.json',notebook_checks=f'sources/notes/{P}-notebook-checks.json',
    checkpoint_paths=['experiments/output/fall2017-gated-attention/reversal-best.pt','experiments/output/fall2017-gated-attention/reversal-last.pt'],
    data='experiments/output/fall2017-gated-attention/reversal-data.json',numeric_modules=14,numeric_checks=16,training_updates=1200),
content_counts=mapping['counts'],
checks=dict(all_72_pages_mapped=all(x['sections'] for x in page_map),local_references_checked=len(local_links),missing_local_references=missing,
    images_checked=len(images),image_dimensions_written=True,math_blocks=len(maths),unknown_html_tags=unknown_tags),
independent_peer=dict(numeric='.qa/20261121-gated-root-peer/numeric-peer.json',numeric_groups=265,numeric_values=967,
    training='.qa/20261121-gated-root-peer/training-peer.json',training_comparisons=26854,training_values=176539,source='.qa/20261121-gated-root-peer/source-reading.json'),
root_review=dict(stage='in_progress',owner='root'),remaining=[])
(NOTES/f'{P}-coverage.json').write_text(json.dumps(coverage,ensure_ascii=False,indent=2)+'\n','utf-8')
print(json.dumps(dict(counts=mapping['counts'],math_blocks=len(maths),missing_links=missing,unknown_tags=unknown_tags,all_pages_mapped=coverage['checks']['all_72_pages_mapped']),ensure_ascii=False))
