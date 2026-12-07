from lesson_common import *
from html.parser import HTMLParser
import re

LID = 'asr-word-embedding-2020'
VID = '1j46kdawA4Q'
SID = 'asr-embedding-icassp2020'
READER = f'assets/readers/{P}-sources.html'
LAB = 'assets/labs/conference_asr_separation_2020'


def read(path):
    return json.loads((ROOT / path).read_text(encoding='utf-8'))


body = read(f'sources/notes/{P}-asr-embedding-body.json')
worked = read(f'sources/notes/{P}-asr-embedding-worked-problems.json')
exercises = read(f'sources/notes/{P}-asr-embedding-exercises.json')
by_id = {s['id']: s for s in body}


def ref(s):
    return {'lesson_id': LID, 'id': s['id'], 'title': s['title'],
            'url': f'#/lesson/{LID}?section={s["id"]}'}


groups = [
    (0, 17, '研究問題與方法預告', ['more-text-for-recognition']),
    (17, 72, '額外文字如何流入語音模型', ['more-text-for-recognition', 'text-to-embedding-to-asr']),
    (72, 158, '詞向量的三個理由與one-hot目標', ['why-off-the-shelf-embeddings', 'the-how-one-hot-target']),
    (158, 202, '先試直接預測向量，再保留分類頭', ['direct-vector-target-tried-first']),
    (202, 292, '兩個頭、cosine正則與訓練時機', ['one-state-two-targets', 'fixed-table-trainable-projection', 'minus-cosine-or-one-minus-cosine', 'cosine-gradient-bends-the-vector', 'through-both-projection-layers', 'two-gradients-meet-at-h', 'regularization-at-training-time']),
    (292, 383, 'cosine-softmax、機率融合與聯合目標', ['turn-all-cosines-into-probabilities', 'temperature-with-five-thousand-words', 'mix-probability-distributions', 'mixing-logs-changes-the-answer', 'fusion-keeps-the-vector-objective', 'responsibility-of-each-branch', 'one-fused-step-in-full']),
    (383, 480, '高資源設定與第一組結果', ['four-sixty-plus-five-hundred', 'the-full-acoustic-model-settings', 'high-resource-slide-results', 'all-forty-high-resource-values']),
    (480, 603, '高資源比較續篇、LM與低資源實驗', ['external-language-model-alongside-fusion', 'skipgram-cbow-and-contextual-bert', 'bert-targets-and-future-context', 'rounding-and-relative-improvement', 'regularization-and-lm-together', 'low-resource-three-methods', 'one-percentage-point-in-the-slide']),
    (603, 668.920454, '結論、額外成本與程式入口', ['two-ways-to-use-the-same-text', 'count-the-added-head', 'follow-the-authors-code-entry']),
]
acq = read(f'sources/notes/20261123-remaining-channel-full-{VID}-acquisition.json')['videos'][VID]
clips = read(f'sources/notes/20261123-remaining-channel-full-{VID}-stt.json')
video_index = []
for index, (start, end, title, ids) in enumerate(groups):
    video_index.append({'video_id': VID, 'start': start, 'end': end, 'title': title,
                        'original_player_title': acq['metadata']['chapters'][index]['title'],
                        'source_path': f'sources/video/{VID}.mp4',
                        'transcript_record': f'sources/notes/20261123-remaining-channel-full-{VID}-stt.json',
                        'section_refs': [ref(by_id[sid]) for sid in ids],
                        'primary_section': ref(by_id[ids[0]]),
                        'basis': '完整口述、播放器章節與已讀原尺寸影格對照。' +
                        ('播放器把480秒起標成Low-Resource；480、500、520秒仍在高資源比較，540秒已轉低資源。本列保留整段並列明兩種內容。' if start == 480 else '')})
save(f'sources/notes/{P}-asr-embedding-video-index.json', video_index)

cards = [
    {'id': 'hylee-publications', 'title': '李宏毅實驗室論文目錄', 'label': '官方研究目錄',
     'kind': 'website', 'year': 2020, 'url': 'https://speech.ee.ntu.edu.tw/~hylee/publication.php',
     'read': '2020年清單列出本篇ICASSP論文與作者。', 'section_refs': [ref(body[0])]},
    {'id': f'video-{VID}', 'title': acq['metadata']['title'], 'label': '完整原片',
     'kind': 'video', 'year': 2020, 'url': f'https://www.youtube.com/watch?v={VID}',
     'video_id': VID, 'duration_seconds': 668.920454, 'upload_date': '2020-05-04',
     'local_path': f'sources/video/{VID}.mp4', 'reader': READER + f'#video-{VID}',
     'transcript_record': f'sources/notes/20261123-remaining-channel-full-{VID}-stt.json',
     'frames_manifest': f'sources/frames/{VID}.json',
     'reading_record': f'sources/notes/{P}-asr-embedding-source-reading.json',
     'read': '兩段完整口述、四張候選幀總覽與19張採用原尺寸影格全讀；原片以程式入口與致謝結束。',
     'section_refs': [ref(s) for s in body if any(r['source'] == f'video-{VID}' for r in s['source_refs'])]},
    {'id': SID, 'title': 'Sequence-to-Sequence Automatic Speech Recognition with Word Embedding Regularization and Fused Decoding',
     'label': '完整原論文', 'kind': 'pdf', 'year': 2020, 'url': 'https://arxiv.org/pdf/1910.12740v2',
     'local_path': f'sources/papers/{P}-{SID}.pdf', 'reader': READER + f'#{SID}-page-1',
     'pages': 5, 'text_path': f'sources/text/{P}-{SID}.json', 'read_pages': [1, 2, 3, 4, 5],
     'read': 'arXiv v2，2020年2月5日。全文與五張原頁全讀；Eq.1–8、兩個完整結果表與原片逐段對照。',
     'reading_record': f'sources/notes/{P}-asr-embedding-source-reading.json',
     'section_refs': [ref(s) for s in body if any(r['source'] == SID for r in s['source_refs'])]},
    {'id': 'asr-embedding-official-code', 'title': '作者的End-to-end-ASR-Pytorch程式入口',
     'label': '作者程式說明', 'kind': 'website', 'year': 2020,
     'url': 'https://github.com/Alexander-H-Liu/End-to-end-ASR-Pytorch',
     'local_path': 'sources/code/asr-embedding-2020/README.md',
     'reader': READER + '#asr-embedding-code-readme',
     'reading_record': f'sources/notes/{P}-asr-embedding-code-source.json',
     'read': '完整README已讀，沿其中CSV測試結果、訓練設定與eval.py入口說明操作流程。保存的是本次讀到的master README。',
     'section_refs': [ref(by_id['follow-the-authors-code-entry'])]},
]
pages = read(f'sources/text/{P}-{SID}.json')
titles = ['額外文字、固定詞向量與兩種使用方式', '兩條輸出路徑、交叉熵與cosine正則',
          '機率融合、完整目標與實驗設定', '全部高低資源結果、BERT與成本分析', '參考文獻']
page_index = []
for page in pages:
    refs = [ref(s) for s in body if any(r['source'] == SID and r.get('page') == page['page'] for r in s['source_refs'])]
    if not refs:
        refs = [{'lesson_id': LID, 'id': 'source-index', 'title': '回到原片、論文與程式',
                 'url': f'#/lesson/{LID}?section=source-index'}]
    page_index.append({'source_id': SID, 'page': page['page'], 'title': titles[page['page'] - 1],
                       'image': page['image'], 'reader': READER + f'#{SID}-page-{page["page"]}',
                       'full_text_read': True, 'section_refs': refs, 'primary_section': refs[0]})
save(f'sources/notes/{P}-asr-embedding-source-cards.json', cards)
save(f'sources/notes/{P}-asr-embedding-page-index.json', page_index)

worked_html = ''
for w in worked:
    worked_html += f'<section id="{w["id"]}"><h3>{escape(w["title"])}</h3>' + w['prompt'] + '<details><summary>展開完整演算</summary>' + w['answer'] + '</details>' + p(f'<a href="#/lesson/{LID}?section={w["section_id"]}">回到對應講解</a>') + '</section>'
worked_section = {'id': 'worked-examples', 'title': '六題完整演算：從雙頭梯度算到beam search',
                  'html': worked_html, 'source_refs': [r for w in worked for r in w['source_refs']]}
lab_html = p('預設版與改參數版都從完整初值起跑，列出六題的中間量、全部參數梯度、更新與比較表。先沿預設版把兩條梯度接起來，再換融合權重與LM權重，看機率與搜尋路徑如何改變。')
lab_html += p(f'<a href="notebooks/{LID}.ipynb">預設版Notebook</a> · <a href="notebooks/{LID}-custom.ipynb">改參數版Notebook</a> · <a href="{LAB}/README-asr-embedding.md">執行與改參數</a> · <a href="{LAB}/asr-embedding-equations.md">完整方程</a>')
captions = {
    'two-head-updates': '每列使用同一組初值。上列是普通CE加向量正則，下列是融合CE加向量正則；左側列更新前後機率，右側追蹤預測向量e與固定詞向量。',
    'branch-gradients': '兩個例子都把傳回h的梯度拆成普通頭、向量頭與兩者總和。長條有正有負，逐格相加即可回到總梯度表。',
    'mixture-paths': '左側直接線性混合兩張機率，右側加權log機率後再softmax。圓點是題目指定的融合權重，表格列出每個候選的精確計算結果。',
    'beam-paths': '左側列全部九條完整句的log分數，越接近0分數越高；右側顯示不同beam寬度保留下來的最高分句。虛線是完整枚舉的最佳分數。',
}
for name, caption in captions.items():
    lab_html += fig(f'{LAB}/asr-embedding/figures/default/{name}.png', caption)
lab_section = {'id': 'recompute-lab', 'title': '讓兩個頭一起跑：可改參數的Notebook', 'html': lab_html, 'source_refs': []}

time_html = p('九個時段涵蓋完整原片。480秒後先延續高資源比較，再進低資源結果，下面依實際講解列出入口。')
time_html += '<div class="table-scroll"><table><thead><tr><th>原片時間</th><th>主題</th><th>講義入口</th></tr></thead><tbody>'
for row in video_index:
    a, b = row['start'], row['end']
    time_html += f'<tr><td><a href="https://www.youtube.com/watch?v={VID}&amp;t={int(a)}s">{int(a)//60}:{int(a)%60:02d}–{int(b)//60}:{int(b)%60:02d}</a></td><td>{escape(row["title"])}</td><td>' + '、'.join(f'<a href="{x["url"]}">{escape(x["title"])}</a>' for x in row['section_refs']) + '</td></tr>'
time_html += '</tbody></table></div>'
time_section = {'id': 'video-time-index', 'title': '依原片時間回看', 'html': time_html, 'source_refs': []}
source_html = p(f'<a href="{READER}#video-{VID}">原片關鍵幀與逐頁論文</a>。每張原頁都有返回對應講解的入口。')
for card in cards:
    source_html += '<h3>' + escape(card['title']) + '</h3>' + p(card['read']) + p(f'<a href="{card["url"]}">原始來源</a>' + (f' · <a href="{card["local_path"]}">已保存檔案</a>' if card.get('local_path') else '') + (f' · <a href="{card["reader"]}">逐頁閱讀</a>' if card.get('reader') else ''))
source_section = {'id': 'source-index', 'title': '回到原片、論文與程式', 'html': source_html, 'source_refs': []}
draft = {'id': LID, 'title': '讓語音辨識多讀一些文字：詞向量正則與融合解碼',
         'subtitle': 'ICASSP 2020論文分享 · Alexander H. Liu',
         'summary': '從how的one-hot目標走到固定詞向量，保留原片兩個輸出頭的完整接線，再逐步算責任權重、cosine梯度、機率融合與beam search。高低資源原表全部展開。',
         'minutes': 110, 'keywords': ['ASR', 'word embedding', 'regularization', 'fused decoding', 'cosine', 'beam search', 'BERT'],
         'level': '進階', 'prerequisites': [], 'related': ['worse-wer-better-bleu-2020'],
         'topic': '語音與音訊', 'routes': ['foundations', 'train-small-model'],
         'status': 'ready', 'updated': '2026-11-23', 'sources': cards,
         'sections': body + [worked_section, lab_section, time_section, source_section], 'exercises': exercises}
save(f'sources/drafts/{LID}.json', draft)

# Append this lesson to the existing family reader, retaining the first lesson's anchors.
reader_path = ROOT / READER
reader = reader_path.read_text(encoding='utf-8')
reader = re.sub(r'<!-- BEGIN asr-embedding -->.*?<!-- END asr-embedding -->', '', reader, flags=re.S)
reader = re.sub(r'<!-- NAV asr-embedding -->.*?<!-- END NAV asr-embedding -->', '', reader, flags=re.S)
nav = '<!-- NAV asr-embedding -->' + ''.join('<a href="#' + c['reader'].split('#')[-1] + '">' + escape(c['label'] + '：' + c['title']) + '</a>' for c in cards if c.get('reader')) + '<!-- END NAV asr-embedding -->'
reader = reader.replace('</nav>', nav + '</nav>', 1)
content = ['<!-- BEGIN asr-embedding -->', f'<section id="video-{VID}"><h2>ASR詞嵌入：完整原片與關鍵幀</h2><p><a href="../../#/lesson/{LID}?section=source-index">返回講義</a> · <a href="../../sources/video/{VID}.mp4">播放已保存原片</a></p></section>']
frames = read(f'sources/frames/{VID}.json')['frames']
for frame in sorted(frames, key=lambda x: x['seconds']):
    sec = float(frame['seconds'])
    row = next((x for x in video_index if x['start'] <= sec < x['end']), video_index[-1])
    content.append(f'<section id="video-{VID}-{int(sec*1000)}"><h3>{int(sec)//60}:{int(sec)%60:02d} · {escape(row["title"])}</h3><img src="../../{frame["path"]}" alt="ASR詞嵌入原片{sec:g}秒完整畫面" loading="lazy"><p>' + ' · '.join(f'<a href="../../{x["url"]}">{escape(x["title"])}</a>' for x in row['section_refs']) + '</p></section>')
for page in page_index:
    pg = page['page']
    content.append(f'<section id="{SID}-page-{pg}"><h2>ASR詞嵌入原論文 · 第{pg}頁</h2><h3>{escape(page["title"])}</h3><img src="../../{page["image"]}" alt="{escape(page["title"],quote=True)}" loading="lazy"><p>' + ' · '.join(f'<a href="../../{x["url"]}">{escape(x["title"])}</a>' for x in page['section_refs']) + f'</p><details><summary>原頁文字</summary><pre>{escape(pages[pg-1]["text"])}</pre></details></section>')
readme = (ROOT / 'sources/code/asr-embedding-2020/README.md').read_text(encoding='utf-8')
content.append('<section id="asr-embedding-code-readme"><h2>作者程式README</h2><p><a href="../../#/lesson/' + LID + '?section=follow-the-authors-code-entry">返回程式入口講解</a> · <a href="../../sources/code/asr-embedding-2020/README.md">保存的Markdown</a></p><pre>' + escape(readme) + '</pre></section><!-- END asr-embedding -->')
reader = reader.replace('</main>', ''.join(content) + '</main>', 1)
reader = reader.replace('<title>原片與原典｜WER、BLEU與詞向量</title>', '<title>原片與原典｜語音研究論文分享</title>')
reader_path.write_text(reader, encoding='utf-8')


class Scan(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids, self.links, self.images = set(), [], []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if 'id' in a:
            self.ids.add(a['id'])
        if 'href' in a:
            self.links.append(a['href'])
        if tag == 'img' and a.get('src'):
            self.images.append(a['src'])


scan, rs = Scan(), Scan()
for section in draft['sections']:
    scan.ids.add(section['id'])
    scan.feed(section['html'])
rs.feed(reader)
errors = []
for href in scan.links:
    if href.startswith(f'#/lesson/{LID}?section=') and href.split('section=')[1] not in scan.ids:
        errors.append(href)
    if href.startswith(READER + '#') and href.split('#', 1)[1] not in rs.ids:
        errors.append(href)
for q in exercises:
    if q['section_id'] not in scan.ids:
        errors.append(q['id'])
assert not errors, errors
save(f'sources/notes/{P}-asr-embedding-assembly.json', {
    'status': 'PASS', 'draft': f'sources/drafts/{LID}.json', 'body_sections': len(body),
    'total_sections': len(draft['sections']), 'mc': len(exercises), 'worked': len(worked),
    'figures': len(scan.images), 'source_cards': len(cards), 'pdf_pages': len(page_index),
    'video_segments': len(video_index), 'own_reader_images': len(frames) + len(page_index),
    'family_reader_images': len(rs.images), 'semantic_anchor_errors': errors})
print(json.dumps({'sections': len(draft['sections']), 'figures': len(scan.images),
                  'source_cards': len(cards), 'own_reader_images': len(frames) + len(page_index),
                  'family_reader_images': len(rs.images)}, ensure_ascii=False))
