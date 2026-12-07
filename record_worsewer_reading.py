from lesson_common import *
from datetime import datetime, timezone
from worsewer_lesson import BODY, LID, VIDEO, PAPER

BASE = '20261123-remaining-channel-full'
native = [40,60,100,140,160,180,200,220,260,280,300,320,360,380]
adopted = native + [286]
topics = {
 40:'ST來源語音到目標文字',60:'WER與BLEU的測量位置',100:'food/foot及三刪除的原例',
 140:'普通線性softmax辨識頭',160:'Music/Song/Melody詞向量示意',180:'額外文字來源',
 200:'預訓練詞向量固定',220:'cosine→softmax→CE',260:'來源attention與辨識loss',
 280:'完整雙attention與multitask loss',286:'辨識loss換成CS的紅框動畫',
 290:'同一完整CS架構的保留畫面',300:'Fisher Spanish→English',320:'ME/CS P@1/P@5',
 360:'160小時三列BLEU',380:'BLEU與WER並排完整數表'}
segments = [
 (0,26,'論文題目與研究問題',['translation-keeps-the-meaning']),
 (26,62,'ST定義與兩個評估位置',['speech-to-text-in-another-language','two-locations-two-metrics']),
 (62,129,'語意動機與food/foot原例',['food-versus-foot','wer-dynamic-program']),
 (129,189,'普通辨識頭、詞向量與額外文字',['ordinary-recognition-head','embeddings-from-extra-text']),
 (189,235,'固定詞表與CS三步',['fixed-embedding-learned-projection','cosine-softmax-competition','temperature-and-bounded-logits']),
 (235,293,'三角模型逐層動畫與替換loss',['triangle-source-decoder','triangle-two-attention-paths','replace-only-source-loss','source-state-receives-two-gradients']),
 (293,341,'Fisher資料、預測詞向量與檢索',['fisher-data-and-vocabularies','average-one-word-over-many-recordings','csls-neighbor-correction','retrieval-precision-all-results']),
 (341,404.120091,'BLEU、WER與結尾',['all-translation-results','worse-wer-better-bleu-table']),
]
by_id = {s['id']:s for s in BODY}
video_index=[]
for start,end,title,ids in segments:
    video_index.append({'video_id':VIDEO,'start':start,'end':end,'title':title,
                        'source_path':f'sources/video/{VIDEO}.mp4',
                        'primary_section':ids[0],
                        'section_refs':[{'lesson_id':LID,'id':sid,'title':by_id[sid]['title'],
                                         'url':f'#/lesson/{LID}?section={sid}'} for sid in ids],
                        'evidence':'完整gpt-transcribe口述、原播放器章節與原尺寸投影片逐段對照；最後一段延至媒體實際終點。'})
save(f'sources/notes/{P}-worsewer-video-index.json',video_index)
record={
 'status':'SOURCE_READ_COMPLETE_FOR_FIRST_LESSON', 'created_utc':datetime.now(timezone.utc).isoformat(),
 'lesson_id':LID,'video_id':VIDEO,'video_seconds':404.120091,
 'oral':{'status':'full_text_read','model':'gpt-transcribe',
         'clips':[{'path':f'sources/transcripts/{VIDEO}.openai-000000-000365.json','start':0,'end':365,'read':'complete'},
                  {'path':f'sources/transcripts/{VIDEO}.openai-000360-000404.json','start':360,'end':404.120091,'read':'complete'}],
         'closing':'最後為致謝；原片至404.120091秒，沒有後續問答段。'},
 'contacts':{'status':'all_candidate_contacts_read','candidate_frames':22,
             'paths':[f'.qa/contact-sheets/{VIDEO}-{i}.jpg' for i in range(1,4)]},
 'native_frames':[{'path':f'assets/frames/{VIDEO}/frame-{s:06d}.webp','seconds':s,
                   'topic':topics[s],'adopted':True,'native_read':True} for s in native] +
                 [{'path':f'assets/frames/{VIDEO}/frame-exact-{s}.webp','seconds':s,
                   'topic':topics[s],'adopted':s==286,'native_read':True} for s in [286,290]],
 'additional_candidate':{'path':f'assets/frames/{VIDEO}/frame-exact-292.webp','native_read':False,'adopted':False},
 'primary':{'source':PAPER,'pdf':f'sources/papers/{P}-{PAPER}.pdf','pages':6,
            'full_text_read_pages':[1,2,3,4,5,6],'native_read_pages':[1,2,3,4,5,6],
            'paper_page_topics':{'1':'動機、來源與目標decoder','2':'圖1、Eq1–3、CD與CS',
                                 '3':'Eq4、實驗設定、Table1與表示分析',
                                 '4':'Table2/3/4、Procrustes/CSLS、WER、hubness解釋與結論',
                                 '5':'完整參考文獻','6':'SE目標與兩種詞向量Table5'},
            'result_tables':'全部Table1–5；58個原表數值均逐格讀取。'},
 'supplements':[{'source':'bleu-acl2002','pdf_pages':8,'full_text_read_pages':[1,2,3,4,5],
                 'native_read_pages':[5],'used_pages':[2,3,4,5],
                 'scope':'截斷n-gram、全語料計分、BP與四階等權公式'},
                {'source':'muse-iclr2018','pdf_pages':14,'full_text_read_pages':[1,2,3,4,5],
                 'native_read_pages':[3,4],'used_pages':[3,4],
                 'scope':'Procrustes行/列向量對照與CSLS Eq5–6'}],
 'source_differences':[ 
  {'item':'原例的低WER句','transcript':'ASR將foot轉成food，使兩句看似相同。',
   'resolved':'原尺寸100秒畫面確為foot；正文與W01採原畫面，WER=1/7。'},
  {'item':'檢索方法','oral':'口述簡稱cosine檢索。','paper':'PDF4明列Procrustes＋CSLS，50anchor/450測試詞。',
   'resolved':'講義直接展開原論文的完整流程，保留原片落點。'},
  {'item':'Table2資料量方向','paper_prose':'原文概括160h比40h更接近預訓練空間。',
   'table':'CD兩split更低；ME/CS的160h數值反而更高。',
   'resolved':'完整列12格，按模型逐列判讀，正文明記此原文/表格差異。'},
  {'item':'temperature','resolved':'原論文沒有列實驗tau，教學例明列獨立初值，不補造原超參數。'},
 ],
 'body':{'path':f'sources/notes/{P}-worsewer-body.json','sections':len(BODY),
         'original_video_figures':15,'original_pdf_figures':2},
 'version_evidence':{'official_publications':'https://speech.ee.ntu.edu.tw/~hylee/publication.php',
                     'publication':'ACL 2020, pp.5998–6003','upload_date':'2020-07-15',
                     'paper_url':'https://aclanthology.org/2020.acl-main.533.pdf'},
}
save(f'sources/notes/{P}-worsewer-source-reading.json',record)
print(json.dumps({'oral_clips':2,'primary_pages_full_read':6,'native_frames':16,'adopted_frames':15,
                  'timeline_segments':len(segments),'body_sections':len(BODY)},ensure_ascii=False))
