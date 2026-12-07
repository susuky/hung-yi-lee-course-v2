from lesson_common import *

VID='goav0eXKPwg'
SID='meta-asr-icassp2020'
native={
 20:'講者 Jui-Yang Hsu、NTU、April 17 2020，與上傳日分開。',
 60:'監督學習的 x→Mθ→y；輸入一筆資料。',
 80:'Meta learning 的輸入是整份資料集，輸出任務模型參數。',
 120:'Meta-train 的任務資料各拆 inner learn／inner test。',
 180:'Meta-test 在未見任務先適應，再用測試資料評估。',
 200:'五種可學習對象：初始化、最佳化、架構、距離、超參數。',
 220:'CV、RL、MT、dialogue、speaker adaptation 五種應用。',
 260:'任務單位依應用分成 speaker、language、domain。',
 320:'本研究選初始化與低資源端到端 ASR，每個語言是一個任務。',
 340:'MAML 的目標是在目標任務只走少數梯度步。',
 380:'MetaASR 使用適應後 θ′ 的 loss，投影片省略步長；正文補 α 並分 support/query。',
 440:'跨語言 pretraining/adaptation 分別對應 meta-train/meta-test。',
 480:'MultiASR 直接最小化原參數對來源語言的 loss。',
 500:'兩個任務曲面與共同起點，箭頭分別走向各自低點。',
 540:'MultiASR 的共同起點由目前來源 loss 決定。',
 560:'評估兩軸：適應後 error rate，以及預訓練 checkpoint 的目標語言曲線。',
 620:'影片來源 Bn/Tl/Zu/Tr/Te/Lt；FLP 40–80h、LLP 10h；四個目標語言。',
 660:'影片 FLP 28 個 CER 全逐格核，末列 Vietnamese multi=65.6。',
 720:'影片 Meta 與 Multi 對比；Ku/Tr–Te–Lt 是 58.8→59.9 的例外。',
 740:'每個點是預訓練 checkpoint 再適應，縱軸是目標語言 dev CER。',
 780:'Bn/Tl/Zu→Vietnamese 的 LLP dev 曲線；藍 Meta、紅 Multi。',
 800:'Bn/Tl/Zu→Swahili 的 LLP dev 曲線；藍 Meta、紅 Multi。',
 820:'結論及未來更多語言對、ASR 以外應用，列為研究方向。',
}
tables={
 'video_flp':{'source':'video-'+VID,'seconds':660,'targets':['Vi','Sw','Ta','Ku'],
  'source_groups':['Bn Tl Zu','Tr Te Lt','Bn Tl Zu Tr Te Lt'],
  'random':[56.5,45.3,69.9,61.1],
  'multi':[[60.9,48.1,65.6,61.6],[53.3,44.3,68.2,58.8],[65.6,48.4,65.6,62.2]],
  'meta':[[49.6,38.3,57.5,58.8],[49.9,39.3,57.7,59.9],[50.1,38.8,58.9,57.6]]},
 'arxiv_v1_flp':{'source':SID,'page':3,'targets':['Vi','Sw','Ta','Ku'],
  'source_groups':['Bn Tl Zu','Tr Lt Gn','Bn Tl Zu Tr Lt Gn'],
  'random':[71.8,47.5,69.9,64.3],
  'multi':[[57.4,48.1,65.6,61.1],[63.7,57.2,68.2,65.6],[59.7,48.8,65.6,62.6]],
  'meta':[[49.9,41.4,57.5,57.0],[49.5,41.8,57.7,57.0],[50.1,42.9,58.9,57.6]]},
 'arxiv_v1_llp':{'source':SID,'page':4,'targets':['Vi','Sw','Ta','Ku'],
  'source_groups':['Bn Tl Zu','Tr Lt Gn','Bn Tl Zu Tr Lt Gn'],
  'random':[74.7,65.0,72.4,68.9],
  'multi':[[65.0,62.6,70.4,67.6],[64.9,64.1,73.7,69.7],[64.1,61.9,70.0,66.7]],
  'meta':[[58.1,57.5,73.7,64.6],[58.0,59.6,74.7,63.0],[58.7,59.6,68.2,64.1]]},
}
save(f'sources/notes/{P}-meta-asr-original-tables.json',tables)
save(f'sources/notes/{P}-meta-asr-source-reading.json',{
 'status':'complete','video_id':VID,'duration_seconds':862.435556,
 'transcripts':[f'sources/transcripts/{VID}.openai-{a}-{b}.json' for a,b in [('000000','000365'),('000360','000725'),('000720','000862')]],
 'transcript_full_read':True,'stt_model':'gpt-transcribe','contact_sheets_full_read':[f'.qa/contact-sheets/{VID}-{i}.jpg' for i in range(1,6)],
 'all_candidate_frames':45,'native_frames':[{'seconds':s,'path':f'assets/frames/{VID}/frame-{s:06d}.webp','finding':v} for s,v in native.items()],
 'primary':{'id':SID,'url':'https://arxiv.org/pdf/1910.12094v1','local_path':f'sources/papers/{P}-{SID}.pdf',
  'text_path':f'sources/text/{P}-{SID}.json','full_text_pages':[1,2,3,4,5],'native_pages':[1,2,3,4,5],
  'page_findings':[
   'p1：低資源動機、MultiASR 與 MetaASR 適應幾何、背景相關工作。',
   'p2：shared encoder／language head，CTC 所有 alignment，Learn／MetaLearn 的任務定義。',
   'p3：兩份 inner split、外層只更新 encoder、FOMAML、83維輸入與6+6層、100K與交叉驗證、FLP表28值。',
   'p4：LLP表28值與Tamil例外、兩張Swahili LLP dev曲線，藍Multi／紅Meta、每個點適應20epochs。',
   'p5：全部參考文獻。']},
 'original_tables':f'sources/notes/{P}-meta-asr-original-tables.json',
 'versions':[
  {'topic':'source languages','video':'Bn Tl Zu Tr Te Lt','arxiv_v1':'Bn Tl Zu Tr Lt Gn'},
  {'topic':'LLP','video':'10 hours, subset of FLP; FLP 40–80 hours','arxiv_v1':'parenthetical 10% of FLP'},
  {'topic':'FLP CER','finding':'兩份原表各保存28值，依來源各自計算差值；影片Ku/TrTeLt的Meta比Multi高1.1百分點。'},
  {'topic':'curve legend','video':'Meta blue/Multi red','arxiv_v1':'Multi blue/Meta red'},
  {'topic':'curve targets','video':'Vi and Sw from BnTlZu','arxiv_v1':'Sw from BnTlZu and from all six'},
 ],
 'publication_checks':[
  {'url':'https://sunprinces.github.io/portfolio/publication/metaasr/','observed':'作者頁PDF連回arXiv；Code指MetaASR-CrossAccent；DOI 10.1109/ICASSP40776.2020.9053112。'},
  {'url':'https://cmsworkshops.com/icassp2020/Papers/ViewPaper_MS.asp?PaperNum=2575','observed':'官方ICASSP發表記錄。OpenPreview鏈到showDoc.php?pn=2575&s=W。'},
  {'url':'https://cmsworkshops.com/icassp2020/showDoc.php?pn=2575&s=W','observed':'HTTP302，無Location，HTML的HREF為空；未取得出版社全文。'},
  {'url':'https://ieeexplore.ieee.org/document/9053112','observed':'公開回應要求JavaScript驗證；未讀出版社全文。'},
  {'url':'https://scholars.lib.ntu.edu.tw/entities/publication/5a677402-8d0d-4c88-a0db-2cbf267b3fdf','observed':'NTU典藏確認2020、7844–7848頁與DOI，頁面未列全文附件。'},
 ],
 'code_reading':{'url':'https://github.com/sunprinceS/MetaASR-CrossAccent','local_path':'sources/code/meta-asr-crossaccent/README.md',
  'scope':'完整README','finding':'作者公開程式使用cross-accent；論文使用BABEL跨語言。README列fomaml/reptile/multi-task接口，現用Transformer，另保留論文VGG-BLSTM CTC模型；本文數值例另給可直接重算的小模型。'},
 'oral_scope':'完整包含meta learning用途、inner/outer資料、MAML與MultiASR示意、設定、FLP結果、checkpoint曲線、結論與未來方向。無問答；最後為聯絡頁與片尾。'
})
print('MetaASR source reading and 84 original CER values saved')
