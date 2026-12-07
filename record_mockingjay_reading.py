import json
from pathlib import Path
R=Path(__file__).resolve().parent
P='20261123-conference-asr-separation-full'
V='JlOSyRNFjOw'
N=R/'sources/notes'
N.mkdir(parents=True,exist_ok=True)
def save(name,x):
 (N/(P+'-'+name+'.json')).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
captions={
60:'由文字 BERT 轉到連續聲學影格；輸出表示可抽特徵或微調。',
180:'CPC、APC、Mockingjay 時間軸與比較任務。',
220:'C/F/G/I 清零後送入雙向 encoder，每格都有表示。',
240:'僅所選 C/F/G/I 經 prediction head 計 L1，四個紅框逐格對位。',
260:'完整句子上下文與受破壞輸入的兩條箭頭。',
320:'同句共用80/10/10分支；B/D同時清零、換成G/Y或保持原樣。',
340:'80維Mel加一階差分共160維；橫軸frame、縱軸channel，黃框為清零格。',
360:'Real/Pred/Repr/Masked Frames四張圖；表示的數值座標不同於頻譜。',
420:'九格以R=3堆疊成三格，每格特徵寬度變三倍。',
440:'C=3連續遮罩與R=3堆疊示意；灰色中間三格對齊一組。',
460:'H768/F3072/12heads、Base3/Large12層、360h、500k預訓練、50k微調。',
520:'Frozen encoder；只有下游classifier受標籤訓練。',
560:'Frozen多層表示；Layer1/2/3權重0.5/0.2/0.3。',
600:'預訓練初始化後encoder與classifier一起微調，Not Frozen。',
640:'72類phone、train-clean-360、test-clean、逐影格分類。',
660:'63類speaker、100h selected subset 9:1；MOSEI二分類，單層RNN。',
700:'Mel/Base/Large三任務完整表。',
720:'加入LargeWS/BaseFT2/APC之六列完整表，圖上保留一位小數。',
760:'六個標註時數與Mel六點值。',
780:'Base六點加入；每格皆高於Mel。',
800:'LargeWS六點加入；六個差值平均5.75 percentage points。',
820:'LargeWS0.36h的52.8對Mel360h的49.1。',
840:'BaseFT2全部六點與BaseFT500唯一360h88.2點。',
860:'BaseFT2在0.36h57.9對Mel360h49.1。'}
exact={790:'低資源3/6：Large在3.6h55.5低於Base57.7，在1.8h52.1低於54.8；保留原圖概括句並逐值說明。',870:'與860秒相同跨標註量比較，補讀未採用。',874:'低資源6/6：APC六點完整；36個曲線標值與FT50088.2皆清楚。',876:'同6/6完整頁，補讀未採用。'}
native=[{'path':f'assets/frames/{V}/frame-{t:06d}.webp','seconds':t,'read':s} for t,s in captions.items()]
native +=[{'path':f'assets/frames/{V}/frame-exact-{t:06d}.webp','seconds':t,'read':s} for t,s in exact.items()]
record={'status':'FULL_SOURCE_READ','video_id':V,'duration':900.005442,'speaker':'Andy T. Liu','upload_date':'2020-05-03',
 'transcripts':[f'sources/transcripts/{V}.openai-{a}-{b}.json' for a,b in [('000000','000365'),('000360','000725'),('000720','000900')]],
 'transcript_read':'All response.text in three gpt-transcribe clips; entire introduction, every animation explanation, tasks, full/low-resource results and closing. No Q&A in this recording.',
 'contacts':[f'.qa/contact-sheets/{V}-{i}.jpg' for i in range(1,7)],'candidate_frames':46,'new_exact_frames':4,'native_frames':native,
 'paper':{'source':'mockingjay-icassp2020','version':'arXiv 1910.12638v2, 2020-02-02','pages':5,'text_read':[1,2,3,4,5],'native_read':[1,2,3,4,5]},
 'code':{'repository':'https://github.com/andi611/Mockingjay-Speech-Representation','version_label':'author-labelled legacy implementation, downloaded master snapshot',
 'full_read':['README.md','utility/mam.py','utility/audio.py','downstream/model.py','example_extract.py','example_finetune.py'],
 'selected_read':{'config/mockingjay_libri.yaml':'lines1–90','config/mockingjay_libri_MelBase.yaml':'lines1–90','mockingjay/model.py':'masked acoustic model class, padding attention mask and loss, lines357–537 selected sections'},
 'downloaded_not_used':['mockingjay/solver.py']},
 'source_corrections':[{'item':'phone classes','stt':'73','native':'72 at640s; paper p4 also72'},
 {'item':'sentiment dataset','stt':'MOSI','native':'MOSEI at660s and paper p4'},
 {'item':'Large always exceeds Base','native':'790s has broad Mel<Base<Large caption; numeric exceptions at3.6h and1.8h retained'},
 {'item':'downsample and consecutive masking','paper':'p2 Fig2 masks before downsample; C_num listed7/3','legacy':'mam.py downsamples first; supplied Large yaml uses1 stacked step, Base7. Explicit units in lesson.'},
 {'item':'loss labels','paper':'selected15% reconstruction description','legacy':'consecutive corruption extends chosen_index+i; mask_label marks chosen_index only. Toy enumerates each set separately.'},
 {'item':'weighted sum','paper':'learnable weighted sum, no explicit normalization formula','legacy':'both weighted_sum raw and weighted_sum_norm softmax exist. Lesson identifies chosen teaching convention.'},
 {'item':'README dimensions','source':'README prose interchanges hidden_size/downsample_rate definitions; executable shape equations and config determine768 and3 respectively.'},
 {'item':'fine-tune warmup','paper':'pretrain7%; fine-tune most parameters same exceptlr/epochs','legacy':'example_finetune passeswarmup_proportion=.7; label sample-code setting separately.'}],
 'full_talk_coverage':['BERT and continuous speech motivation','CPC/APC future versus bidirectional current frame','all MAM animation stages','utterance-level80/10/10 and dynamic masking','Mel+delta and reconstruction visualization','long/local smoothness,stacking,consecutive masking','Transformer+prediction head','Base/Large config','last-layer/WS/FT2','all3downstream datasets and classifiers','6-row full-resource table','all6low-resource animation stages','future research directions in paper'],
 'reading_date':'2026-11-23'}
save('mockingjay-source-reading',record)
tables={'phone_hours':[360,45,18,3.6,1.8,.36],
 'phone_accuracy':{'Mel':[49.1,49.1,49.2,44.9,41.7,35.2],'APC':[74.1,73.5,70.1,54.2,46.9,26.6],'Base':[60.9,59.9,59.9,57.7,54.8,45.1],'Large':[64.3,63.9,62.4,55.5,52.1,46.6],'LargeWS':[69.9,68.4,66.5,62.0,59.7,52.8],'BaseFT2':[84.3,82.9,79.7,72.4,68.7,57.9]},'BaseFT500':{'hours':360,'accuracy':88.2},
 'paper_table2':{'Mel':[70.06,64.63],'APC':[85.88,65.97],'Base':[94.54,67.38],'BaseFT2':[98.05,68.45],'Large':[96.26,70.07],'LargeWS':[96.40,71.05]},
 'video_table':{'Mel':[49.1,70.1,64.6],'Base':[60.9,94.5,67.4],'Large':[64.3,96.3,70.1],'LargeWS':[69.9,96.4,71.1],'BaseFT2':[84.3,98.1,68.5],'APC':[74.1,85.9,66.0]},
 'model_table':{'Base':{'target':'Mel','L':3,'R':1,'C':7,'parameters_million':21.4},'Large':{'target':'Linear','L':12,'R':3,'C':3,'parameters_million':85.4}},
 'sources':{'phone_accuracy':'PDF p4 Fig3 and video874s; all numeric labels directly read','paper_table2':'PDFp4Table2','video_table':'720s','model_table':'PDFp3Table1'}}
save('mockingjay-original-tables',tables)
h=N/(P+'-meta-asr-author-handoff.json');d=json.loads(h.read_text(encoding='utf-8'));d['reports']['numeric_peer']=f'sources/notes/{P}-meta-asr-independent-numerics-review.json';d['independent_review']['numeric']='PASS: 14,186 numeric values, 855 labels, 33 outer updates and 3,261 complex-step coordinates; max value difference1.60e-14, gradient4.44e-16.';h.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps({'source_reading':'saved','native_frames':len(native),'paper_pages':5,'contacts':6,'tables':'saved','meta_numeric_handoff':'PASS'}))
