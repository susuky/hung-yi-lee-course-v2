from lesson_common import *
import random

LID='meta-learning-low-resource-asr-2020'
by_id={s['id']:s for s in json.loads((ROOT/f'sources/notes/{P}-meta-asr-body.json').read_text())}

def q(ids,question,correct,reason,wrong):return {'ids':ids.split(),'question':question,'correct':[correct,reason],'wrong':wrong}

specs=[
q('the-input-is-now-a-dataset',
 '原片將 meta learner 的輸入畫成什麼，輸出又是什麼？',
 '輸入一個任務的資料集，產生適合該任務的模型參數。','它把整份資料集當作學習程序的輸入，再取得任務模型。',
 [['輸入單一字元，固定輸出同一個字元。','原片此圖的輸入是資料集 D，輸出是參數。'],['輸入一個測試分數，輸出全部原始錄音。','圖中流程是資料集到模型參數。'],['輸入所有目標測試答案，再記住答案。','新任務先用訓練資料適應，另留測試資料評估。']]),
q('support-and-query-inside-each-language',
 '一次 MetaASR episode 中，同一來源語言的 support／query 各負責哪一步？',
 'support 更新局部參數，query 評量適應後模型並提供外層目標。','先用 support 做 inner learn，再在 query 算適應後的 loss。',
 [['support 只供最終報分，query 完全不用。','support 用於 inner update；query 決定 meta-objective。'],['兩份都只計原始初值的 loss。','query 的評分點是 inner update 後的參數。'],['query 就是最後新語言的測試集。','episode 的 query 來自來源任務；新語言測試資料在後續 meta-test 評估。']]),
q('the-task-unit-follows-the-application',
 '原片依應用定義任務。哪一組對應正確？',
 '說話者適應按 speaker，翻譯按 language，對話按 domain。','三個例子依各自希望移用經驗的單位切分任務。',
 [['三者一律按單一時間格。','原片列 speaker、language、domain 三種任務單位。'],['說話者適應按 optimizer，翻譯按 batch size。','optimizer 與 batch size 是學習程序選項，這張圖在定義資料任務。'],['對話按顯示器解析度。','原片對話的任務單位是 domain。']]),
q('five-things-that-could-be-meta-learned why-initialization-for-end-to-end-asr',
 '本篇 MetaASR 選擇 meta-learn 哪一項？',
 '共享 encoder 的初始化參數。','本篇以 MAML 學好適應新語言的 encoder 起點。',
 [['每個目標語言的測試答案。','答案用來評量模型；本篇學習的對象是初始化。'],['新的硬體麥克風位置。','原片列的研究選擇是 parameter initialization。'],['只能學網路層數，而且本篇已更換全部架構。','架構是可做 meta-learning 的一類選擇；本篇採用的是初值。']]),
q('ctc-keeps-all-valid-alignments',
 'CTC 路徑 A–blank–A，先合併相鄰重複再移除 blank，結果為何？',
 'AA。','兩個 A 被 blank 隔開，合併相鄰重複時各自保留，再刪 blank。',
 [['A。','兩個 A 在合併步驟並不相鄰，因此最後仍有兩個 A。'],['blank。','移除的是 blank，兩個字元 A 留下。'],['AB。','路徑完全沒有 B。']]),
q('five-paths-for-ab',
 '只有 blank 與 A，兩格機率分別是 [0.4,0.6]、[0.3,0.7]。CTC 目標 A 的總機率是多少？',
 '0.88。','合法路徑 AA、A-blank、blank-A：0.42+0.18+0.28=0.88。',
 [['0.42。','0.42 只計 AA，還有兩條含 blank 的合法路徑。'],['0.12。','0.12 是 blank-blank，collapse 得空字串。'],['1.3。','0.6+0.7 是跨格相加；單條路徑先相乘，再將合法路徑相加。']]),
q('ctc-gradient-is-probability-minus-occupancy',
 '某格符號目前 p=0.2，給定正確文字的條件 occupancy γ=0.5。CTC 負 log loss 對該 logit 的梯度是多少？',
 '−0.3。','梯度 p−γ=0.2−0.5=−0.3，普通 GD 會提高該 logit。',
 [['+0.3。','這把 p−γ 的順序反過來。'],['0.1。','pγ 是乘積，CTC logit 梯度使用差值。'],['2.5。','γ/p 不是此處 softmax logit 的梯度。']]),
q('where-the-hessian-enters',
 '一維 inner update 為 θ′=θ−αLtr′(θ)，α=0.1、support 二階導數 H=2，query 對 θ′ 的梯度為 3。完整 MAML 對 θ 的梯度為何？',
 '2.4。','inner Jacobian=1−0.1×2=0.8，乘 query 梯度得到 0.8×3=2.4。',
 [['3。','3 是省略 inner Jacobian 後的 FOMAML 梯度。'],['3.6。','Jacobian 是 1−αH，所以乘數為0.8。'],['0.6。','0.6 只算 αH×3，漏掉 identity 項的貢獻。']]),
q('fomaml-uses-the-adapted-gradient',
 '同樣的設定中，FOMAML 會拿哪個量當 outer gradient？',
 '適應後模型的 query gradient 3。','FOMAML 仍然先適應，再使用 query gradient，省略二階修正。',
 [['先取消 inner step，再算 support loss。','FOMAML 保留 inner adaptation。'],['固定使用 0。','一階近似保留非零 query gradient。'],['只使用 αH=0.2。','αH 是完整 Jacobian 修正中的一部分；FOMAML 用適應後梯度。']]),
q('shared-encoder-language-specific-heads only-the-shared-initialization-takes-the-outer-step',
 '小模型共享 encoder 有3個參數，兩種語言各有2個 head 參數。一共幾個不同參數，outer step 改哪些？',
 '共有7個不同參數，outer step 只改3個共享 encoder 參數。','共享3個加兩組各2個頭，共3+2+2=7；每個 inner step 用其中5個。',
 [['共有10個，兩份encoder彼此無關。','兩個任務從同一組共享 encoder 初值分支。'],['共有5個，兩種語言也共用同一個頭。','題目明列每種語言各自有2個 head 參數。'],['共有7個，outer step 只改4個head。','本題沿原論文的 outer 規則，更新對象是共享 encoder。']]),
q('the-meta-objective-and-the-outer-step',
 '兩任務對共同初值的完整梯度是 [2,−1] 與 [0,3]。目標取兩任務平均，θ=[0.5,−0.5]，普通 GD 的 η=0.2。更新結果？',
 '[0.3,−0.7]。','平均梯度=[1,1]，θ−0.2[1,1]=[0.3,−0.7]。',
 [['[0.1,−0.9]。','這使用梯度總和[2,2]，但題目要求平均。'],['[0.7,−0.3]。','這沿正梯度方向更新；普通 GD 使用減號。'],['[0.5,−0.5]。','平均梯度非零，因此兩個座標都會變。']]),
q('multiasr-scores-the-current-parameters',
 '本篇 MultiASR 預訓練目標在哪個位置評量來源語言 loss？',
 '當前共同參數 θ。','MultiASR 直接最小化目前參數對來源語言的訓練 loss。',
 [['每個任務先走 inner step 的 θ′，再算 query。','這描述的是 MetaASR 的預訓練目標。'],['最後測試集的正確文字索引。','目標是模型 loss，不是測試答案索引。'],['任意固定的全零參數。','MultiASR 會持續更新當前參數。']]),
q('choose-checkpoints-on-the-other-three-languages',
 '依原論文，最後要適應 Vietnamese，預訓練 checkpoint 由哪組 LLP validation 決定？',
 'Swahili、Tamil、Kurmanji。','論文用其餘三個目標語言作 validation，留下 Vietnamese 作本輪最後適應目標。',
 [['只用 Vietnamese 最終 test。','原流程用另外三語言的 LLP validation。'],['只用來源語言的訓練 loss。','原流程以其他目標語言適應後的驗證表現挑 checkpoint。'],['把四種語言的test答案串起來。','checkpoint 選擇使用 validation，之後才評 test。']]),
q('fine-tuning-epochs-and-test-decoding',
 '原論文的目標適應與測試設定，哪個正確？',
 'FLP 18 epochs、LLP 20 epochs，beam size 20，加5-gram重排。','這些是 v1 第3頁列出的 fine-tuning 與最終測試流程。',
 [['FLP與LLP都只走1步，完全不解碼。','1步是 episode 的 inner SGD；最終目標語言另做18／20 epochs適應。'],['FLP 20、LLP 18，beam size 5。','這將epochs對調，也把5-gram誤當beam大小。'],['預訓練100K就是測試集句數。','100K是預訓練steps，原表另用測試資料解碼評分。']]),
q('keep-the-recording-and-v1-versions-visible',
 '關於原片與 arXiv v1 的來源語言，哪個版本對應正確？',
 '原片含 Telugu（Te），v1 含 Guarani（Gn）。','兩份來源清單的這一項不同，表格也依各自版本保留。',
 [['原片與v1兩者都只含Tamil。','Tamil是目標語言之一，這題問來源清單的差異。'],['Te是Kurmanji的縮寫。','Te在原片指Telugu；Kurmanji記Ku。'],['v1的Gn可直接改成Te，其餘數字自然相同。','兩份原表各有自己的數值，應沿相應清單讀取。']]),
q('the-kurmanji-cell-and-the-always-claim',
 '原片 Tr–Te–Lt→Kurmanji：Multi=58.8、Meta=59.9。Meta 相對 Multi 的「CER降低百分點」為何？',
 '−1.1個百分點，這格Meta較高。','降低量=58.8−59.9=−1.1。',
 [['+1.1個百分點，Meta較低。','Meta的59.9比58.8高，差值方向相反。'],['−1.1%，而且必定等於相對降低率。','百分點差是−1.1；相對降低還要除58.8再乘100%。'],['0，因為口述說always better。','直接讀表的58.8與59.9有1.1百分點差。']]),
q('the-v1-llp-table-and-tamil',
 'v1 LLP 的Tamil：random72.4，三組Multi=[70.4,73.7,70.0]、Meta=[73.7,74.7,68.2]。哪個描述完整？',
 'Meta前兩組比各自Multi和random高，第三組比兩者都低。','逐格比較得到前兩組退步，六語言組合改善。',
 [['三組Meta都最低。','73.7高於70.4，74.7高於73.7。'],['三組Meta都高於random。','第三組68.2低於72.4。'],['只要平均較低，就可把前兩格標成改善。','每格的改善要依該格的比較值計算。']]),
q('the-two-paper-curves-have-their-own-legend',
 '原片與v1論文的學習曲線圖例，哪個對應正確？',
 '原片藍Meta／紅Multi；論文藍Multi／紅Meta。','兩份圖的顏色相反，依各自圖例讀取。',
 [['兩份圖都藍Meta／紅Multi。','這只符合原片圖例。'],['原片藍Multi／紅Meta；論文藍Meta／紅Multi。','這個配法與兩份原圖的圖例都相反。'],['黑虛線表示全部6個語言的Meta平均。','黑虛線在這些圖表示no-pretrain參考。']]),
q('what-one-learning-curve-point-means',
 '原片曲線橫軸20K、縱軸約56%的點，代表哪個流程？',
 '來源預訓練20K steps，取checkpoint適應目標語言後量dev CER。','每個點都包含目標語言適應，縱軸是其dev結果。',
 [['來源訓練第20K筆資料的CTC loss為56。','橫軸是預訓練步數，縱軸標CER。'],['用20K種語言測試得到56小時音訊。','軸標不表示語言數或音訊時數。'],['不適應直接拿來源訓練CER作縱軸。','原片明列取checkpoint後還要adapt on target language。']]),
q('cer-counts-character-edits',
 '兩句reference分別長2與8字，編輯錯誤數為1與2。合併整個語料的CER是多少？',
 '3/10=0.3。','先加總錯誤與reference字數：(1+2)/(2+8)。',
 [['0.375。','這是兩句CER簡單平均：(1/2+2/8)/2。'],['0.25。','0.25 是第二句的 CER（2/8）；全語料要合計兩句的錯誤與字數。'],['3/2=1.5。','句數不是corpus CER的分母。']]),
q('percentage-points-and-relative-reduction',
 'Multi CER=60.9、Meta=49.6，Meta相對降低率如何計算？',
 '100×(60.9−49.6)/60.9，約18.555%。','以比較基準Multi作分母；絕對差另為11.3百分點。',
 [['60.9−49.6=11.3%，這就是相對降低。','11.3是百分點差，比例還需除60.9。'],['100×11.3/49.6。','這把改進後的Meta值當成基準分母。'],['100×49.6/60.9，約81.445%，並稱它為降低率。','這是保留的CER比例，降低率是1減該比例。']]),
q('choose-checkpoints-on-the-other-three-languages percentage-points-and-relative-reduction',
 '兩個驗證語言的reference字數為10、100，錯誤為2、10。macro CER與micro CER依序為何？',
 '0.15與12/110，約0.10909。','macro=(0.2+0.1)/2；micro=(2+10)/(10+100)。',
 [['兩者一定都是0.15。','micro依字元數加權，這裡長語言的CER較低。'],['0.10909與0.15。','這把兩個定義交換了。'],['12與110。','這是總錯誤與總字數，還未形成錯誤率。']]),
q('the-public-code-and-the-recomputable-example',
 '作者公開的MetaASR-CrossAccent README，將公開實驗的任務設定寫成什麼？',
 '跨口音；原論文的BABEL實驗則是跨語言。','README直接說明公開程式使用cross-accent，並列出資料取得與實驗流程。',
 [['公開程式已附完整免費BABEL跨語言語料。','README說BABEL不是免費資料，公開設定轉為口音。'],['只支援影像分類，沒有ASR。','README列出ASR預訓練、適應、解碼與score流程。'],['程式只輸出這篇論文的PDF。','它提供fomaml、reptile與multi-task等訓練接口。']]),
q('future-work-and-a-useful-next-experiment',
 '結尾提到語音合成與voice conversion，這些在本場分享中的角色是什麼？',
 '將學初始化擴展到ASR以外工作的研究方向。','原片以未來應用提出這些例子，並建議測更多來源／目標語言組合。',
 [['已在FLP表裡量完它們的MOS。','本場FLP表量的是ASR字元錯誤率。'],['它們是CER的兩個分母。','CER的分母是reference字元數。'],['它們取代了BABEL的四個目標語言。','原片目標語言仍是Vi、Sw、Ta、Ku。']]),
]

assert len(specs)==24
out=[]
for i,s in enumerate(specs,1):
 pairs=[s['correct']]+s['wrong'];order=list(range(4));random.Random(20200503+i).shuffle(order)
 opts=[pairs[j][0] for j in order];reasons=[pairs[j][1] for j in order];answer=order.index(0)
 rs=[]
 for sid in s['ids']:
  assert sid in by_id,sid
  for x in by_id[sid]['source_refs']:
   if x not in rs:rs.append(x)
 out.append({'id':f'meta-asr-q{i:02d}','question':s['question'],'options':opts,'answer':answer,
             'explanation':s['correct'][1],'option_explanations':reasons,
             'section_id':s['ids'][0],'section_refs':s['ids'],'source_refs':rs})
save(f'sources/notes/{P}-meta-asr-exercises.json',out)
print('24 MetaASR MC, 96 option explanations written')
