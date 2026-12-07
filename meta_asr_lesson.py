from lesson_common import *

VID='goav0eXKPwg';SID='meta-asr-icassp2020';LID='meta-learning-low-resource-asr-2020'
LAB='assets/labs/conference_asr_separation_2020'
R=json.loads((ROOT/f'{LAB}/meta_asr/results-default.json').read_text())
C=json.loads((ROOT/f'{LAB}/meta_asr/inputs-default.json').read_text())
RC=json.loads((ROOT/f'{LAB}/meta_asr/results-custom.json').read_text())
T=json.loads((ROOT/f'sources/notes/{P}-meta-asr-original-tables.json').read_text())
body=[]

def refs(page=None,seconds=None):
    out=[]
    if page is not None:
        out.extend({'source':SID,'page':n} for n in (page if isinstance(page,list) else [page]))
    if seconds is not None:out.append({'source':'video-'+VID,'seconds':seconds})
    return out

def add(sid,title,html,rs,groups=None):
    row=section(sid,title,html,rs,groups)
    row['html']=row['html'].replace(f'{P}-sources.html',f'{P}-meta-asr-sources.html')
    row['html']=row['html'].replace('<p class="source-note"></p>','')
    body.append(row)

def plot(name,caption):return fig(f'{LAB}/meta_asr/figures/default/{name}.png',caption)

def original_table(name):
    t=T[name];rows=[['random']+[x for v in t['random'] for x in [v,'—']]]
    rows += [[g]+[x for j in range(4) for x in [t['multi'][i][j],t['meta'][i][j]]] for i,g in enumerate(t['source_groups'])]
    return table(['來源語言']+[x+' '+m for x in t['targets'] for m in ['Multi','Meta']],rows)

add('learn-a-starting-point-for-a-new-language','新語言只有少量錄音，先學一個好調整的起點',
 p('你已經有幾種語言的大量錄音，現在要替另一種語言做辨識。最直接的做法，是先把來源語言一起訓練，再用新語言的資料微調。這場分享把問題再往前推一步：預訓練時，就讓模型練習「拿到一個語言的小批資料後，如何迅速調整」。')+
 p('Jui-Yang Hsu 的研究將每個語言當成一個任務，讓共享語音 encoder 的初值經過少數梯度更新，就能降低該語言的辨識損失。影片標題頁日期是 2020 年 4 月 17 日，頻道於 5 月 3 日上傳；論文的公開 arXiv v1 是 2019 年 10 月版本。後面會各自列出影片與 v1 的實驗表。')+
 frame(VID,20,'Jui-Yang Hsu、Yuan-Jui Chen、Hung-yi Lee 的 MetaASR 分享，標題頁列 NTU 與 April 17, 2020。'),refs(1,20))

add('supervised-learning-starts-with-examples','監督學習：模型從一筆輸入產生一筆答案',
 p('先看熟悉的訓練：資料集 D 收集了輸入 x 與答案 y。訓練完得到參數 θ，模型 Mθ 在新的 x 上預測 y。語音辨識的 x 是聲學特徵序列，y 是文字序列。')+
 frame(VID,60,'原片先用 x→Mθ→y 表示監督學習；資料集用來決定模型的參數。'),refs(1,60))

add('the-input-is-now-a-dataset','Meta learning：把一整份資料集交給學習程序',
 p('把視角放大一層：現在有 D₁、D₂、…、Dₖ，每一份都是一個任務的資料。Meta learner 接到一份新資料集後，要產生適合該任務的模型參數。它學的是「學習程序該從哪裡起跑、怎麼起跑」。')+
 p('在本研究，這個程序很具體：存一組共享 encoder 初值，遇到一個語言就做少數梯度步。那些步驟仍然看這個語言的聲音與正確文字。')+
 frame(VID,80,'原片把資料集 D 當成 meta learner 的輸入，再產生任務模型的參數。'),refs([1,2],80))

add('what-related-tasks-contribute','不同任務之間，哪些經驗可以共用？',
 p('共享起點有用的原因，是任務間可能存在可移用的聲學規律。來源語言各有字母與詞彙，聲音的局部結構、時序變化和發音線索仍可能幫助新語言。研究把這個想法放在共享 encoder，並讓各語言保留自己的輸出頭。')+
 p('Meta learning 的資料量也有兩個尺度：每個任務能提供多少訓練樣本，以及用來練習適應的任務有多少種。後面的實驗同時改變來源語言組合與目標語言資料量。'),refs([1,2],100))

add('support-and-query-inside-each-language','同一個語言，分兩批資料扮演兩個角色',
 p('一次 meta-training episode 會抽幾個來源語言。每個語言再取兩批資料：support 供 inner learn 更新參數；query 供 inner test 評量更新後的表現。原論文記成 Dᵗʳₖ 與 Dᵗᵉₖ。')+
 p('例如用甲語言的兩段錄音調整模型，再用甲語言另外兩段錄音算損失。外層看的是第二批的成績，回頭調整大家共用的起點。query 在這裡仍屬於 meta-training 任務，最後新語言的測試資料另外保留。')+
 frame(VID,120,'每個來源任務各自經過 inner learn，再用另一份資料做 inner test；外層更新依適應後的表現決定。'),refs([2,3],120))

add('meta-test-is-adaptation-on-a-new-task','到新語言時，把練過的適應程序用一次',
 p('Meta-test 的任務是訓練時未見的新語言。從學到的 encoder 初值開始，配上該語言的輸出頭，用新語言的訓練資料微調，最後在它的測試資料評估。')+
 p('因此整個設計的節奏是：來源任務反覆練習適應，學到初值；目標任務用少量資料適應，量出結果。原片以這個對應關係連到後面的 multilingual pretraining 與 fine-tuning。')+
 frame(VID,180,'Meta-test 從未見任務的資料開始適應，再評估該任務模型。'),refs([2,3],180))

add('five-things-that-could-be-meta-learned','可學的東西很多，這篇選「初值」',
 p('原片先把 meta-learn X to improve learn Y 拆開。X 可以是參數初始化、最佳化策略、網路架構、距離函數或超參數。這些都是平常設計學習程序時會做的選擇。')+
 p('本研究把 X 定為共享 encoder 的初始化，Y 定為低資源端到端語音辨識。後面的所有 outer gradient 都指向這組初值。')+
 frame(VID,200,'投影片列出五種 meta-learn 對象：初始化、optimizer、架構、距離與超參數。'),refs(2,200))

add('the-task-unit-follows-the-application','一個任務可以是一個人、一種語言或一個領域',
 p('「任務」要隨應用定義。Speaker adaptation 可把每位說話者當一個任務；機器翻譯可按語言區分；對話生成可按領域區分。這篇把語言當任務，所以跨任務學到的是跨語言的起點。')+
 frame(VID,260,'原片的三個任務切法：speaker、language、domain。')+
 p('原片也列出電腦視覺、強化學習、翻譯、對話和說話者適應，讓讀者看到同一個 meta-learning 架構可以換成哪些工作。')+
 frame(VID,220,'Meta learning 的五類應用；本篇接著聚焦於端到端 ASR。'),refs([1,2],220))

add('why-initialization-for-end-to-end-asr','端到端模型很吃資料，起點就值得認真設計',
 p('端到端 ASR 把聲學輸入一路接到文字，省去許多手工分段與中間標籤。模型訓練仍需要大量成對資料；對低資源語言，好的預訓練起點能讓少量錄音發揮更大作用。')+
 p('作者選 MAML 來學初始化，因為它透過 loss 與梯度定義適應程序。原論文使用 CTC 架構；方法本身改的是最佳化流程。')+
 frame(VID,320,'本篇把「參數初始化」與「低資源端到端語音辨識」接起來，每種語言是一個任務。'),refs([1,2],320))

add('shared-encoder-language-specific-heads','聲音表徵共用，最後的字元輸出依語言分開',
 p('論文的模型先把每個時間格的聲學特徵送入共享 encoder，再送到對應語言的輸出頭。共同參數 θ 負責聲音表徵；θₕ,ₗ 負責第 l 種語言的字元 softmax。每種語言可以有自己的字元集合。')+
 paper_figure(SID,2,'原論文第 2 頁 Figure 2：下方是共享 encoder，上方分成語言輸出頭；同頁列出 CTC 路徑機率與 Learn 定義。')+
 p('新語言適應時，共享 encoder 與新語言的輸出頭一起學。外層 meta update 則只改共享 encoder；這個分工會在五參數小模型裡逐格展開。'),refs([2,3]),['M03'])

add('eighty-three-inputs-and-the-ctc-time-axis','83 維特徵如何走到較短的輸出時間軸',
 p('原實驗每個時間格使用 80 維 Mel-filterbank 加 3 維 pitch，共 83 維。分析窗長 25 ms，每 10 ms 前進一格。共享 encoder 包含 6 層 VGG 特徵抽取與降採樣，再接 6 層雙向 LSTM，每個方向 360 個 cells。')+
 p('輸入長度記 T，降採樣後輸出長度記 L′，正確文字長度記 L。CTC 要處理的正是 L′ 個時間格與 L 個文字符號之間的對齊。兩個方向的 LSTM 狀態合在一起，逐格形成輸出頭看到的表徵。'),refs([2,3]))

add('ctc-keeps-all-valid-alignments','CTC：把所有能收成正確文字的路徑加起來',
 p('假設符號只有 blank、A、B，模型在每格給三個機率。一條路徑可能是 A–A–B，也可能是 A–blank–B。先合併相鄰重複，再移除 blank，兩條都得到 AB。')+
 p('目標文字的機率，是所有合法路徑機率的總和。每條路徑的機率則把每格選到的機率相乘。A–blank–A 會留下 AA，因此合併重複與移除 blank 的順序很重要。')+
 math(r'P(C\mid X)=\sum_{\pi\in Z(C)}P(\pi\mid X)')+
 math(r'P(\pi\mid X)=\prod_{t=1}^{L\prime}p_{t,\pi_t}')+
 p('原論文 Eq.2 使用近似號。這裡的等號沿 CTC 的機率模型定義：給定整段輸入 X 後，路徑上的各時間格採條件獨立分解。每格 pₜ 本身可以由看過上下文的 encoder 產生；論文使用的雙向 LSTM 就把前後文放進每格表徵。'),refs(2),['M01'])

add('five-paths-for-ab','三個時間格，AB 有哪五條合法路徑？',
 p('小例 M01 的三格 logits 已完整給定，softmax 機率如下。枚舉 3³=27 條路徑後，五條收成 AB。')+
 matrix(R['M01']['probabilities'],'時間格',['blank','A','B'])+
 table(['路徑索引（0 blank／1 A／2 B）','路徑機率','在AB條件下的機率'],[[str(r['alignment']),r['probability'],r['conditional_probability']] for r in R['M01']['all_alignments'] if r['matches_target']])+
 p('五條相加得到 P(AB|X)='+fmt(R['M01']['target_probability'])+'，負對數 loss='+fmt(R['M01']['negative_log_likelihood'])+'。完整詳解與 Notebook 保留其餘二十二條的 collapse，改參數版則列出四格對 AA 的全部八十一條路徑。'),refs(2),['M01'])

add('ctc-gradient-is-probability-minus-occupancy','CTC 梯度：每格該把機率移到哪裡？',
 p('把合法路徑依各自機率重新加權，就能問：在「答案確定是 AB」的條件下，第 t 格有多大機率應該是某個符號？這就是條件 occupancy γ。每格 γ 的總和是 1。')+
 math(r'\frac{\partial(-\log P)}{\partial z_{t,k}}=p_{t,k}-\gamma_{t,k}')+
 matrix(R['M01']['occupation_conditional'],'時間格',['blank','A','B'])+
 p('若某格某符號的 γ 比目前 p 高，梯度為負，普通梯度下降就會提高該 logit。這個目標來自所有合法對齊共同決定。')+
 plot('ctc-occupancy','M01 實跑：左圖是各時間格的輸出機率，右圖是給定正確文字後的條件 occupancy。'),refs(2),['M01'])

add('cer-counts-character-edits','CER 從字元編輯數算起',
 p('訓練 loss 以 CTC 機率計算，結果表則報字元錯誤率 CER。把辨識字串改成 reference 所需的代換、刪除與插入數相加，再除以 reference 字元數。')+
 table(['reference','hypothesis','代換','刪除','插入','CER'],[[x['reference'],x['hypothesis'],x['substitute'],x['delete'],x['insert'],x['cer']] for x in R['M01']['cer_cases']])+
 p('這三句共 '+str(R['M01']['corpus_errors'])+' 個錯誤、'+str(R['M01']['corpus_reference_characters'])+' 個 reference 字元，所以合併 CER='+fmt(R['M01']['corpus_cer'])+'。逐句 CER 簡單平均則為 '+fmt(R['M01']['macro_utterance_cer'])+'；句長不同，兩種加權就會給不同數字。'),refs([2,3]),['M01'])

add('maml-scores-the-model-after-adaptation','MAML 評分的時間點，在適應之後',
 p('假設一組初值目前在甲語言表現普通，但只調一步就進步很多；另一組初值目前較好，調一步卻改善很少。MAML 把評分點放在適應後，就有機會偏好前者。')+
 frame(VID,340,'原片將目標寫成：從 θ* 出發，在 meta-test 的新任務只走少數梯度步，就能降低 loss。')+
 p('後面的 argmin 是最佳化目標。實際訓練用有限次梯度更新，原實驗每次 inner learn 只做一步 SGD。'),refs([2,3],340),['M02'])

add('write-the-inner-step-with-a-learning-rate','把 inner step 的資料與步長寫完整',
 p('原片用 θ′ 表示走過一步的參數，公式省略了步長。展開計算時，我們把 inner learning rate 寫成 α，並把每個任務自己的適應結果標成 θ′ₖ。')+
 math(r'\theta_k\prime=\theta-\alpha\nabla_\theta L_{\mathrm{tr},k}(\theta)')+
 p('support 資料決定這一步往哪裡走；query 資料在 θ′ₖ 上算分。對每個來源任務都各走一步，再把 query loss 彙整。')+
 frame(VID,380,'原片在 θ′ 上評量各來源語言的 loss；講義把學習率與 support/query 角色補入計算。'),refs([2,3],380),['M02'])

add('the-meta-objective-and-the-outer-step','外層更新：讓共同起點更容易適應',
 p('原論文以任務與兩批樣本的期望寫 meta-objective。以下小例用兩個任務的平均表示同一個計算流程，外層步長記 η。')+
 math(r'J(\theta)=\frac1K\sum_kL_{\mathrm{q},k}(\theta_k\prime)')+
 math(r'\theta_{\mathrm{new}}=\theta-\eta\nabla_\theta J(\theta)')+
 p('梯度要回到最早的 θ，所以它會穿過「先更新一次」這個運算。這也是 MAML 會出現二階導數的地方。'),refs(3),['M02'])

add('where-the-hessian-enters','多出來的 Hessian，來自更新這一步的 Jacobian',
 p('令 Hₖ 是 support loss 對初值 θ 的 Hessian。把 inner step 對 θ 微分，就得到 I−αHₖ。Query loss 的梯度再乘回這個 Jacobian，才回到原本的起點。')+
 math(r'J_k=I-\alpha H_k')+
 math(r'g_k=J_k^T\nabla_{\theta_k\prime}L_{\mathrm{q},k}')+
 p('Hessian 描述的是：初值稍微改動時，support 梯度本身怎麼跟著改。原片的示意圖用箭頭表達適應，這裡把箭頭對初值的依賴寫成可算的矩陣。'),refs(3),['M02'])

add('fomaml-uses-the-adapted-gradient','FOMAML：把適應後的梯度直接拿回起點',
 p('原論文為了計算效率採用 first-order MAML：先照常做 inner SGD，再在適應後的模型算 query gradient，外層直接使用這個梯度。式子裡省略 I−αHₖ 的修正。')+
 math(r'g_k^{\mathrm{FO}}=\nabla_{\theta_k\prime}L_{\mathrm{q},k}')+
 p('所以 FOMAML 仍然使用適應後參數，也仍然有 support/query 兩批資料。小例同時保存完整 MAML 與 FOMAML 的數值，讓省略的項有具體大小可以比較。'),refs(3),['M02','M03'])

add('a-two-dimensional-meta-gradient','用兩個二維任務，算出三種方向',
 p('M02 把每個語言的 support/query loss 都設成二次曲面。共同初值 θ=(0.25,−0.4)，inner 步長 α=0.2，outer 步長 η=0.25。兩個任務的中心與 Hessian 全放在詳解輸入表。')+
 table(['方法','第一格梯度','第二格梯度','更新後第一格','更新後第二格'],[[m]+v['gradient']+v['updated_theta'] for m,v in R['M02']['updates'].items()])+
 p('完整 MAML 會把各任務 query 梯度乘回自己的 inner Jacobian；FOMAML 直接平均 query 梯度；MultiASR 則平均當前 support 梯度。三者從同一點出發，目標不同，走的方向也不同。'),refs(3),['M02'])

add('a-five-parameter-language-model','把共享 encoder 與語言頭縮成五個參數',
 p('M03 用一個可逐格算完的二分類網路展開參數分工。共享 encoder 為 e=(u₀,u₁,b)，輸出 h=tanh(x₀u₀+x₁u₁+b)；各語言自己的輸出頭為 (a,c)，logit 是 z=ah+c，機率是 sigmoid(z)。')+
 p('每個語言各給兩筆 support 和兩筆 query，使用平均 binary cross-entropy。這裡的兩類讓梯度表能完整列出；前面的 M01 已經把 ASR 的 CTC 對齊全部算過。')+
 table(['參數','共享／語言A／語言B'],[['u0',.3],['u1',-.2],['b',.1],['A: a,c','0.7, −0.1'],['B: a,c','−0.6, 0.2']]),refs([2,3]),['M03'])

add('inner-update-changes-encoder-and-head','Inner step 同時改 encoder 與語言頭',
 p('把每個語言的參數排成 v=(u₀,u₁,b,a,c)。每筆樣本先算 h、z、p，再將 BCE 梯度回傳到五個參數。兩筆 support 梯度取平均後，一起做 v′=v−αg。')+
 table(['語言','參數','初值','support平均梯度','inner後'],[[t['name'],name,t['initial_parameters'][i],t['support']['gradient'][i],t['adapted_parameters'][i]] for t in R['M03']['episode']['tasks'] for i,name in enumerate(R['M03']['parameter_order'])])+
 p('這一步讓同一個 encoder 初值分成兩份局部參數。每份只服務當前語言的 query；外層再把它們對起點的建議彙整。'),refs(3),['M03'])

add('the-language-head-also-carries-an-encoder-gradient','語言頭雖不做 outer update，梯度路徑仍經過它',
 p('完整 MAML 要看初始 encoder 改動後，局部適應的結果怎麼變。Encoder 會影響適應後的 encoder，也會透過 support 更新影響適應後的語言頭。兩條路都回到原先的三個 encoder 參數。')+
 math(r'g_e=J_{ee}^Tg_{e\prime}+J_{he}^Tg_{h\prime}')+
 p('其中 h 下標在這個分塊式表示 head 參數。下表把每個語言的兩條貢獻分開，數字相加就是完整 encoder meta-gradient。')+
 table(['語言','encoder座標','經encoder','經head','合計','FOMAML'],[[t['name'],i,t['maml_encoder_via_encoder'][i],t['maml_encoder_via_head'][i],t['maml_encoder_gradient'][i],t['fomaml_encoder_gradient'][i]] for t in R['M03']['episode']['tasks'] for i in range(3)])+
 plot('meta-gradients','M03 實跑：完整 encoder 梯度分成經 encoder 與經語言頭兩路，另列 FOMAML 的三格梯度。'),refs(3),['M03'])

add('only-the-shared-initialization-takes-the-outer-step','Outer step 只更新共同的三個數字',
 p('兩個任務的 encoder gradient 取平均，再用 η=0.3 更新共享 e。各語言頭在本小例每次局部適應都從題目給定的初值開始；表內「outer 後的頭」因此保留原值。')+
 table(['方法','更新後u0','更新後u1','更新後b','重新inner適應後平均query loss'],[[m]+v['updated_encoder']+[v['after']['mean_query_loss']] for m,v in R['M03']['outer_updates'].items()])+
 p('更新前平均 query loss 為 '+fmt(R['M03']['episode']['mean_query_loss'])+'。每個 after loss 都先用更新後的 encoder 重新做一次 support 適應，再到 query 評分，因此評分程序和訓練目標一致。'),refs(3),['M03'])

add('multilingual-pretraining-and-adaptation','把兩層程序接回 multilingual transfer',
 p('實際 ASR pipeline 先做 multilingual pretraining，再對目標語言 fine-tune。原片將前者對到 meta-train，後者對到 meta-test：前半段學共同初值，後半段在新語言調整。')+
 frame(VID,440,'預訓練與適應兩階段，分別接到 meta-train／meta-test。'),refs([1,3],440))

add('multiasr-scores-the-current-parameters','MultiASR 把分數算在當前參數',
 p('MultiASR 直接把來源語言的訓練 loss 加起來，找一組同時適合這些語言的參數，之後同樣拿去做新語言微調。它在預訓練目標裡評量的是當前 θ。')+
 math(r'J_{\mathrm{multi}}(\theta)=\frac1K\sum_kL_{\mathrm{tr},k}(\theta)')+
 frame(VID,480,'MultiASR 的公式直接使用 θ；MetaASR 的公式在適應後 θ′ 上算 query loss。'),refs(3,480),['M02'])

add('read-the-two-loss-landscapes','兩張曲面圖，差在挑起點的標準',
 p('原片的綠、藍曲線分別表示兩個任務的 loss。MetaASR 圖中，共同起點再分別沿兩條箭頭適應，到各自較低的位置。它偏好的起點，是兩個適應後結果合起來較好。')+
 frame(VID,500,'MetaASR 圖：共同起點先分別適應到 θ′₁ 與 θ′₂，再看兩個任務的 loss。')+
 p('MultiASR 圖則先找目前兩個來源 loss 合起來低的位置。要讀懂它，先看虛線標出的起點，再接回預訓練結束後仍會做的目標語言微調。')+
 frame(VID,540,'MultiASR 圖：虛線標出以目前來源 loss 選出的共同參數。'),refs([1,3],500),['M02'])

add('solve-both-quadratic-starting-points','把示意曲面換成可解的二次式',
 p('M02 的兩個二次任務能直接解出共同初值。完整 MAML 的線性方程是 Aθ=d，其中 A 是各任務 JᵀHqJ 的平均；MultiASR 則用各任務 Htr 的平均。')+
 table(['最佳化目標','第一格初值','第二格初值','平均support loss','一步後平均query loss'],[
 ['MAML']+R['M02']['maml_optimum']+[R['M02']['at_maml_optimum']['mean_train_loss'],R['M02']['at_maml_optimum']['mean_query_loss']],
 ['MultiASR']+R['M02']['multi_optimum']+[R['M02']['at_multi_optimum']['mean_train_loss'],R['M02']['at_multi_optimum']['mean_query_loss']]])+
 p('兩點各自把自己的目標壓到最低。把兩種 loss 同時列出，能看到「現在在來源任務做得好」與「更新一步後在 query 做得好」分別如何決定起點。'),refs([1,3]),['M02'])

add('run-every-pretraining-update','每個方法真的走六步，再送到目標任務',
 p('M04 沿同一組二次任務，讓 MAML、FOMAML、MultiASR 各從 (0.25,−0.4) 出發，做六次外層更新。每一步的任務梯度、平均梯度與參數都完整保存。')+
 p('目標任務另給一個二次 loss。對每個 checkpoint，都複製那一刻的參數，在目標任務做四步 GD。第 0 點也照樣適應，所以整條曲線有七個可以公平比較的點。')+
 table(['方法','最終初值θ0','最終初值θ1','目標適應四步後loss'],[[m]+v['final_theta']+[v['final_target_loss']] for m,v in R['M04']['methods'].items()]),refs([3,4]),['M04'])

add('which-starting-point-wins-depends-on-the-target','換目標任務，最佳起點也會換',
 p('預設目標中心是 (0.1,−0.2)，六步預訓練後，MultiASR 在目標上適應四步得到最低 loss。改參數版把目標中心換成 (0.6,0.8)，並調整初值與步長，最終則由 FOMAML 取得最低目標 loss。')+
 table(['設定','MAML','FOMAML','MultiASR'],[['default']+[R['M04']['methods'][m]['final_target_loss'] for m in ['maml','fomaml','multi']],['custom']+[RC['M04']['methods'][m]['final_target_loss'] for m in ['maml','fomaml','multi']]])+
 p('兩組結果都可以從各自的目標中心與更新軌跡追出來。挑預訓練方式時，最直接的比較是照實際適應程序跑完，再看目標任務結果。')+
 plot('checkpoint-transfer','M04 實跑：每個預訓練 checkpoint 分別記來源 loss，以及重新在目標任務適應後的 loss。'),refs([3,4]),['M04'])

add('babel-sources-and-targets-in-the-recording','影片的六個來源語言與四個目標語言',
 p('實驗使用 IARPA BABEL 的 conversational telephone speech。影片列六個來源語言：Bengali、Tagalog、Zulu、Turkish、Telugu、Lithuanian；目標語言是 Vietnamese、Swahili、Tamil、Kurmanji。')+
 p('影片將 Full Language Pack 寫成 40–80 小時，Limited Language Pack 寫成其中 10 小時。後面 FLP 表評估較多目標資料；checkpoint 曲線則使用 LLP。')+
 frame(VID,620,'原片設定頁：來源含 Te（Telugu）、FLP 40–80h、LLP 10h，以及四個目標語言。'),refs(3,620))

add('keep-the-recording-and-v1-versions-visible','把原片與 arXiv v1 的設定分開列',
 p('公開 v1 與影片有幾個直接影響讀表的差異。來源語言清單、LLP 描述與實驗數字都依各自原文列在下面，閱讀結果時先選對版本。')+
 table(['項目','2020原片','2019 arXiv v1'],[
 ['來源語言','Bn Tl Zu Tr Te Lt','Bn Tl Zu Tr Lt Gn'],['Te／Gn','Telugu','Guarani'],
 ['LLP文字','10小時、FLP子集','FLP的10%'],['FLP random Vi／Sw','56.5／45.3','71.8／47.5'],
 ['曲線圖例','藍Meta、紅Multi','藍Multi、紅Meta'],['展示的曲線目標','Vi與Sw','兩圖都是Sw']])+
 p('作者網站的 PDF 連到這份 arXiv v1；ICASSP 與 NTU 典藏列出正式發表 DOI 與 7844–7848 頁。來源入口會保留出版資訊，逐頁講解採這裡實際列出的公開 v1。'),refs([3,4],620))

add('choose-checkpoints-on-the-other-three-languages','替一種目標語言挑 checkpoint，用另外三種語言驗證',
 p('原實驗兩種預訓練方法都跑 100K steps。要適應某個目標語言時，用其餘三種目標語言的 LLP 作 validation，決定採用哪個預訓練 checkpoint。例如最後評 Vietnamese，就用 Swahili、Tamil、Kurmanji 的驗證表現挑起點。')+
 p('M05 給四個 checkpoint 的完整錯誤數表，讓這個「留下誰、用誰選」能逐格重算。預設以三種驗證語言各自 CER 的平均挑選；改參數版則以合併錯誤數／合併字數挑選。')+
 table(['最後目標','用來選的三語言','選到checkpoint','該點test CER'],[[r['target'],', '.join(r['validator_languages']),r['chosen_checkpoint'],r['selected_test_cer']] for r in R['M05']['heldout_targets']]),refs(3,620),['M05'])

add('fine-tuning-epochs-and-test-decoding','選好起點，還要把適應與解碼設定接上',
 p('原論文在目標 FLP 上 fine-tune 18 epochs，在 LLP 上 fine-tune 20 epochs。最終測試以 beam size 20 解碼，再用 5-gram language model 重排候選，形成 Table 1、Table 2 的 CER。')+
 p('讀這些表時，完整流程是：選來源語言與預訓練方法→100K steps 內的 checkpoint→其他三個目標語言 LLP 驗證選點→指定目標語言適應→beam search 與語言模型重排→測試 CER。'),refs(3))

add('all-twenty-eight-recording-flp-values','原片 FLP 表：把十二組比較全部攤開',
 p('下表保留原片全部 28 個 CER 值。random 每個目標語言一個值；三種來源組合各有 Multi／Meta 一對。單位都是百分比，較低較好。')+
 original_table('video_flp')+
 frame(VID,660,'原片 FLP 表完整數字；這張動畫先強調 Meta 相對 random 的結果。'),refs(None,660),['M06'])

add('the-kurmanji-cell-and-the-always-claim','Kurmanji 這一格，直接算出 1.1 個百分點',
 p('原片口述將 MetaASR 概括為 always better。逐格讀原表，十二組 Meta／Multi 比較有十一組改善；Tr–Te–Lt→Kurmanji 這格是 Multi 58.8、Meta 59.9，Meta 高 1.1 個百分點。')+
 p('相對 Multi 的降低量是 58.8−59.9=−1.1 個百分點，相對降低約 −1.8707483%。對 random 61.1 比，Meta 59.9 仍低 1.2 個百分點。把比較對象寫出來，這兩個結果就很好讀。')+
 frame(VID,720,'原片第二個比較動畫強調 Meta 與 Multi；Kurmanji／Tr–Te–Lt 的 58.8 與 59.9 是表內例外。'),refs(None,720),['M06'])

add('the-v1-flp-table','arXiv v1 的 FLP 表，使用它自己的數字',
 p('公開 v1 的來源組合含 Gn，原表十二格 Meta 都低於同格 Multi。以 Swahili 為例，random 是 47.5，三組 Multi 是 48.1、57.2、48.8，而 Meta 是 41.4、41.8、42.9。')+
 original_table('arxiv_v1_flp')+
 p('因此這個版本的表支持 Meta 在十二組上優於 Multi；Multi 相對 random 則有不同結果。每種方法各自對照同一欄 baseline，能看到預訓練的方向與來源組合效果。'),refs(3),['M06'])

add('the-v1-llp-table-and-tamil','LLP 的 Tamil：前兩組退步，第三組改善',
 p('v1 的 LLP 表把目標資料縮小。Tamil random CER 是 72.4；Bn–Tl–Zu 的 Meta 為 73.7，Tr–Lt–Gn 為 74.7，兩組都比各自 Multi 與 random 高。六語言一起預訓練時，Meta 為 68.2，低於 Multi 70.0，也低於 random。')+
 original_table('arxiv_v1_llp')+
 p('完整十二格中，Meta 比 Multi 與 random 都各贏十格。把 Tamil 的三組拆開，能保留原文對低資源情況的討論，也看到六語言組合帶來的改善。')+
 paper_figure(SID,4,'原論文第 4 頁：LLP 完整表、兩張 Swahili dev 曲線與結論。'),refs(4),['M06'])

add('percentage-points-and-relative-reduction','降低 10 點，與相對降低 20%，各自怎麼算',
 p('用原片 Bn–Tl–Zu→Vietnamese 為例，Multi 60.9、Meta 49.6。絕對降低 11.3 個百分點；相對降低是 11.3/60.9，約 18.555% 。M06 同時列這兩欄，所有格都沿同一條公式。')+
 math(r'\Delta_{\mathrm{pp}}=\mathrm{CER}_{\mathrm{ref}}-\mathrm{CER}_{\mathrm{meta}}')+
 math(r'\Delta_{\mathrm{rel}}=100\frac{\Delta_{\mathrm{pp}}}{\mathrm{CER}_{\mathrm{ref}}}')+
 p('M05 也分別顯示 macro 與 pooled CER：一個給每種語言相同權重，一個給每個 reference 字元相同權重。結果表使用哪個分母，會直接影響比較。'),refs([3,4]),['M05','M06'])

add('variation-across-source-language-groups','換來源語言時，結果波動有多大？',
 p('論文也關心初始化對來源語言組合是否敏感。M06 沿三組來源語言計算每個目標語言的均值與標準差，分母使用 3，直接描述這三個已報設定的分散程度。')+
 table(['原片目標','Multi平均','Meta平均','Multi標準差','Meta標準差'],[[x['target'],x['multi_mean'],x['meta_mean'],x['multi_population_std'],x['meta_population_std']] for x in R['M06']['tables']['video_flp']['target_statistics']])+
 p('原片這四個目標的 Meta 標準差都較小。M06 也列出 v1 LLP；Tamil 在該設定下，Meta 標準差約 2.857738，高於 Multi 的 1.657977。沿各自版本與資料量比較，就能看到哪些組合較穩定。')+
 plot('cer-originals','M06 實跑：三份原表各自保留原始 Multi／Meta CER，虛線顯示各版本的 random baseline。'),refs([3,4]),['M06'])

add('what-one-learning-curve-point-means','曲線上一個點，已經包含一次目標適應',
 p('原片先解釋曲線讀法：橫軸 x 是來源語言預訓練步數；取出那個 checkpoint，在目標語言適應，再把目標 dev CER 畫成縱軸 y。講者用約 20K steps、56% CER 示範如何讀一點。')+
 p('論文的 LLP 曲線對每個 checkpoint 都 fine-tune 20 epochs，再取 validation 過程中的最低 CER。它呈現的是起點經過適應後的效果。')+
 frame(VID,740,'每一個點由「來源預訓練 checkpoint→目標語言適應→dev CER」產生；圖例藍色是 Meta、紅色是 Multi。'),refs(4,740),['M04'])

add('vietnamese-checkpoint-curve','Vietnamese 曲線：先看圖例，再看趨勢與回升',
 p('這張原片曲線以 Bn、Tl、Zu 預訓練，再適應 Vietnamese LLP。藍色 Meta 在多數 checkpoint 比紅色 Multi 低，前段下降後也有回升；黑色虛線是這張 dev 實驗的 no-pretrain 參考。')+
 p('例如 50K 之後藍線往上，到 90K 附近又下降。選 checkpoint 的程序因此有實際作用。這張圖的 dev 參考值要沿此圖讀，FLP 測試表則沿它自己的資料設定。')+
 frame(VID,780,'來源 Bn／Tl／Zu、目標 Vietnamese LLP 的原始 dev CER 曲線，包含後段回升。'),refs(None,780))

add('swahili-checkpoint-curve','Swahili 曲線：適應後的差距較明顯',
 p('同一組來源語言轉到 Swahili LLP 時，藍色 Meta 在前段下降，後段維持比紅色 Multi 較低的 dev CER。紅線在 no-pretrain 虛線附近上下起伏。')+
 p('這是原片用來說明「預訓練往後走時，起點對新語言的可適應性」的例子。每個點都要經過目標適應，才能觀察到這個差距。')+
 frame(VID,800,'Bn／Tl／Zu→Swahili LLP 的原片曲線；藍Meta與紅Multi的圖例位於左下角。'),refs(None,800))

add('the-two-paper-curves-have-their-own-legend','論文的兩張曲線，顏色與原片相反',
 p('v1 第 4 頁兩張圖的目標都是 Swahili LLP：一張用 Bn–Tl–Zu 預訓練，另一張用全部六個來源語言。論文圖例是藍色 Multi、紅色 Meta，閱讀時沿各圖自己的圖例走。')+
 p('兩圖都展示 Meta 初始化的適應結果隨來源預訓練整體改善，以及 Multi 在部分區段對新語言適應變差的現象。曲線的每個數值點沒有附完整機讀表；講義保留完整原圖並描述可直接看出的趨勢。'),refs(4))

add('read-less-overfitting-through-the-target-curve','「較少過度配合來源語言」是怎麼觀察的？',
 p('原片列兩個評估方向：一是最終 error rate，二是來源預訓練更久後，目標適應表現如何變化。若來源訓練一直進行，目標適應後 CER 卻升高，這個起點就愈來愈不利於當前目標。')+
 p('MetaASR 將適應過程放進預訓練目標，作者據這些目標 dev 曲線討論來源過擬合。M04 的小例也同時列來源 loss 與目標適應 loss，讓這個觀察能用實際數字重走一遍。')+
 frame(VID,560,'原片列出最終表現與來源過擬合兩個評估方向，後面的表格與曲線分別回應它們。'),refs([3,4],560),['M04'])

add('the-public-code-and-the-recomputable-example','作者公開程式做 cross-accent，這裡的小例直接跑更新',
 p('作者網站的 Code 入口連到 MetaASR-CrossAccent。README 明寫公開版本把任務換成口音，因為原論文的 BABEL 跨語言語料需要授權。程式提供 FOMAML、Reptile 與 multi-task 的預訓練接口，README 也說明 Transformer 路線與保留的 VGG-BLSTM CTC 模型。')+
 p('本講義的六組算例把輸入、每一步機率、梯度與更新直接放進兩本 Notebook。先改二維曲面的中心與步長，再改五參數網路的 support/query，就能看出訓練目標如何影響共同起點。')+
 p('<a href="sources/code/meta-asr-crossaccent/README.md">已保存的作者 README</a> · <a href="https://github.com/sunprinceS/MetaASR-CrossAccent">作者程式</a>'),[{'source':'meta-asr-code-readme'}],['M01','M02','M03','M04','M05','M06'])

add('future-work-and-a-useful-next-experiment','下一步：換語言組合，或換成另一種適應工作',
 p('原片結尾提出兩條路：測試更多來源／目標語言組合，以及把學初始化的做法用到 ASR 以外的應用。口述舉到語音合成與 voice conversion，這些在這場分享中屬於後續研究方向。')+
 p('自己跑完六題後，可以先保留來源任務，只改 M04 的目標中心，觀察哪一種起點最合適；再改 M03 的 support 與 query 分布，追出兩條 encoder 梯度怎麼改變。實際比較時沿同一個「適應後再評分」流程，就能把選擇落到具體結果。')+
 frame(VID,820,'結論頁提出更多語言組合及 ASR 以外應用，接著是聯絡頁與片尾。'),refs(4,820),['M03','M04'])

save(f'sources/notes/{P}-meta-asr-body.json',body)
for n,chunk in enumerate([body[:17],body[17:33],body[33:]],1):save(f'sources/notes/{P}-meta-asr-body-part{n}.json',chunk)
print(json.dumps({'sections':len(body),'figures':sum(x['html'].count('<figure>') for x in body),'source_refs':sum(len(x['source_refs']) for x in body)},ensure_ascii=False))
