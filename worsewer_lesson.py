from lesson_common import *

LID = 'worse-wer-better-bleu-2020'
VIDEO = 'OybkIdSNKSc'
PAPER = 'worse-wer-bleu-acl2020'
RESULTS = json.loads((ROOT/'assets/labs/conference_asr_separation_2020/worsewer/results-default.json').read_text())
BODY = []


def add(sid, title, html, seconds=None, pages=(), extra=(), groups=()):
    refs = ([{'source': 'video-' + VIDEO, 'seconds': seconds}] if seconds is not None else [])
    refs += [{'source': PAPER, 'page': pg} for pg in pages]
    refs += list(extra)
    BODY.append(section(sid, title, html, refs, list(groups)))


add('translation-keeps-the-meaning', '少錯幾個字，為什麼還會翻得比較差？',
    p('這篇從一句很日常的話開始：<strong>The food in Taiwan is really tasty.</strong> 一個辨識器把 food 聽成 foot，另一個辨識器只留下「The food Taiwan tasty」。前者文法完整、只錯一個字；後者少了三個字，卻還保留「台灣的食物很好吃」的主要意思。接下來要翻譯時，你會希望中間表示留下什麼？') +
    p('Shun-Po Chuang 在這場 ACL 2020 分享裡，把問題落在模型的中間層：讓語音辨識 decoder 產生的向量，朝預訓練詞向量靠近，再交給翻譯 decoder。原片以 cosine softmax 為主；原論文還提供直接 cosine distance、40 小時資料、幾何分析與詞向量來源的完整比較。'), 0, [1])

add('speech-to-text-in-another-language', '輸入是一種語言的聲音，輸出是另一種語言的文字',
    p('Speech translation（ST）要把來源語言的聲音直接轉成目標語言文字。原研究做的是西班牙語語音 → 英文文字。對照熟悉的串接流程，先做 ASR 會得到西班牙語逐字稿，再交給機器翻譯；這篇採用一個共同訓練的網路，裡面同時有辨識與翻譯兩條任務。') +
    frame(VIDEO, 40, '原片先定義 ST：來源語言的語音，經模型輸出目標語言文字。') +
    p('同一個輸入會配兩種訓練答案：來源語言的轉寫，以及目標語言的譯文。後面另加入的單語文字，則用來先訓練來源語言詞向量。這三種資料各自提供聲音內容、翻譯目標與詞彙關係。'), 26, [1, 3])

add('two-locations-two-metrics', 'WER 看辨識端，BLEU 看翻譯端',
    frame(VIDEO, 60, 'WER 標在來源語言辨識端；BLEU 標在最終翻譯文字端。') +
    p('WER 逐字計算辨識稿與正確轉寫的編輯距離，越低越好。BLEU 比較譯文與參考譯文的詞組重疊，再納入長度懲罰，越高越好。選這個 ST 模型的 checkpoint 時，作者用開發集 BLEU；WER 則用來觀察中間辨識器發生了什麼變化。') +
    p('原片的問題很具體：如果中間辨識器把有限的表示能力用在語意上，最後翻譯能否受益？後面的四組 dev/test 比較，會把 WER 與 BLEU 並排回答。'), 48, [3, 4], [{'source':'bleu-acl2002','page':5}])

add('food-versus-foot', '原例：一個替換，對上三個刪除',
    frame(VIDEO, 100, '正確句含 food；上方辨識結果把它換成 foot，下方刪掉 in、is、really。原圖標出 WER 約 0.143 與 0.43。') +
    table(['句子', '替換 S', '刪除 D', '插入 I', 'WER'], [
        ['the food in taiwan is really tasty', 0, 0, 0, '0/7 = 0'],
        ['the foot in taiwan is really tasty', 1, 0, 0, '1/7 ≈ 0.142857'],
        ['the food taiwan tasty', 0, 3, 0, '3/7 ≈ 0.428571']]) +
    p('這裡先去掉標點、統一小寫，參考句共有七個字。foot 把談論的東西從「食物」改成「腳」；省略 in、is、really 則留下 food、Taiwan、tasty 三個關鍵內容詞。原片用這個例子，說明為何值得讓模型直接學語意相關的表示。'), 82, [1], groups=['W01'])

add('wer-dynamic-program', '每一步對齊都列出來：WER 的分母固定是參考長度',
    p('對齊從空字串開始。把前 i 個參考字和前 j 個辨識字配起來，最後一步只有三種選擇：配對／替換、刪除參考字、插入辨識字。每格保留這三條路的最小成本，走到右下角，再回頭找出用了哪些操作。') +
    math(r'\begin{aligned}D_{i,j}=\min\{&D_{i-1,j-1}+\delta_{i,j},\\&D_{i-1,j}+1,\\&D_{i,j-1}+1\}\end{aligned}') +
    p('字相同時 δ＝0，不同時 δ＝1；邊界 D<sub>i,0</sub>＝i、D<sub>0,j</sub>＝j。W01 會列完整矩陣與回溯。本例遇同分時按對角線、刪除、插入選路，最終最小成本相同。') +
    math(r'\mathrm{WER}=\frac{S+D+I}{N}') +
    p('若辨識器一直重複輸出，插入數可以超過參考長度，WER 就會超過 100%。例如 custom 的四字參考「we enjoy good food」，辨識稿多插入五個 good，WER＝5/4＝125%。論文後面也提到 CD 的 WER 超過 100%。'), 82, [4], groups=['W01'])

add('ordinary-recognition-head', '一般辨識頭把 hidden state 變成字的機率',
    frame(VIDEO, 140, '來源 decoder 的綠色 hidden state，經線性轉換與 softmax 產生各字機率；圖以 Music 為例。') +
    p('通常每一步先產生 hidden state s，再經線性層得到詞表大小的 logits。softmax 將它們轉成機率，負 log likelihood 推高正確字的機率。輸出層權重由這份辨識資料學出來，來源詞彙彼此的關係也就在訓練過程中逐漸形成。') +
    math(r'\begin{aligned}z&=Ws+b,\\p_v&=\frac{e^{z_v}}{\sum_u e^{z_u}},\\\ell&=-\log p_y.\end{aligned}') +
    p('作者接下來想引入一套現成的詞彙幾何：單語文字裡已經學到的詞向量。來源 decoder 的狀態會同時影響辨識目標與翻譯輸入，因此這一層是改動的落點。'), 129, [1, 2])

add('embeddings-from-extra-text', '把額外文字學到的關係，帶進語音表示',
    frame(VIDEO, 160, '原片把 Music、Song、Melody 畫在附近，Dog／Animal 與 Fruit／Apple 各自聚在另一區，示意詞向量的關係。') +
    frame(VIDEO, 180, '預訓練詞向量由額外單語文字取得；箭頭把這些關係接到來源 decoder 的訓練。') +
    p('假設目前對應的正確字是 Music，希望 decoder 產生的表示靠近 Music 的詞向量。Song、Melody 本來就與它靠近，模型因此得到一個有鄰近關係的學習目標。原研究使用西班牙語 Wikipedia 的 FastText 詞向量；這份額外文字在預訓練詞向量時使用，不需要逐句配對語音。') +
    p('圖上的點是講者用來解釋概念的示意排列。實驗中的詞向量由語料訓練得來，後面會用檢索與幾何分析，檢查聲音預測出的表示是否真的靠近那個空間。'), 148, [1, 3])

add('fixed-embedding-learned-projection', '固定詞向量，更新 decoder 與投影層',
    frame(VIDEO, 200, '原片明列固定預訓練詞向量，訓練期間更新來源 decoder 的參數。') +
    p('詞向量表 Ê 在這個 ST 訓練階段保持固定。decoder 的 hidden state 經過一個可學的線性投影 f<sub>θ</sub>，變成與詞向量相同維度的 e。這樣 decoder 本身可以用 1024 維狀態，詞向量維度另設為 D。') +
    math(r'\begin{aligned}e_m&=f_\theta(\hat s_m),\\\hat E&=\{\hat e_1,\ldots,\hat e_{|V|}\}.\end{aligned}') +
    p('這個投影位在來源任務的輸出頭。翻譯 decoder 接收的仍是來源 decoder 的狀態序列 ŝ；來源 loss 的梯度透過投影層回到 ŝ，讓它逐步帶入詞向量提供的資訊。'), 189, [2])

add('cosine-distance-objective', 'CD：直接把正解的方向拉近',
    p('論文先試了最直接的方法：每一步只比較預測 e 與正確字的詞向量 ê<sub>y</sub>，最小化 1−cosine。向量完全同方向時 loss＝0，垂直時 loss＝1，反方向時 loss＝2。') +
    math(r'\begin{aligned}c_v&=\frac{e^\top\hat e_v}{\|e\|\|\hat e_v\|},\\\ell_{\mathrm{CD}}&=1-c_y.\end{aligned}') +
    p('CD 每次都把目前輸出往正確方向拉，其他詞沒有直接出現在這一步的目標裡。當許多高頻詞的方向都擠在同一區，預測集中到那一區也可能讓平均距離變小；下一節的 CS 會把整份詞表一起納入競爭。'), pages=[2, 4], groups=['W03'])

add('cosine-softmax-competition', 'CS：正解要贏過整份詞表',
    frame(VIDEO, 220, '預測向量與各固定詞向量算 cosine，接 softmax，再用正確字做 cross-entropy。圖右的 cosine 範圍是 −1 到 1。') +
    math(r'\begin{aligned}z_v&=c_v/\tau,\\p_v&=\frac{e^{z_v}}{\sum_u e^{z_u}},\\\ell_{\mathrm{CS}}&=-\log p_y.\end{aligned}') +
    p('只要別的詞仍很像，正解機率就會被分走。拿教學詞表來看：food＝(1,0)，meal＝(0.8,0.6)，music＝(0,1)，foot＝(−1,0)。預測 e＝(0.81,0.61) 幾乎與 meal 同方向，food 的 cosine 也有 0.799；當正解是 food 時，CS 會同時處理 food 與 meal 的競爭。') +
    table(['字', 'cosine', 'τ＝0.5 的機率'], [[name, c, prob] for name,c,prob in zip(['food','meal','music','foot'],RESULTS['W03']['cosine'],RESULTS['W03']['probabilities'])]), 202, [2, 3], groups=['W03'])

add('temperature-and-bounded-logits', 'cosine 只有 −1 到 1，溫度會改變競爭的力道',
    p('把 cosine 直接送入 softmax，分數最大差只有 2。若詞表有 8,000 個字，即使正解 cosine＝1、其餘全部＝−1，τ＝1 時正解機率的上界仍約 0.000923。原論文因此在 cosine 後除以正溫度 τ，讓模型能把相似度差距轉成足夠明顯的機率差距。') +
    math(r'p_y\leq\frac{1}{1+(V-1)e^{-2/\tau}}') +
    p('縮小 τ 會放大 logits 差距。同一份 cosine 的排名保持原樣，分布會更集中；若目前第一名是錯字，錯字也會得到更高機率。W04 會固定向量，逐一列出三種溫度的全機率。原論文說選擇適當 τ，六頁正文與附錄沒有給出實驗值；算例使用明列的 1、0.5、0.1。') +
    p('把預測向量乘上一個正數，cosine 分子與分母同時放大，結果維持不變。要改變判別結果，需要轉動方向，而不是只把向量變長。'), pages=[2, 3], groups=['W04'])

add('full-cosine-gradient', '梯度一路回到投影矩陣',
    p('W03 把所有向量當成直欄，e＝As＋b。先求每個 cosine 對 e 的梯度 J<sub>v</sub>，再乘上 CS 對 cosine 的梯度；這樣能看見每個競爭詞各自推了多少。') +
    math(r'J_v=\frac{\hat e_v}{\|e\|\|\hat e_v\|}-\frac{c_v e}{\|e\|^2}') +
    math(r'\begin{aligned}g_{c_v}&=(p_v-\mathbf1[v=y])/\tau,\\g_e&=\sum_v g_{c_v}J_v.\end{aligned}') +
    math(r'\begin{aligned}\nabla_A\ell&=g_es^\top,\\\nabla_b\ell&=g_e,\\\nabla_s\ell&=A^\top g_e.\end{aligned}') +
    p('CD 的 g<sub>e</sub> 直接是 −J<sub>y</sub>。兩種方法在算例都從同一個 A、b 出發，固定 s 與詞向量，只更新投影頭。CD loss 從 0.201185 降到 0.125294；CS loss 從 1.166379 降到 0.884781。詳解會列出各矩陣、梯度與更新後的全詞表機率。'), pages=[2, 3], groups=['W03'])

add('triangle-source-decoder', '三角形的第一條邊：聲音到來源 decoder',
    frame(VIDEO, 260, '藍色是 speech encoder 狀態，綠色是來源 decoder 狀態；來源 decoder 經 attention 讀取聲音，右方用正確轉寫計算辨識 loss。') +
    p('先把整段聲音編成 H＝(h₁,…,h<sub>T</sub>)。來源 decoder 在每一個字的位置，用 attention 從 H 取出相關內容，產生 ŝ<sub>m</sub>。原來的 ME 模型用這個狀態預測來源語言字，並與來源轉寫計算 cross-entropy。') +
    p('H 的時間格與來源文字的字數通常不同，attention 讓一個文字步驟能讀取多個聲音位置。這是圖裡藍色序列比綠色序列長的原因。'), 235, [1, 2])

add('triangle-two-attention-paths', '翻譯每一步，同時讀聲音與來源狀態',
    frame(VIDEO, 280, '目標語言 decoder 同時讀藍色 encoder 狀態與綠色來源 decoder 狀態，兩個任務共同訓練。') +
    p('三角形的另兩條邊通往翻譯 decoder：一條從 H 直接提供聲音內容；另一條從 ŝ 提供已經往來源文字組織過的表示。原論文圖 1 把兩個 attention context 串接，再送進目標 decoder。翻譯輸出一個字，就與目標語言答案計算一次負 log likelihood。') +
    paper_figure(PAPER, 2, '原論文圖 1：上方是三角形雙 attention；下方列出替換來源任務輸出頭的 CD 與 CS。') +
    p('W05 將這兩路縮成三個聲音狀態、兩個來源狀態與一個翻譯步驟。兩路各自做 softmax，分別加權平均後再串接；每一路權重都各自加總為 1。'), 265, [2], groups=['W05'])

add('replace-only-source-loss', '把辨識 loss 換成 CS，翻譯路徑接著共同學',
    frame(VIDEO, 286, '動畫紅框標出改動位置：來源端換成固定詞向量與 CS loss，翻譯端保留兩條 attention。', exact=True) +
    p('動畫把 L<sub>recog</sub> 換成 L<sub>CS</sub>。論文的完整寫法還包含兩條序列各自的長度平均，以及兩個任務權重 α、β：') +
    math(r'L=\frac{\alpha}{M}\sum_m\ell_{\mathrm{CS},m}+\frac{\beta}{Q}\sum_q\ell_{\mathrm{tgt},q}') +
    p('M 是來源文字步數、Q 是翻譯步數。長句如果直接相加，loss 會因 token 多而變大；先按各自長度平均，α 與 β 才能直接控制每個任務平均 loss 的比重。W05 使用兩個來源步、單一目標步，列出加權前後的值。'), 280, [2, 3], groups=['W05'])

add('source-state-receives-two-gradients', '同一個來源狀態，收到兩條梯度',
    p('來源狀態 S 一邊要靠近詞向量，一邊要讓目標 decoder 好翻譯。把兩項 loss 對 S 的梯度相加，就得到這一層實際更新的方向。這也說明實驗裡為何中間字錯率與最終翻譯分數可以走向不同方向。') +
    math(r'\nabla_SL=\frac{\alpha}{M}\nabla_SL_{\mathrm{CS}}+\frac{\beta}{Q}\nabla_SL_{\mathrm{tgt}}') +
    p('在 W05 的教學模型中，H、S、query 與輸出層都直接當成可更新變數，因此可以把兩條來源狀態梯度逐格攤開。預設一次更新後，總 loss 由 1.147657 降到 1.039898。完整研究裡，這些梯度再接著回傳到 LSTM 與 encoder。') +
    p('做來源辨識評估時，CS 用 argmax 取出字；翻譯模型的第二條 attention 讀的是連續 ŝ 序列。閱讀圖 1 時，沿著綠色狀態往下走，就能看出這個資訊通道。'), 280, [2, 4], groups=['W05'])

add('fisher-data-and-vocabularies', 'Fisher Spanish：40 與 160 小時，兩種資料量',
    frame(VIDEO, 300, '實驗方向是 Fisher Spanish 的西班牙語語音 → 英文文字。') +
    table(['項目', '原論文設定'], [
        ['訓練語音', '40 小時子集；160 小時完整設定'],
        ['來源辨識詞表', '8,000 個西班牙語字'],
        ['來源詞向量', '以 Wikipedia 訓練的 FastText'],
        ['目標文字', '10,000 個 BPE subwords'],
        ['checkpoint 選擇', '開發集 BLEU；每段語音有四份參考譯文'],
        ['訓練步數', '1,500,000 steps']]) +
    p('這張設定表把「詞」與「subword」分開：來源端的詞向量對應西班牙語字，翻譯端輸出英文 BPE 單元。原片只說資料名稱與方向，論文第 3 頁補上兩種資料量與前處理。'), 293, [3])

add('architecture-and-training-settings', 'encoder、decoder 與訓練設定',
    table(['部位', '設定'], [
        ['speech encoder', '3 層、512 維雙向 LSTM，另加卷積層'],
        ['時間壓縮', '總共 8 倍 down-sampling'],
        ['來源 decoder', '1 層、1024 維 LSTM'],
        ['目標 decoder', '2 層、1024 維 LSTM'],
        ['optimizer', 'Adadelta'],
        ['weight decay', '10⁻⁶'],
        ['目標 decoder 的 scheduled sampling', '原文記錄機率 0.8']]) +
    p('encoder 壓短時間序列，減少後續 attention 要看的格數；來源與翻譯 decoder 各自處理文字步數。詞向量投影層讓這些 hidden size 與詞向量維度可以分開選。後面的可執行小例會明列自己的所有初值、τ、α、β 與學習率，讓每一步都能直接重算。'), pages=[2, 3])

add('all-translation-results', '四種模型的完整 BLEU 表',
    frame(VIDEO, 360, '原片展示 160 小時設定：單任務、multitask、CS 三列；論文另外補上 CD 與 40 小時設定。') +
    table(['模型', '160h dev', '160h test', '40h dev', '40h test'], [
        ['SE：單任務',34.50,34.51,17.41,15.44],['ME：多任務',35.35,35.49,23.30,20.40],
        ['CD：cosine distance',33.06,33.65,23.53,20.87],['CS：cosine softmax',35.84,36.32,23.54,21.72]]) +
    p('SE 只保留翻譯任務。ME 加上來源辨識；CD 與 CS 再各自替換來源 loss。160 小時 test 中，ME 比 SE 多 0.98 BLEU；CS 再比 ME 多 0.83。CD 則比 ME 少 1.84，落在 SE 之下。') +
    p('40 小時 test 的差距更大：ME 比 SE 多 4.96，CD 比 ME 多 0.47，CS 比 ME 多 1.32。這裡最清楚的共同結果是：CS 在表中的四個條件都高於 ME。CD 的結果隨資料量改變。'), 341, [3])

add('worse-wer-better-bleu-table', '把 WER 與 BLEU 並排，標題的結果就出現了',
    frame(VIDEO, 380, '原片把同一個 160 小時實驗的翻譯 BLEU 與來源 WER 並排：CS 的 BLEU 較高，WER 也較高。') +
    table(['設定', 'ME WER%', 'CS WER%', 'WER 增加百分點', 'BLEU 增加'], [
        ['160h dev',43.13,50.15,7.02,.49],['160h test',38.57,44.43,5.86,.83],
        ['40h dev',53.42,57.63,4.21,.24],['40h test',54.70,57.21,2.51,1.32]]) +
    p('WER 的差用百分點計算。例如 44.43−38.57＝5.86 個百分點，同時 test BLEU 從 35.49 走到 36.32。對這個最終任務，模型選擇沿用翻譯端 BLEU；辨識端的增加則提醒我們，中間表示已經改變了偏好的方向。') +
    p('論文也記錄 CD 的 WER 超過 100%，所以 WER 比較表只列 ME 與 CS。CD 在 160 小時 test 仍有 33.65 BLEU，與雙 attention 持續讀取聲音及連續來源狀態的架構一起看，會更容易理解。'), 365, [3, 4])

add('average-one-word-over-many-recordings', '檢查表示空間前，先把同一個字的多次出現平均',
    p('同一個西班牙語字可能在很多段錄音出現，每次 decoder 都會產生一個表示。分析時先對同一個字的預測向量取平均，讓每個詞有一個代表向量，再與它的預訓練詞向量比較。') +
    p('作者挑 Fisher Spanish 全語料最高頻的 500 詞，並在測試集中挑出只含這些詞的句子。後面兩種分析分別檢查：整個空間的幾何是否接近，以及正確詞向量能否被找回來。'), 303, [3, 4])

add('spectral-geometry-complete-table', '看空間幾何：這張 similarity 表是越小越接近',
    p('原文把指標稱為 eigenvector similarity，計算依據是鄰近圖 Laplacian 的 eigenvalues。此處分數越小，代表兩個空間越接近等譜（isospectral）。先記住讀表方向，再比較三種模型。') +
    table(['模型', '160h dev', '160h test', '40h dev', '40h test'], [
        ['ME',16.50,18.58,13.80,15.09],['CD',2.60,3.44,3.95,3.63],['CS',11.55,13.76,8.62,9.80]]) +
    p('四個條件都是 CD 最小、CS 居中、ME 最大。資料量方向則分開看：CD 從 40h 到 160h 變小，ME 與 CS 反而變大。原文旁邊把「160h 更接近」概括到各模型；完整表值呈現的是這三種不同方向。') +
    p('這個檢查比較整體幾何，下一步再加入已知詞對，檢查對應字能不能被檢索出來。'), pages=[3, 4])

add('procrustes-fifty-anchors', '用 50 個已知詞，把兩個空間對齊',
    p('預測空間可以整體旋轉，詞與詞之間的關係仍保留。因此作者取最高頻 50 詞作已知配對，學一個 Procrustes 映射，再測剩下 450 詞。這個映射只用分析階段的已知詞對；ST 訓練的 CS 頭仍是前面那個固定詞表。') +
    p('W06 用三個 anchor 示範。把每個向量先正規化，把 source 與 target 各排成每列一個向量的 X、Y，求最接近 Y 的 XR，並要求 RᵀR＝I。') +
    math(r'\begin{aligned}X_a^\top Y_a&=U\Sigma V^\top,\\R&=UV^\top,\\X_{\mathrm{mapped}}&=XR.\end{aligned}') +
    p('預設例的 R 約為 [[0,1],[−1,0]]：source (1,0) 會轉到 target (0,1)。三個保留詞完全不參與求 R，最後才用來算檢索分數。原典採直欄向量寫 WX；這裡的行向量寫法正好是它的轉置。'), pages=[4], extra=[{'source':'muse-iclr2018','page':3}], groups=['W06'])

add('csls-neighbor-correction', 'CSLS 把「誰都很像」的熱門鄰居往後調',
    p('有些向量靠近許多查詢，一直被選為最近鄰，這種點叫 hub。CSLS 會先量附近有多擠：對每個 source，算它與 K 個 target 近鄰的平均 cosine r<sub>T</sub>；對每個 target，也算它與 K 個 source 近鄰的平均 r<sub>S</sub>。') +
    math(r'\begin{aligned}\operatorname{CSLS}(x,y)&=2\cos(x,y)\\&\quad-r_T(x)-r_S(y)\end{aligned}') +
    p('固定一個查詢 x 時，r<sub>T</sub>(x) 對所有候選都相同；真正改變候選排序的，是每個 target 自己的 r<sub>S</sub>(y)。一個普遍與很多 source 很像的 target，會被扣掉較大的值。W06 列出完整 6×6 cosine、所有近鄰平均與 CSLS，再對照排名。') +
    p('原片用「cosine 檢索」說明大方向；論文第 4 頁的實際分析流程列的是 Procrustes 對齊後使用 CSLS。讀 P@1 與 P@5 時，沿用這個完整流程。'), 303, [4], [{'source':'muse-iclr2018','page':4}], groups=['W06'])

add('retrieval-precision-all-results', 'P@1 與 P@5：正確詞是否進入前幾名',
    frame(VIDEO, 320, '原片保留 160 小時 ME 與 CS 的檢索數字；原論文另有 CD 與 40 小時完整結果。') +
    table(['模型', '160h P@1%', '160h P@5%', '40h P@1%', '40h P@5%'], [
        ['ME',1.85,6.29,1.11,9.62],['CD',61.48,77.40,56.30,69.25],['CS',17.78,35.19,10.37,25.19]]) +
    p('P@1 看正確詞是否排第一，P@5 看它是否出現在前五名。CS 在兩種資料量都比 ME 高；CD 的檢索表現又更高。這與前一張幾何表方向一致，支持兩個詞向量目標確實改變了表示。') +
    p('接著把 160h test BLEU 一起擺回來：CD＝33.65、ME＝35.49、CS＝36.32。做翻譯模型選擇，直接看翻譯輸出；分析中間表示時，再用幾何與檢索表定位原因。'), 303, [3, 4], groups=['W06'])

add('why-cd-and-cs-diverge', 'CD 檢索最好，CS 翻譯最好，兩張表怎麼接起來？',
    p('CD 讓預測空間最靠近固定詞向量，CS 則透過整份詞表的 softmax，持續要求正確詞在競爭中勝出。作者把詞頻不均與 hubness 提為 CD 翻譯表現不穩的解釋：平均距離很好時，decoder 產生的向量仍可能過度集中，讓翻譯端較難分辨。') +
    p('這是論文依結果提出的機制解釋。實驗直接呈現的三件事很清楚：CD 的幾何分數最小、檢索 P@k 最高；CS 的四格 BLEU 最高；CD 在 40h 與 160h 對 ME 的翻譯差距方向不同。用這三個觀察來讀結論，就能把證據與作者的解釋接在一起。'), pages=[4])

add('wikipedia-versus-fisher-embeddings', '改用同領域詞向量，dev 與 test 走向不同',
    p('附錄另把 Wikipedia 詞向量換成 Fisher Spanish 的詞向量，後者用 train 與 dev 的文字一起訓練。兩者都再接進 CD／CS。這組結果能回答「換成更接近目標領域的文字，會怎樣？」') +
    table(['方法', '詞向量文字來源', '160h dev BLEU', '160h test BLEU'], [
        ['ME','—',35.35,35.49],['CD','Wikipedia',33.06,33.65],['CD','Fisher train＋dev',33.33,33.80],
        ['CS','Wikipedia',35.84,36.32],['CS','Fisher train＋dev',36.45,35.81]]) +
    p('CD 換成 Fisher 後，dev 多 0.27、test 多 0.15。CS 則是 dev 多 0.61、test 少 0.51。作者認為同領域文字與廣泛文字各自提供了不同資訊；這張表最實用的讀法，是同時保留兩個 split，追蹤每一種換法造成的變化。') +
    paper_figure(PAPER, 6, '原論文附錄 A.1 定義單任務基準；A.2 與 Table 5 完整比較兩種詞向量來源。'), pages=[6])

add('bleu-clips-ngram-counts', 'BLEU 怎麼算：先列出 n-gram，再截斷重複次數',
    p('W02 另外準備兩句小語料，完整示範 BLEU。每一階 n-gram，先數候選譯文出現幾次，再數每份參考譯文的出現次數，取參考中的最大值。候選次數超過這個值，就截斷；最後把全語料的命中次數與候選總次數分別加總。') +
    math(r'p_n=\frac{\sum\operatorname{Count}_{\mathrm{clip}}}{\sum\operatorname{Count}_{\mathrm{candidate}}}') +
    p('因此一直重複 food 不會一直增加命中分子。W02 custom 的 repeated 系統會把這件事列在逐格 n-gram 表中。若一句有多份參考，每個 n-gram 的可用上限取單一參考中的最大次數。'), extra=[{'source':'bleu-acl2002','page':2},{'source':'bleu-acl2002','page':3}], groups=['W02'])

add('bleu-brevity-and-geometric-mean', '四階幾何平均，乘上整份語料的長度懲罰',
    math(r'\begin{aligned}\mathrm{BP}&=e^{\min(0,1-r/c)},\\g&=\frac14\sum_{n=1}^4\log p_n,\\\mathrm{BLEU}&=\mathrm{BP}\,e^g.\end{aligned}') +
    p('c 是整份候選語料的 token 總數；r 是逐句選最接近候選長度的參考，再把長度加總。W02 不做平滑，四階等權。short 系統的四個 p 為 1、0.75、2/3、0.5，c＝10、r＝12，所以 BP＝e<sup>−0.2</sup>≈0.818731，百分制 BLEU≈57.8930。') +
    p('另一個 substitution 系統只在第一句把 food 換成 foot，第二句完全正確。這個教學語料的 BLEU≈77.8158。它是在同一目標語言上展示 n-gram 計分；原 ACL 標題的 WER 則在西班牙語來源端測量，BLEU 在英文翻譯端測量。'), extra=[{'source':'bleu-acl2002','page':4},{'source':'bleu-acl2002','page':5},{'source':PAPER,'page':3}], groups=['W02'])

add('cross-lingual-next-step', '作者接下來想做：讓跨語言詞向量接起 MT 與 ST',
    p('論文最後提出下一步：將跨語言詞向量映射放進 ST 模型，讓來源語言與目標語言的表示更靠近，銜接文字翻譯 MT 與語音翻譯 ST。前面已把聲音拉到來源詞向量空間；若再接上兩個語言之間的映射，就多了一條可以傳遞語意的路徑。') +
    p('這是作者在結論提出的後續研究方向。本篇實際實驗用的是西班牙語固定詞向量與英文翻譯任務；W06 則把「怎麼學一個空間映射」拆成可以逐格重算的小例。'), pages=[4], groups=['W06'])

add('six-recomputable-walkthroughs', '六組算例，從對齊一路走到翻譯梯度',
    table(['算例', '會逐步看到什麼', '可改的輸入'], [
        ['W01','WER 完整 DP、回溯與 S/D/I','參考句、辨識句'],
        ['W02','全部 1–4 gram、截斷、BP、BLEU','參考譯文、候選譯文'],
        ['W03','CD/CS 每個 cosine、機率、梯度、一次更新','詞向量、A、b、s、τ、η'],
        ['W04','溫度機率表、cosine 上界、正比例縮放','τ、詞表大小、縮放倍率'],
        ['W05','雙 attention、兩任務 loss、全部共享梯度','H、S、query、輸出層、任務權重'],
        ['W06','Procrustes、6×6 cosine／CSLS、保留詞 P@k','anchor、向量、K']]) +
    p('每組都有題目內的完整初值，以及一份改參數版本。正文中的模型結果來自原論文，這六組則把計算縮到可以逐格追的大小。先走預設版，再改一個參數重跑，最容易看見哪條路徑真的受它影響。'), pages=[2,3,4,6], groups=['W01','W02','W03','W04','W05','W06'])

if __name__ == '__main__':
    save(f'sources/notes/{P}-worsewer-body.json', BODY)
    print(json.dumps({'lesson_id': LID, 'sections': len(BODY), 'figures': sum(s['html'].count('<figure>') for s in BODY)}, ensure_ascii=False))
