"""Build only the independent speech-model-evolution draft."""
from pathlib import Path
import json, html
from PIL import Image
ROOT=(Path(__file__).resolve().parents[1] / 'course')
def esc(s): return html.escape(str(s),quote=True)
def sec(i,t,h): return dict(id=i,title=t,html=h)
def table(head,rows):
    return '<div class="table-wrap"><table><thead><tr>'+''.join('<th>'+str(x)+'</th>' for x in head)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(x)+'</td>' for x in row)+'</tr>' for row in rows)+'</tbody></table></div>'
def stamp(s):
    h,s=divmod(int(s),3600);m,s=divmod(s,60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"
def at(s): return f'<a href="https://www.youtube.com/watch?v=CbIPjrOj2Tc&amp;t={s}s">{stamp(s)}</a>'
adopted=[]
def frame(s,alt,caption):
    p=f"assets/frames/CbIPjrOj2Tc/frame-{s:06d}.jpg";w,h=Image.open(ROOT/p).size
    adopted.append(s)
    return f'<figure><a href="{p}"><img src="{p}" width="{w}" height="{h}" alt="{esc(alt)}" loading="lazy"></a><figcaption>{caption}（{at(s)}，2025 秋原片）</figcaption></figure>'
plots=[]
def plot(name,alt,caption):
    p=f"assets/experiments/speech-evolution/{name}.png";w,h=Image.open(ROOT/p).size;plots.append(name)
    return f'<figure><a href="{p}"><img src="{p}" width="{w}" height="{h}" alt="{esc(alt)}" loading="lazy"></a><figcaption>{caption}</figcaption></figure>'
def paper(stem,page,label): return f'<a href="sources/papers/{stem}.pdf#page={page}">{label}</a>'
def cite(key,page,label=None):
    stem,title,year,read=PAPERS[key]
    return paper(stem,page,label or f"{title}，第 {page} 頁")
def ex(q,options,answer,why): return dict(question=q,options=options,answer=answer,explanation=why)
def code(s, language="python"): return '<pre><code class="language-'+esc(language)+'">'+esc(s)+'</code></pre>'
PAPERS={
"aw":("speech-audioword2vec-1603.00982v4","Audio Word2Vec",2016,"第 1–4 頁：MFCC／LSTM 自編碼器、forced-alignment 單字邊界與檢索設定。"),
"seg":("speech-segmental-1808.02228v1","Segmental Audio Word2Vec",2018,"第 1–4 頁：切段 gate、反向解碼、Eq. 10 的 min reward、policy gradient 與 Table 2–3。"),
"gan":("speech-gan-asr-1804.00316v1","Unsupervised Phoneme Recognition Using GAN",2018,"第 1–4 頁：WGAN、oracle 音素邊界、unrelated text 與 Table 1 分類正確率。"),
"mock":("speech-mockingjay-1910.12638v2","Mockingjay",2019,"第 1–4 頁：15% 遮罩、80／10／10 替換、連續遮罩與 L1 目標。2019 預印本，ICASSP 2020。"),
"apc":("speech-apc-1910.12607v2","Autoregressive Predictive Coding",2019,"第 1–4 頁：因果預測、n 步未來與 Table 1 WSJ dev93 WER。2019 預印本，ICASSP 2020。"),
"tera":("speech-tera-2007.06028v3","TERA",2020,"第 1–6 頁：時間、頻率、幅度三種擾動與特徵／遮罩設定。2020 預印本，2021 期刊版。"),
"superb":("speech-superb-2105.01051v4","SUPERB",2021,"第 1–5 頁：凍結表示、十項任務、head／加權層設定及 Table 2。"),
"wu":("speech-wav2vec-u-2105.11084v3","wav2vec-U",2021,"第 1–15、20、22 頁：特徵選層、分群與池化、GAN、資料條件、Table 3／7。"),
"reb":("speech-reborn-2402.03988v3","REBORN",2024,"第 1–8 頁：RL 切段、三種 reward、交替 GAN、Table 1／4。"),
"dual":("speech-dual-2203.04911v3","DUAL",2022,"第 1–4 頁：HuBERT 第 22 層、去重與時間映射、Longformer、Table 2 與 Figure 3。")
}
R=json.loads((ROOT/"experiments/output/speech-evolution/results.json").read_text(encoding="utf-8"))
S=[]

S.append(sec("what-changed","一段聲音，為什麼要經過這麼多種表示？",
r'''<p>你說一聲「ICASSP」，希望電腦從錄音庫找到同樣的發音。隔天，任務換成辨認說話的人；再隔天，變成聽完一段錄音、找出問題的答案。輸入都是聲音，值得保留的線索卻跟著任務改變。</p>
<p>這段歷史的主線很具體：<strong>先把長短不同的聲音變成向量，再讓模型自己找切點、補缺失的片段，最後從不同層挑出任務需要的資訊。</strong>許多轉折都發生在這些小接口上。選了哪一層、切段後如何平均、答案要回到哪個時間位置，會直接影響結果。</p>'''
+table(["年代","這一站解決什麼","本篇會親手算的東西"],[
["2016 Audio Word2Vec","把長短不同的發音放進固定長度向量","DTW 對齊與向量檢索成本"],
["2018 Segmental／GAN","學切段；讓語音輸出接近文字音素分布","九個數字的切段取捨、一次 policy gradient"],
["2019–2021 SSL／SUPERB","從未標註語音預訓練，再挑適合任務的層","真實錄音的遮罩誤差、三層權重的一步梯度"],
["2021–2024 wav2vec-U／REBORN","把表示、切段與無配對辨識接起來","同一張結果表的資料與評分條件"],
["2022 DUAL","直接從語音單位找答案所在的聲音區間","去重 token 如何映回時間"]])
+r'''<p>年份指各項研究出現的時間，章節依機制相連的順序閱讀。後面的 <a href="#/lesson/speech-representation">語音表示與 codec</a>、<a href="#/lesson/speech-generation">語音生成</a>會接著處理 RVQ、文字語音對齊與邊說邊想。</p>'''))
S.append(sec("asr-history","從分工辨識到一起學：中間表示為什麼一直重要？",
r'''<p>傳統語音辨識常把工作拆開：前端抽出聲學特徵，acoustic model 描述聲音和發音單位的關係，lexicon 連接發音與單字，language model 提供文字序列的偏好；解碼器把這些分數合起來找句子。</p>'''
+frame(805,"傳統語音辨識的聲學模型、字典、語言模型，以及上方 encoder decoder 架構","下方各模組有自己的資料來源與功能；上方則把聲音輸入、文字輸出放進 encoder–decoder。沿箭頭讀，可以找到每一段在處理聲音、發音還是文字。")
+r'''<p>端到端訓練把更多接口交給同一個目標學習。到了自監督預訓練，又可以先從大量聲音學出通用表示，接上不同的小模型完成任務。接口的位置變了，「下游收到的表示保留了什麼」這個問題一直都在。</p>'''
+frame(1305,"HMM、deep learning、end-to-end 三條互相重疊的技術發展示意曲線","這是課堂畫的發展示意圖：舊路線仍可能持續進步，新路線也有逐步成熟的過程。橫軸沒有指定年份，縱軸沒有指定 benchmark；讀它要抓的是路線重疊的關係。")))
S.append(sec("spoken-retrieval","不先寫出單字，也能找相似的發音",
r'''<p>假設你聽到一個專有名詞，卻不知道怎麼拼。可以錄下這個詞，讓系統拿它去搜尋其他錄音。這叫 query-by-example spoken term detection：查詢本身就是一段聲音。</p>'''
+frame(1540,"使用者說出 ICASSP，以聲音查詢錄音庫","查詢與資料庫片段都在聲學空間中比較。任務的輸出是相關錄音的排序，接著才去聽需要的片段。")
+r'''<p>直接逐幀相減會遇到語速問題。「同一個詞」說得快、說得慢，特徵序列的長度可能不同，發音轉折也會落在不同時間位置。Dynamic Time Warping（DTW）允許其中一邊停留一下，讓另一邊往前走，把時間伸縮納入比較。</p>'''))
S.append(sec("dtw-by-hand","DTW：讓一個發音位置對上較長的聲音",
r'''<p>取講義自訂的兩串數字：查詢 \(q=[0,1,0]\)，較慢的候選 \(a=[0,0,1,1,0]\)。每格的局部成本是 \(c(i,j)=(q_i-a_j)^2\)。走到這格的最低累積成本為：</p>
<p>\[\begin{aligned}D(i,j)&=c(i,j)\\&\quad+\min\!\left\{\begin{array}{l}D(i-1,j)\\D(i,j-1)\\D(i-1,j-1)\end{array}\right\}.\end{aligned}\]</p>
<p>公式的資料索引 \(i,j\) 從 1 起算；第 0 列與第 0 欄代表空前綴。初始化 \(D(0,0)=0\)，其餘空邊界設為無限大。往右表示同一個查詢位置多對一個候選位置；往上則相反；斜走讓兩邊一起前進。這三種移動都保留時間順序。</p>'''
+plot("dtw-alignment","三乘五的 DTW 累積成本矩陣，橘色路徑從左下走到右上，總成本零","本篇實算的教學序列。縱軸從下往上讀查詢 [0,1,0]，橫軸從左往右讀候選。格內是累積成本；橘線依序對到相等的數字，總成本為 0。")
+r'''<p>從 0 起算的位置配對是 <code>(0,0) → (0,1) → (1,2) → (1,3) → (2,4)</code>。另一串 \(b=[0,0,1]\) 和查詢的平均值都是 \(1/3\)，但順序不同，算出的 DTW 成本是 1。這就說明了為什麼「把所有幀平均」容易丟掉發音順序。</p>
<p>實際語音的每一幀是多維特徵；把平方差換成向量距離，仍可用同樣的動態規劃。這裡使用總成本與兩端完整對齊；若查詢與候選長度差很多，也可以另外設計路徑長度正規化與允許的時間伸縮範圍。</p>'''))

S.append(sec("audio-word2vec","2016：把一個變長的聲音片段裝進 100 維向量",
r'''<p>Audio Word2Vec 用 LSTM 依序讀入一個單字的聲學特徵，取最後的隱藏狀態當固定長度表示，再用另一個 LSTM 重建原特徵序列。輸入可以有 20 幀或 40 幀，輸出的向量維度保持固定。</p>
<p>\[\begin{aligned}z&=\operatorname{Enc}(x_1,\ldots,x_T),\\(\hat x_1,\ldots,\hat x_T)&=\operatorname{Dec}(z),\\R&=\sum_{t=1}^{T}\|\hat x_t-x_t\|_2^2.\end{aligned}\]</p>
<p>若向量把發音順序和細節留得足夠好，decoder 才比較容易把聲音特徵重建回來。訓練過程因此給了 encoder 一個學習訊號。原論文使用 13 維 MFCC、100 維 embedding，訓練音訊來自 LibriSpeech dev-clean 的 5.4 小時、40 位語者。</p>'''
+frame(1748,"how、are、you 的不同長度聲音各自經 LSTM encoder 變成向量，再交給 decoder","圖上每個單字有自己的 encoder 結果。原研究實際送進 LSTM 的是 MFCC 特徵序列，圖中的波形幫助我們看見各段聲音的長度差異。")
+'<p>原實驗的單字邊界由逐字稿搭配 forced alignment 取得；autoencoder 以聲學重建學向量。這個資料分工留下了下一步要處理的問題：連續錄音的切點從哪裡來？（'+cite("aw",3,"Audio Word2Vec，§3 實驗設定")+'）</p>'))
S.append(sec("offline-online","資料庫先算好向量，查詢時就省下重複對齊",
frame(1643,"資料庫片段離線轉成向量，線上的 spoken query 用同一 encoder 編碼後計算相似度","左邊先把許多片段的表示存起來；查詢進來時，只需編碼查詢，再跟這些表示比較。資料庫的切段品質也會影響搜尋結果。")
+r'''<p>若資料庫有 \(M\) 段候選，每段約 \(n\) 幀，查詢有 \(m\) 幀，每幀 \(F\) 維，逐一做完整 DTW 約需 \(O(MmnF)\) 的距離運算。換成 \(d\) 維固定向量後，暴力掃描相似度約需 \(O(Md)\)，再加上這次查詢的編碼成本。</p>
<p>自訂一組規模：\(M=10{,}000,m=30,n=40,F=13,d=100\)。DTW 距離部分約對應 \(10{,}000\times30\times40\times13=156{,}000{,}000\) 個座標差值；向量掃描約有 \(10{,}000\times100=1{,}000{,}000\) 個座標乘積。兩種運算與實作成本各異，但能清楚看出預先編碼把哪一部分工作移到離線。</p>
<p>原論文用 cosine similarity 排序候選：\(\cos(z_q,z_a)=z_q^\top z_a/(\|z_q\|\|z_a\|)\)。若同一發音在不同語速、不同語者下仍聚在附近，搜尋就更容易。（'''
+cite("aw",2,"Audio Word2Vec，§2.2、§3.4")+'）</p>'))
S.append(sec("unknown-boundaries","連續聲音沒有空白鍵，模型怎麼知道在哪裡切？",
r'''<p>文字裡有空白或標點，連續聲音卻常把相鄰發音接在一起。若把「how are you」切成「how a」和「re you」，重建或搜尋的難度都會改變。Segmental Audio Word2Vec 於是把切段也放進學習流程。</p>'''
+frame(1960,"重複的數字串可以按單個數字，也可以按較長的重複組合切段","圖中 3、1、4、1、5、9 和 2、7、1、8 重複出現。短片段容易重建，長片段用較少的代碼；切段目標要處理這個取捨。")
+r'''<p>模型每讀到一個時間位置，就決定繼續累積，還是在這裡結束一段。選擇切開時，取出當前 encoder 狀態作為該段向量，再重設狀態，開始下一段。</p>'''
+frame(2105,"LSTM 在邊界輸出片段向量，紅色切線之後重新開始累積","每個向量接住一個可變長度片段。邊界控制了哪些聲音會共享同一個壓縮表示。")
+'<p>原方法的切段策略讀取當前特徵、預先訓練的 RNN 訊息與前一個動作，再決定 segment 或 pass。訓練時抽樣動作，測試時採較可能的選項。（'+cite("seg",2,"Segmental Audio Word2Vec，§2.1")+'）</p>'))
S.append(sec("segment-reconstruction","切好之後，每個向量要把自己的那段還原",
frame(2187,"切段向量分別送入 LSTM decoder，decoder 由片段尾端往前重建","圖中 decoder 在每一段重新開始。原方法採反向順序重建段內特徵，將各段重建合起來，再和整段輸入比較。")
+r'''<p>如果每一幀都切成獨立一段，壓縮工作通常會變容易，卻產生很多向量。若整句只留一段，向量少了，重建就得承擔更多內容。原論文把重建誤差與段數放進切段策略的 reward。</p>
<p>記 \(T\) 為輸入幀數、\(d\) 為每幀特徵維度、\(K\) 為切出的段數：</p>
<p>\[\begin{aligned}R&=\sum_{t=1}^{T}\frac{1}{d}\|\hat x_t-x_t\|_2^2,\\r&=\min\left(-R,-\lambda\frac KT\right)\\&=-\max\left(R,\lambda\frac KT\right).\end{aligned}\]</p>
<p>策略要讓 \(r\) 變大，也就是把兩種代價中較大的那個壓下來。encoder／decoder 則直接以重建誤差 \(R\) 更新。（'''
+cite("seg",3,"原論文 Eq. 6–10")+'）</p>'
+frame(2271,"課堂用重建誤差加上片段數的示意式說明切段取捨","投影片用加總式介紹兩股力量；原論文 Eq. 10 的實際 reward 取兩項負值的較小者。以下算例採用論文的 min／max 形式，因此每個數字都能對回同一個目標。")))

S.append(sec("nine-point-segmentation","九個數字，枚舉全部 256 種切法",
r'''<p>這次把 decoder 簡化成「每段輸出該段平均值」，輸入固定為：</p>
<p>\[x=[0,0.2,0,\;3,3.2,3,\;0,0.2,0].\]</p>
<p>九個點之間有八個空隙，每個空隙都可切或不切，共 \(2^8=256\) 種。程式把它們全部算過，以 \(\max(R,\lambda K/9)\) 最小者為結果；同分時優先選較少的段數。這是本篇自訂資料與簡化 decoder 的完整搜尋。</p>'''
+table(["段數代價 λ","選到的段數 K","重建平方誤差 R","λK/9","目標值 max"],[
["0","9","0","0","0"],["3","3","0.08","1","1"],["90","1","18.08","10","18.08"]])
+plot("segmentation-tradeoff","同一條九點序列，λ 為 0、3、90 時分別選到九段、三段、一段","黑點是輸入，階梯線是每段平均值，虛線是切點。上圖逐點重建；中圖保留低、高、低三個片段；下圖整串只剩一個平均值。")
+r'''<p>三段時，第一段平均是 \(1/15\approx0.0667\)，平方誤差為 \(2(1/15)^2+(2/15)^2=2/75\)。三段加總 \(R=3(2/75)=0.08\)。當 \(\lambda=3\)，段數代價是 \(3\times3/9=1\)，所以 reward 為 \(-1\)。</p>
<p>當 \(\lambda=90\)，只要切兩段，段數代價就至少是 20；整串一段的目標值 18.08 因而較小。這說明 λ 的尺度要和重建誤差一起看。把 \(R\) 再除以 \(T\)，就需要重新解讀相同 λ 的強度。</p>'''))
S.append(sec("boundary-policy-gradient","切或不切是離散選擇，梯度怎麼走回去？",
r'''<p>切點改一下，後面一整段的壓縮與重建都跟著變。原方法把切段當策略：先抽樣一串動作，重建後算 reward，再增加表現較好的動作串的機率。寫成 policy gradient：</p>
<p>\[\begin{aligned}\nabla_\theta \mathbb E[r]&\approx (r-b)\\&\quad\cdot\sum_t\nabla_\theta\log\pi_\theta(a_t\mid s_t).\end{aligned}\]</p>
<p>\(b\) 是 baseline，用來判斷這次切法比常態好多少。原論文對同一句話抽樣五種切法，以它們的平均 reward 作 baseline；實驗採用 PPO 更新策略。（'''
+cite("seg",3,"Segmental Audio Word2Vec，§2.3")+r'''）</p>
<p>手算一個動作：切開機率 \(p=\sigma(u)=0.4\)，這次真的抽到「切開」。自訂 reward 為 \(-1\)、baseline 為 \(-1.5\)，advantage 就是 \(0.5\)。因為 \(\partial\log p/\partial u=1-p=0.6\)，梯度估計為 \(0.5\times0.6=0.3\)。</p>
<p>取學習率 0.1，沿增加 reward 的方向更新：</p>
<p>\[\begin{aligned}u'&=\log(0.4/0.6)+0.1(0.3)\\&=-0.375465,\\p'&=\sigma(u')=0.407221.\end{aligned}\]</p>
<p>reward 雖然是負數，這次切法仍比 baseline 好，因此切開機率上升。這個例子算的是一次 Bernoulli 動作更新；整句策略則把各位置的 log probability 梯度加起來。</p>'''))
S.append(sec("segment-results","切點像單字嗎？搜尋結果又如何？",
r'''<p>Segmental Audio Word2Vec 的兩個量測回答不同的實際問題。單字邊界評估檢查切點是否靠近人工邊界；spoken term detection 則檢查這些片段做出的向量，能否把相關錄音排前面。</p>'''
+table(["原論文英語實驗","結果","數字在回答什麼"],[
["單字邊界 Precision／Recall／F1","37.06／51.55／43.12%","以 40 ms 容許範圍比對邊界"],
["DTW 的檢索 MAP","12.02%","直接做聲學序列比對的排序品質"],
["SSAE 的檢索 MAP","23.27%","使用學到的切段與向量"],
["Oracle 單字邊界的檢索 MAP","30.28%","使用已知單字切點的對照設定"]])
+'<p>在這組實驗裡，學到的切點和人工單字邊界有落差，檢索 MAP 仍比 DTW 高。若目標是搜尋，優先看 MAP；若目標是提供可信的單字時間戳，就要直接改進邊界的 precision、recall 與時間誤差。（'+cite("seg",4,"原論文 Table 2–3")+'）</p>'))
S.append(sec("unpaired-gan","2018：只有聲音與另一批文字，怎麼搭上關係？",
r'''<p>現在把問題推遠一點：有一批錄音，也有一批文字，但沒有哪句文字對應哪段錄音的配對。可以先用發音字典把文字轉成音素序列，再讓語音模型產生的音素序列，接近這批文字的分布。</p>'''
+frame(2431,"語音片段向量經下游模型變成音素序列，與真實文字轉出的音素序列一起送入判別器","左路從聲音得到預測音素，右路由文字經字典得到音素。訓練使用兩批序列的分布，語音與文字沒有逐句配對。")
+r'''<p>原研究先把聲音片段編成向量，再以 k-means 分群。generator 是從群組編號到音素機率的對應表；discriminator 讀一整串音素，學會判斷哪種序列更像文字資料。於是「一個音素前後常接什麼」也成了學習訊號。</p>
<p>這個 2018 方法採 WGAN：generator 想提高假序列的 critic 分數，loss 可寫為 \(-\mathbb E[D(G(x))]\)；critic 則拉開真、假序列的平均分數，並加上 gradient penalty。生成離散音素時，論文也比較 softmax 與帶 straight-through 的 Gumbel-softmax。（'''
+cite("gan",2,"原論文 §2")+'）</p>'))
S.append(sec("gan-data-conditions","36.05% 的正確率，是在哪一種設定量到的？",
r'''<p>讀早期研究時，最有用的問題是：哪個環節已經提供了答案，哪個環節正在學？這篇 2018 實驗先用已知的音素邊界切好聲音，並移除首尾靜音；學習的是片段表示、分群與群組到音素的對應。文字透過 TIMIT 字典轉成音素。</p>'''
+table(["Table 1 的條件","音素分類正確率","對照意義"],[
["隨機猜測","2.56%","39 種音素的隨機基準"],
["無關文字、softmax、單模型","25.68%","兩批資料沒有逐句配對"],
["無關文字、Gumbel-softmax、單模型","34.12%","改變離散生成的訓練方式"],
["無關文字、Gumbel-softmax、六模型 ensemble","36.05%","加入多模型整合"],
["Matched text、Gumbel-softmax、單模型","50.33%","文字分布來自對應資料，但訓練未使用逐句配對"]])
+r'''<p>這張表計算的是<strong>已切好片段的音素分類正確率</strong>。後面的 wav2vec-U／REBORN 表會用完整序列的 PER，計入替換、刪除與插入。比較兩階段時，將「切點來源」和「評分單位」一起列出，才知道進步發生在哪裡。</p>'''
+'<p>無關文字實驗從 WMT 新聞選出 30,000 句，要求單字能由字典轉成發音；聲音端的 oracle 邊界寫在原文 §3.3。上述數字均來自 '+cite("gan",4,"Table 1；邊界與資料設定見第 3 頁")+'。</p>'))

S.append(sec("pretrain-downstream","先從聲音學特徵，再把答案教給任務模型",
r'''<p>自監督學習先從音訊本身製造題目：遮掉一部分再補回、預測較後面的特徵，或辨認正確的離散目標。這個階段可以大量使用未附逐字稿的語音。學好的 encoder 再接一個任務模型，利用有標籤資料學語音辨識、語者分類或其他工作。</p>'''
+frame(3307,"多種語音自監督模型先從未標註語音學表示，再接 ASR 與 SID head","右邊兩個 head 使用同一類聲音表示，但各有自己的訓練目標。ASR 的標籤是文字或音素；SID 的標籤是語者身分。")
+r'''<p>常見做法有兩種：凍結 encoder，只學 head 與選層權重；或把 encoder 一起微調。前者較容易觀察原本的表示裡有哪些資訊，後者讓整個模型適應新任務。SUPERB 的初始比較採前者，我們稍後會用一個三層小例子算出權重如何改變。（'''
+cite("superb",2,"SUPERB 的評估設定")+'）</p>'))
S.append(sec("mockingjay","2019：Mockingjay 把聲學特徵挖空，請模型補回",
r'''<p>Mockingjay 用雙向 Transformer 看前後文。輸入是一排聲學特徵，挑一部分位置做遮罩或替換；模型產生隱藏狀態，再經預測 head 重建目標。訓練完成後，拿掉重建 head，把隱藏狀態交給下游任務。</p>'''
+frame(2698,"Mockingjay 的部分聲學輸入被遮蔽，Transformer 經預測 head 重建特徵","從下往上追：缺失輸入、前後文編碼、特徵預測。投影片把 head 簡寫成 Linear；原論文使用含 layer normalization 的兩層前饋網路。")
+r'''<p>設被選中的位置集合為 \(M\)，輸入擾動後為 \(\tilde x\)，一種便於閱讀的平均 L1 目標是：</p>
<p>\[\begin{aligned}\hat x_t&=\operatorname{Head}(h_t(\tilde x)),\\L_{\mathrm{MAM}}&=\frac{1}{|M|d}\sum_{t\in M}\|\hat x_t-x_t\|_1.\end{aligned}\]</p>
<p>原方法選取 15% 的位置作預測目標：80% 機率遮蔽、10% 換成隨機特徵、10% 保留；替換分支按 utterance 決定。保留的目標位置也要算 loss，模型會練習直接讀取完整特徵時如何產生有用表示。遮罩每次重新抽樣，還會連續遮住多個位置。（'''
+cite("mock",2,"Mockingjay，§2.1")+'）</p>'))
S.append(sec("speech-is-smooth","為什麼語音常連續遮一整段？",
frame(2810,"上方連續遮住多個聲學位置，下方是分散的單格遮罩","每一條直條代表一個時間位置的特徵。語音的相鄰特徵常很相似，連續遮罩把最近的可見線索推得更遠。")
+r'''<p>以常見的 25 ms 分析窗、10 ms hop 為例，相鄰兩窗共享 15 ms 的波形。就算不考慮重疊，穩定母音也可能在多個位置維持相似頻譜。只挖掉一格，左右鄰居常已經提供大部分線索。</p>
<p>連續遮罩讓模型需要看較遠的上下文。Mockingjay 的不同設定會使用不同的連續長度與 frame stacking；TERA 則採 7 個連續位置。要比較遮罩的實際時間尺度，將窗長、hop、是否堆疊特徵一起列出。（'''
+cite("mock",3,"Mockingjay 設定")+ '；'+cite("tera",4,"TERA 時間擾動")+r'''）</p>
<p>下面直接用同一段六秒錄音試試看：完全不訓練 encoder，只讓左右可見特徵的平均值補中間。這個簡單基準能量出「靠近鄰居」本身有多大幫助。</p>'''))
S.append(sec("real-audio-features","六秒原音，變成 598 個聲學位置",
r'''<p>這次使用春季課程 <a href="https://www.youtube.com/watch?v=gkAyqoQkOSk&amp;t=425s">07:05–07:11</a>，老師正在講文字 token 接龍。保留 24 kHz、單聲道、16-bit PCM 的原音，共 144,000 個取樣點。這段原音同時用於遮罩插值與未來複製兩個實驗，兩者都在比較特徵的時間相似性。</p>
<audio controls preload="none" style="width:100%" aria-label="六秒實驗原音"><source src="assets/audio/speech-codec/source-24k-mono.wav" type="audio/wav"><a href="assets/audio/speech-codec/source-24k-mono.wav">播放原音</a></audio>
<p><a href="assets/audio/speech-codec/source-24k-mono.wav">下載六秒 WAV</a></p>
<p>每窗 600 samples（25 ms）、每次前進 240 samples（10 ms），只取完整窗，所以：</p>
<p>\[N=\left\lfloor\frac{144{,}000-600}{240}\right\rfloor+1=598.\]</p>
<p>窗內乘 Hann window，補零到 1,024 點做 FFT，再經 80 個三角形 Mel 濾波器。每個濾波器權重總和為 1，最後以整段的最大濾波器能量為 0 dB，取 \(10\log_{10}(E/E_{\max})\)，下限設為 −80 dB。得到的張量形狀是 <code>[598, 80]</code>。</p>'''
+plot("mask-geometry","同一段 log-Mel 特徵，依序呈現原始、遮一格、遮二十一格的樣子","這是本次原音計算出的頻譜片段。橫軸是六秒片段內的時間，縱軸是 80 個 Mel 頻帶編號；灰色是送給預測器時隱藏的特徵位置。三列使用同一份原始特徵。圖的色階顯示 −70 至 0 dB，更低的值使用最深色；數值計算仍保留到 −80 dB。")
+r'''<p>灰色區域是在特徵算好後遮住。若改成先把原波形消音、再重算頻譜，窗的重疊也會影響鄰近特徵，那會形成另一種實驗。</p>'''))
S.append(sec("mask-measured","用左右平均補空格，缺口多長才開始難？",
r'''<p>每次選一個中心位置 \(t\)，只遮住以它為中心的那一小段，再用兩側最近可見位置的平均值預測中心。遮罩長度 \(s=1,7,21\) 時，兩側距離 \(k=(s+1)/2\) 分別是 1、4、11 格：</p>
<p>\[\begin{aligned}\hat x_t&=\tfrac12(x_{t-k}+x_{t+k}),\\E_t&=\frac1{80}\sum_{f=1}^{80}|\hat x_{t,f}-x_{t,f}|,\\\mathrm{MAE}&=\frac1{576}\sum_t E_t.\end{aligned}\]</p>
<p>三組使用完全相同的 576 個中心（索引 11–586）。每個中心各自形成一次預測題目，評分只看中心的 80 維向量。</p>'''
+table(["每次遮幾個位置","最近可見位置距中心","被遮特徵參考的波形範圍","實測平均絕對誤差"],[
["1","左右各 10 ms","25 ms","2.063 dB"],
["7","左右各 40 ms","85 ms","5.074 dB"],
["21","左右各 110 ms","225 ms","9.401 dB"]])
+plot("mask-errors","相同 576 個中心的遮罩插值誤差與整段平均，21 格平均最高","左圖每個點先對 80 個頻帶取平均絕對誤差，右圖再對所有中心取平均。三條線對應三種鄰居距離；每一題的輸入遮罩只有中心附近那一段。")
+r'''<p>連續 \(s\) 個特徵位置所涵蓋的原始波形範圍為 \((s-1)\times10+25\) ms，因此 7 格是 85 ms。這裡的計數描述被遮特徵的分析窗範圍。</p>
<p>在這六秒資料中，21 格的誤差有 99.13% 的中心高於 1 格；圖上也能看到接近安靜、頻譜變動較少的區域，三組誤差一起變小。連續遮罩提高了這個鄰居插值基準的難度，後續若訓練模型，就可以再比較模型能從更長上下文補回多少資訊。</p>'''))

S.append(sec("tera","2020：TERA 同時動時間、頻率與幅度",
frame(2854,"時間遮罩藏住連續位置，頻率遮罩藏住特定特徵維度","上方拿掉一段時間，模型需利用較遠的前後文；下方拿掉某些頻帶，模型需從保留的頻譜形狀補回。")
+r'''<p>TERA 延續遮罩重建，再把擾動拆成三種。時間擾動遮住連續位置；頻率擾動拿掉一整段頻帶；幅度擾動則在特徵數值加入噪聲。encoder 要從剩下的線索重建原特徵，之後再將表示用於下游任務。</p>'''
+table(["擾動","輸入少了或改變了什麼","希望模型利用的線索"],[
["時間","一段連續的特徵位置","較遠的發音上下文"],
["頻率","所有時間上的某些連續頻帶","其他頻帶的結構與關聯"],
["幅度","特徵值受到隨機擾動","對小幅聲學變動較穩定的規律"]])
+r'''<p>論文的 80 維頻率特徵會隨機選擇寬度 0–16 的頻帶遮罩，時間遮罩使用連續 7 格。作者報告不同擾動對音素與語者任務有不同效益：挑擾動方式時，可以直接對照自己要保留的資訊與下游分數。（'''
+cite("tera",4,"TERA §III 的擾動設計")+'）</p>'))
S.append(sec("apc","2019：APC 向前看，但別只抄隔壁那一格",
frame(2928,"APC 利用目前以前的聲學特徵，預測 n 步之後的特徵","箭頭從當前隱藏狀態指向更後面的聲學位置。n 決定預測距離，輸出目標是一個連續特徵向量。")
+r'''<p>Autoregressive Predictive Coding（APC）讓模型只看 \(x_1,\ldots,x_t\)，預測未來的 \(x_{t+n}\)。RNN 自然沿時間累積；Transformer 版本則使用因果遮罩，避免讀到未來特徵。</p>
<p>\[\begin{aligned}h_t&=f_\theta(x_{\le t}),\\\hat x_{t+n}&=g_\theta(h_t),\\L_{\mathrm{APC}}&=\sum_{t=1}^{T-n}\|\hat x_{t+n}-x_{t+n}\|_1.\end{aligned}\]</p>
<p>\(n=1\) 時，鄰近聲音的平滑性可能讓問題太容易；\(n\) 拉得很大，又會提高預測難度。原論文讓同一類模型嘗試多種距離，之後凍結表示，訓練語音辨識 head，以 WSJ dev93 的 WER 評估。</p>'''
+table(["未來距離 n","RNN APC 的 WER","Transformer APC 的 WER"],[
["1","17.2%","19.0%"],["3","15.2%","14.1%"],["5","16.3%","13.7%"],["20","20.9%","21.3%"]])
+'<p>這組條件下，RNN 以 n＝3 最好，Transformer 以 n＝5 最好。實際選 n 時，可從模型、特徵 hop 與下游結果一起挑，這比記一個固定預測距離更實用。（'+cite("apc",3,"APC Table 1")+'）</p>'))
S.append(sec("future-copy","直接複製過去：同一段原音的第二個實驗",
r'''<p>把剛才的六秒特徵保留，只改預測器。現在每個目標位置 \(t\) 都用較早的 \(x_{t-n}\) 當答案，也就是「未來先猜和現在一樣」。這模擬 APC 容易利用的局部平滑線索。</p>
<p>三種距離共用索引 11–597 的 587 個目標，每個目標仍對 80 個頻帶算平均絕對誤差。距離 n＝1、4、11 格，對應 10、40、110 ms。</p>'''
+plot("future-copy","把 10、40、110 毫秒以前的特徵直接當預測，平均誤差依序增加","本次六秒原音的實測基準。三組是同一批 587 個目標，預測器只做一次複製；柱高是 log-Mel 特徵的平均絕對誤差。")
+r'''<p>實測結果是 3.003、6.855、11.717 dB。這個例子展示：預測距離變長，單靠延續當下特徵會更吃力。若接著訓練 APC，可以檢查訓練後是否明顯改善這個基準，再用下游任務比較學到的表示。</p>
<p>前一個實驗同時看左右兩側，這一個只讀較早特徵，因此分別對應雙向遮罩與因果預測的資訊條件。兩個實驗的中心數也各自列明，程式與原始特徵都附在文末。</p>'''))
S.append(sec("continuous-and-discrete","wav2vec 2.0 與 HuBERT：補回什麼，會改變學到的東西",
frame(3010,"左側 wav2vec 2.0 比較正確量化表示與負例，右側 HuBERT 預測離線分群產生的目標編號","左圖的 q 是量化目標，對比學習要求上下文表示辨認正確候選；右圖的 z 由分群提供，模型在被遮位置預測其分類。")
+r'''<p>Mockingjay 與 APC 直接預測連續聲學特徵。wav2vec 2.0（2020）則先將局部表示量化，再讓遮罩後的上下文表示，在正確目標與負例之間做對比學習；它還用多樣性目標鼓勵碼本使用。</p>
<p>HuBERT（2021）把離線分群產生的群組編號當成分類目標。最初可以從 MFCC 分群，後續再利用學到的隱藏表示產生更好的群組。即使每個編號沒有人工命名，模型仍能從前後文練習預測穩定的聲學單位。</p>'''
+table(["訓練方式","模型要回答的題目","目標資料從哪裡來"],[
["連續重建","這個位置的特徵數值是多少？","原始聲學特徵"],
["wav2vec 2.0 對比學習","候選裡哪一個量化表示屬於這裡？","聲音的量化表示與抽樣負例"],
["HuBERT 分群分類","這個位置應屬於哪一群？","離線分群的 pseudo-label"]])
+r'''<p>例如一個 HuBERT 式分類目標是群組 7，而模型給它的機率為 0.6，該位置的交叉熵就是 \(-\ln0.6\approx0.5108\)。訓練拉高正確群組的機率；下游讀取的通常是分類頭之前的隱藏表示。這個數字是講義自訂算例。（機制整理見 '''
+cite("superb",3,"SUPERB 的模型介紹")+'、'+cite("wu",6,"wav2vec-U 的 wav2vec 2.0 背景")+'）</p>'))

S.append(sec("superb","2021：把同一份表示送去做十種任務",
r'''<p>如果只看語音辨識，很容易選到擅長發音內容的模型。SUPERB 把語音表示放到多種任務裡，讓內容、語者、情緒與語意各自有一張成績單。2021 年初始版本包含以下十項：</p>'''
+table(["資訊類別","任務","常見評分方向"],[
["內容","PR 音素辨識、ASR 語音辨識、KS 關鍵字偵測、QbE 聲音查詢","PER／WER 越低越好；分類正確率與檢索分數越高越好"],
["語者","SID 語者分類、ASV 語者驗證、SD 語者分段","SID accuracy 越高越好；ASV EER、SD DER 越低越好"],
["語意","IC 意圖分類、SF 槽位填入","分類正確率、槽位 F1／錯誤率"],
["情緒","ER 情緒分類","分類正確率越高越好"]])
+frame(3465,"SUPERB 的任務版圖涵蓋內容、語者、韻律、語意與合成","2025 投影片把後續擴充也放在一起，例如右側的語音生成任務。本節的數值表採 2021 初始論文，因此使用上方列出的十項任務設定。")
+r'''<p>實驗凍結預訓練 backbone，為每個任務配上較小的 head，並控制比較用的 head 與調參條件。多數任務可以學不同層的加權組合；QbE 則使用 DTW，比較層與距離設定。每個任務採適合自己的輸出方式。（'''
+cite("superb",2,"SUPERB §2")+'）</p>'))
S.append(sec("which-layer","同一個模型，換一層取表示，成績就可能改變",
frame(3614,"HuBERT Large 與 wav2vec 2.0 Large 的逐層音素、語者任務曲線","藍線讀左軸 SID accuracy，紅線讀右軸 100−PER，兩者向上都較好；實線是 HuBERT，虛線是 wav2vec 2.0。這張課堂圖呈現的是各層接任務後可讀出的資訊。")
+r'''<p>沿 HuBERT 的藍色實線看，前中段的語者分類表現較高，後段下降；紅色實線的音素辨識表現則向後提升。再看 wav2vec 2.0 的虛線，最後幾層出現明顯下降。把最後一層固定當作唯一輸出，可能錯過更適合任務的中間表示。</p>
<p>這種逐層比較的讀法是：固定一套下游訓練方式，換取出的層，觀察下游能使用哪些線索。換模型、任務或 head，峰值也可能移動。TERA 的研究在自己的音素／語者設定中就觀察到末層有利的結果；因此實作時可以把多層混合列為候選，再由任務資料學權重。（'''
+cite("tera",6,"TERA 的下游設定與層使用")+r'''）</p>
'''))
S.append(sec("layer-mixture","讓下游自己調配每一層的比例",
frame(3685,"多層隱藏表示各乘一個權重，相加後交給任務 head","同一個時間位置，從每層取一個向量，再逐座標加權相加。權重跟著任務的 loss 更新，backbone 可以維持凍結。")
+r'''<p>假設每層都輸出同樣維度的 \(h_t^{(\ell)}\)。為了讓例子容易計算，我們用 softmax 將三個可學參數 \(a_1,a_2,a_3\) 轉成非負且總和為 1 的權重：</p>
<p>\[\begin{aligned}w_\ell&=\frac{e^{a_\ell}}{\sum_j e^{a_j}},\\\bar h_t&=\sum_{\ell=1}^{3}w_\ell h_t^{(\ell)}.\end{aligned}\]</p>
<p>這裡每層共用一個標量權重，沿所有時間位置使用。下游 head 再讀 \(\bar h_t\) 產生預測。訓練 head 和三個 \(a_\ell\) 時，backbone 的每一層向量都保持固定。</p>
<p>一個常見的混淆來自「凍結」：凍結的是 backbone 參數，任務的 loss 仍可對混合權重和 head 求梯度。實作上只要把 encoder 的輸出當固定輸入，就能繼續更新後面的可學部分。（多層加權的評估用法見 '''
+cite("superb",2,"SUPERB §2")+'。）</p>'))
S.append(sec("layer-gradient","三個權重的一步梯度，完整算給你看",
r'''<p>以下向量由講義指定，表示同一個輸入在三層的輸出：</p>
<p>\[\begin{aligned}h^{(1)}&=(0.2,1.0),\\h^{(2)}&=(1.0,0.2),\\h^{(3)}&=(0.3,0.3).\end{aligned}\]</p>
<p>將第一維稱作「內容座標」、第二維稱作「語者座標」，只是方便指認這兩個人造訊號。先讓固定 head 讀第一維，目標值為 1。初始 \(a=(0,0,0)\)，所以 \(w=(1/3,1/3,1/3)\)，預測 \(z=0.5\)，loss 為 \(L=\tfrac12(z-1)^2=0.125\)。</p>
<p>令每層第一維為 \(f_\ell\)，由 softmax 的導數可得：</p>
<p>\[\begin{aligned}\frac{\partial z}{\partial a_\ell}&=w_\ell(f_\ell-z),\\\frac{\partial L}{\partial a_\ell}&=(z-1)w_\ell(f_\ell-z).\end{aligned}\]</p>
<p>代入 \(f=(0.2,1.0,0.3)\) 與 \(z=0.5\)，得到：</p>
<p>\[\begin{aligned}\nabla_a L&=(-0.5)\frac13(-0.3,0.5,-0.2)\\&=(0.05,-0.083333,0.033333).\end{aligned}\]</p>
<p>學習率設為 1，梯度下降後 \(a'=(-0.05,0.083333,-0.033333)\)。再做 softmax，得到 \(w'=(0.316512,0.361656,0.321831)\)，預測提高到 0.521508，loss 降到 0.114477。第二層提供最接近目標的內容座標，因此這一步增加了它的比例。</p>'''))
S.append(sec("layer-training","把三個參數真的更新 300 次，兩個任務各選哪一層？",
r'''<p>實驗固定剛才的三個向量，分別讓 head 讀第一維或第二維，兩邊目標都是 1。各跑 300 次梯度下降，學習率 1；可更新的只有三個 softmax logits。每一步的權重、預測、loss 與梯度都存進結果檔。</p>'''
+plot("layer-weights","三層自訂表示的權重從平均分配變成任務各自偏好的層，兩條 loss 曲線重合","這是單一人造輸入的實際數值最佳化。第一維任務偏向第 2 層，第二維任務偏向第 1 層；兩組資料只交換前兩層座標，所以 loss 曲線相同。")
+table(["設定","第 1 層權重","第 2 層權重","第 3 層權重","loss"],[
["初始","0.333333","0.333333","0.333333","0.125"],
["第一維，300 步","0.023143","0.950440","0.026417","0.0006847"],
["第二維，300 步","0.950440","0.023143","0.026417","0.0006847"]])
+r'''<p>兩個任務最後的預測都是 0.962994，選層比例卻不同。這個小實驗把「任務 loss 決定混合比例」拆成三個可逐步檢查的參數。真實 SUPERB 使用的是語音模型的高維表示和多筆資料，下一節看原論文的任務表。</p>'''
+code('import math\nf = [0.2, 1.0, 0.3]\na = [0.0, 0.0, 0.0]\nfor step in range(301):\n    e = [math.exp(v - max(a)) for v in a]\n    w = [v / sum(e) for v in e]\n    z = sum(wi * fi for wi, fi in zip(w, f))\n    if step < 300:\n        g = [(z - 1) * wi * (fi - z) for wi, fi in zip(w, f)]\n        a = [ai - gi for ai, gi in zip(a, g)]\nprint([round(v, 6) for v in w], round(0.5 * (z - 1)**2, 7))')
+r'''<p>輸出：<code>[0.023143, 0.95044, 0.026417] 0.0006847</code>。</p>'''))
S.append(sec("superb-results","模型變大之後，哪種任務真的進步？",
r'''<p>下面摘錄 SUPERB 2021 Table 2。PR 用 PER、SID 用分類正確率、ASV 用等錯誤率 EER。EER 是調整驗證門檻後，誤接受與誤拒絕相等時的錯誤率。</p>'''
+table(["凍結的表示模型","PR：PER ↓","SID：accuracy ↑","ASV：EER ↓"],[
["wav2vec 2.0 Large","4.75%","86.14%","5.65%"],
["HuBERT Base","5.41%","81.42%","5.11%"],
["HuBERT Large","3.53%","90.33%","5.98%"]])
+r'''<p>HuBERT Large 的音素辨識和語者分類優於 Base，語者驗證的 EER 卻較高。若你做的是「這兩段是否同一個人」，ASV 欄最貼近需求；若是在已知名單中選出說話者，就看 SID。</p>
<p>這兩個 HuBERT 版本的預訓練資料也不同：Base 使用 LibriSpeech 960 小時，Large 使用 Libri-Light 60k 小時設定。這張表適合比較可拿來用的整體表示，想分離模型尺寸與資料量的效果，則要另做固定資料條件的對照。（'''
+cite("superb",4,"SUPERB Table 2")+ '）</p>'))

S.append(sec("wav2vec-u","2021：選對第 15 層之後，還有一整條辨識流程",
r'''<p>wav2vec-U 把強大的自監督表示接進無配對語音辨識。英語實驗使用以約 53k 小時未標註語音預訓練的 wav2vec 2.0 Large，取其第 15 個 Transformer 層的表示。原文逐層診斷時，曾在凍結表示上訓練有音素標籤的線性 CTC probe，第 15 層的 PER 最低；這是選層分析使用標籤的地方。</p>
<p>選完層之後，聲音仍要經過以下處理：</p>'''
+table(["順序","操作","要處理的問題"],[
["1","每約 20 ms 取一個第 15 層表示","取得適合發音辨識的特徵"],
["2","以 128 群 k-means 分群；群組改變處切段","相鄰相似表示合成較長的單位"],
["3","PCA 降到 512 維，再對段內特徵取平均","壓低維度與局部變動"],
["4","再對相鄰兩段的表示取平均","進一步降低輸出序列速率"],
["5","小型 temporal CNN 產生音素分布，與文字音素序列做 adversarial training","從兩批未配對資料學出語音到音素的對應"]])
+r'''<p>文字端透過字典產生音素，並安排 SIL；聲音端也處理靜音。generator 的訓練另外加入相鄰預測平滑與音素使用多樣性的項目。這些步驟一起影響後面的 PER，選層是其中一個明確可檢查的接口。（'''
+cite("wu",8,"wav2vec-U §3：選層；切段細節續第 9–10 頁")+'；'+cite("wu",12,"§4：generator／discriminator，目標續第 13–14 頁")+'）</p>'))
S.append(sec("wav2vec-u-results","把 GAN 與後續自訓練分開，PER 才讀得清楚",
r'''<p>PER 把音素序列對齊後的替換 \(S\)、刪除 \(D\)、插入 \(I\) 相加，再除以參考音素數 \(N\)：</p>
<p>\[\mathrm{PER}=\frac{S+D+I}{N}.\]</p>
<p>例如參考有 20 個音素，替換 2、刪除 1、插入 1，PER 就是 \(4/20=20\%\)。插入數計入分子，模型輸出過長時也會受到懲罰。</p>
<p>下面固定看 wav2vec-U 原論文 Table 3 的 <strong>TIMIT core test、4-gram 解碼</strong>：</p>'''
+table(["文字與語音的資料關係","wav2vec-U","加入 self-training"],[
["Matched：同一批語句的兩種資料，訓練不給逐句配對","17.8% PER","12.0% PER"],
["Unmatched*：語音和文字來自不同語句集合","22.3% PER","15.0% PER"]])
+r'''<p>* 原表的 unmatched 兩列帶有星號，表示採用未排除 SA 語句的非標準資料設定。比較 matched 與 unmatched 時，資料是否配對、SA 語句處理都要一起看。</p><p>自訓練先用目前系統產生偽標籤，再訓練 HMM 系統，接著用更新的偽標籤微調 wav2vec 2.0。原文 Table 7 將這些步驟逐一比較。若要重作某個分數，就沿著它那一列把資料關係、測試切分、解碼語言模型與自訓練階段一起固定。（'''
+cite("wu",20,"Table 3")+ '；'+cite("wu",22,"Table 7")+'）</p>'))
S.append(sec("reborn","2024：讓後面的音素預測，回頭教前面怎麼切",
r'''<p>wav2vec-U 以分群變化決定邊界。REBORN 進一步讓邊界成為可學策略：切得好不好，由後面產生的音素序列來提供回饋。這讓切段目標直接對準辨識流程。</p>
<p>在 REBORN 的記號裡，\(b_t=1\) 表示從第 \(t\) 幀開始新的一段。策略先抽樣邊界，將段內表示平均，再交給固定的音素預測器產生序列。reward 會比較目前序列 \(y\) 和上一輪序列 \(y'\)：</p>
<p>\[\begin{aligned}R_{\mathrm{ppl}}&=\operatorname{PPL}(y')-\operatorname{PPL}(y),\\R_{\mathrm{edit}}&=-\frac{\operatorname{Lev}(y',y)}{|y'|},\\R_{\mathrm{len}}&=1-\frac{\big||y|-|y'|\big|}{|y'|}.\end{aligned}\]</p>
<p>第一項鼓勵音素語言模型認為較自然的序列；第二項控制和上一輪的改動；第三項鼓勵長度維持接近。實作再做各項 batch 正規化與加權。三項一起使用，策略就會同時考慮流暢程度、變動幅度與長度。</p>
<p>訓練在兩段之間交替：先固定音素預測器，更新切段策略；再固定新切法，更新 GAN 音素預測器。相鄰片段若預測相同音素，還會合併。初始策略與預測器接續 wav2vec-U 的結果。（'''
+cite("reb",5,"REBORN Eq. 1–4；交替訓練續第 6 頁")+'）</p>'))
S.append(sec("boundary-vs-task","邊界 F1 比較低，辨識為什麼反而比較好？",
r'''<p>先看 REBORN Table 4 的切段分析：固定同一個音素預測器，換不同切法，並在合併前檢查邊界。人工音素切點是邊界 F1 的參考，音素預測則有自己的 PER。</p>'''
+table(["切法","邊界 F1 ↑","每秒段數","音素 PER ↓"],[
["人工音素邊界","1.00","11.89","13.8%"],
["k-means 邊界","0.70","14.27","19.3%"],
["Strgar–Harwath 邊界方法","0.75","12.26","23.2%"],
["REBORN","0.65","16.29","12.9%"]])
+r'''<p>REBORN 的邊界 F1 較低、切得較密，卻讓這個固定預測器得到最低 PER。對一個已有誤差的預測器，額外的片段可能提供較好使用的表示，後續相同音素還能合併。若目標是辨識，就直接用辨識結果回饋切段；若目標是精準音素時間戳，則另看邊界評估。（'''
+cite("reb",8,"Table 4 的固定預測器分析")+'）</p>'
+frame(3978,"REBORN 與其他無配對辨識方法在 LibriSpeech 的音素錯誤率，含自訓練結果","這張投影片的縱軸是 PER。最右側 5.4% 是 REBORN 加 HMM self-training；原論文同一設定的 WER 為 9.6%。")
+r'''<p>再看完整系統的另一個實驗，使用 LibriSpeech train-clean-100 聲音，文字來自剩餘 860 小時部分的逐字稿，兩批語句不重疊。在 test-clean 上，REBORN 本體為 8.9% PER／13.1% WER，加 HMM self-training 後為 5.4% PER／9.6% WER。這些是 Table 1 的整體結果，和上表固定預測器的分析各自有明確條件。（'''
+cite("reb",7,"Table 1：LibriSpeech 整體結果")+'）</p>'))

S.append(sec("speech-qa","聽完錄音找答案：可以先轉文字，也可以直接讀語音單位",
frame(4117,"語音文章與語音問題先經 ASR，再交給文字問答模型","兩路 ASR 各產生一段文字，文字 QA 再找答案。辨識錯在哪裡，會影響後面的問題理解與答案定位。")
+r'''<p>想像錄音說：「會議改到星期四下午三點」，問題是「會議改到什麼時候？」一條路先把文章與問題各自轉成文字，再讓文字 QA 找答案。這樣可以直接使用既有文字問答模型；整體品質會受到 ASR 輸出的影響。</p>
<p>DUAL（2022）研究另一條路：把文章和問題的聲音都轉成離散單位，交給文字預訓練模型，預測答案在原錄音裡的<strong>起始與結束時間</strong>。以這個例子來說，輸出是「星期四下午三點」那段聲音的區間。</p>'''
+frame(4158,"語音文章與問題直接經 HuBERT 表示後交給下游問答 head","投影片畫出大方向；原研究在 HuBERT 與問答 head 之間還有分群、去重和 Longformer。下一節把這些步驟逐一展開。")
+'<p>訓練資料含答案區間：原研究從 SQuAD 的答案文字出發，以 Montreal Force Aligner 標出語音時間，再用這些區間教起點與終點。語音表示的預訓練、文字模型的預訓練、以及答案定位的監督，各自負責不同部分。（'+cite("dual",3,"DUAL §2.2.3 與資料說明")+'）</p>'))
S.append(sec("dual-time-mapping","去重後找到第幾個 token，如何換回原音的秒數？",
r'''<p>DUAL 凍結 HuBERT Large，取第 22 層、約每 20 ms 一個表示，再用 k-means 轉成離散單位。相鄰相同單位合併後，序列變短，同時記住每一段原本持續幾格。接著為各單位隨機分配既有的文字預訓練 embedding，作為 Longformer 的輸入，再微調 Longformer 與起點／終點 head。</p>
<p>自訂一串 20 ms 網格上的單位：<code>[3,3,7,7,7,2]</code>。去重後得到 <code>[3,7,2]</code>，run length 是 <code>[2,3,1]</code>。如果問答模型選中單位 7，它前面已有 2 格、自己佔 3 格，所以答案區間是：</p>
<p>\[\begin{aligned}\text{start}&=2\times20=40\ \mathrm{ms},\\\text{end}&=(2+3)\times20=100\ \mathrm{ms}.\end{aligned}\]</p>
<p>用半開區間表示為 \([40,100)\) ms。一般而言，若答案從去重位置 \(a\) 到 \(b\)，兩端都包含，則以網格間距 \(\Delta\) 和各 run 長度 \(r_j\) 映回：</p>
<p>\[\begin{aligned}t_{\mathrm{start}}&=\Delta\sum_{j\lt a}r_j,\\t_{\mathrm{end}}&=\Delta\sum_{j\le b}r_j.\end{aligned}\]</p>
<p>這條映射讓壓縮過的序列保有回到原音的時間座標。起點和終點 head 各自輸出一個分布，訓練 loss 是真實起點與真實終點的負 log probability 相加。（'''
+cite("dual",2,"DUAL 的去重、預訓練文字模型與區間預測")+'）</p>'))
S.append(sec("dual-results","分群數、語音來源與 ASR 品質，會怎麼改變問答結果？",
r'''<p>DUAL 的 NMSQA 訓練資料約 297 小時，由語音合成產生；dev 約 38 小時也用合成語音；test 約 2.67 小時則由 60 位真人錄製。下表固定看<strong>真人 test 的答案區間評分</strong>。FF1 以時間幀計算答案區間的 F1；AOS 衡量預測與答案聲音區間的重疊，兩者越高越好。</p>'''
+table(["系統","FF1","AOS"],[
["SpeechBrain ASR → 文字 QA","17.3","15.3"],
["wav2vec 2.0 ASR → 文字 QA","64.2","57.4"],
["DUAL，64 個群組","39.0","33.0"],
["DUAL，128 個群組","55.9","49.1"],
["DUAL，512 個群組","17.3","12.5"]])
+r'''<p>128 群的 DUAL 高於這裡的 SpeechBrain 串接系統，wav2vec 2.0 串接系統又更高。分群數也有明顯影響：512 群在合成 dev 的 FF1 為 55.0，真人 test 卻降到 17.3；作者推測較細的單位保留更多聲學細節，讓合成到真人的分布差異更難處理。（'''
+cite("dual",3,"Table 2")+ '；'+cite("dual",4,"§4.2 的分析")+ '）</p>'
+frame(4240,"依 SpeechBrain WER 分組的 NMSQA dev 問答結果，DUAL 曲線與串接模型曲線呈現不同變化","橫軸是各組資料的 ASR WER，縱軸是 FF1。每個點來自不同 WER 區間的 dev 子集；圖中高 WER 組的串接系統下滑較大。")
+r'''<p>圖中作者把 dev 題目按 SpeechBrain 的辨識 WER 分組，再各自計算兩種方法的 FF1；原文報告 WER 超過 30% 的組別，DUAL 優於該 SpeechBrain 串接基準。這種分組讓我們看見困難資料上的表現；若要量出「多一個辨識錯誤造成多少損失」，可以另設計同一題逐步改動 ASR 輸出的對照實驗。</p>'''))
S.append(sec("toward-speech-lm","走到 2021 的 GSLM：表示開始變成可以接龍的單位",
frame(4344,"GSLM 把波形轉成 token，語言模型延續 token，再由 detokenizer 回到波形","上方是聲音與單位之間的兩個方向，下方是沿單位序列接龍。這裡把先前學到的語音表示接進生成流程。")
+r'''<p>前面一直在問：向量能支撐什麼任務、哪些層容易讀出資訊？GSLM 接著利用離散單位做序列模型，從一段語音的前綴預測後續單位，再透過 detokenizer 產生聲音。表示的品質、序列的長度與還原模型的能力，開始一起影響生成。</p>
<p>到了後來的語音 LM，文字預訓練、文字語音交錯、codec 多層排列又加入了新的設計選擇。它們的完整流程已放在 <a href="#/lesson/speech-representation">語音表示：從波形到離散 token</a>與 <a href="#/lesson/speech-generation">讓模型開口：從接龍到邊說邊想</a>。</p>
<p>帶著本篇的經驗讀這些模型，最值得先找的是三個接口：聲音在哪裡降成較慢的序列、哪個訓練目標決定表示內容、哪個模組保留或重新預測時間。前面的每個小實驗，都對應其中一個可觀察的變化。</p>'''))
S.append(sec("reproduce","把本篇的六張圖與數字重新算一次",
r'''<p>在專案根目錄執行：</p>'''
+code('.venv/Scripts/python.exe experiments/speech_evolution_examples.py',"shell")
+r'''<p>程式使用 NumPy、Matplotlib 與 Python 的 WAV 讀取，會重新計算 DTW、256 種切段、一次 Bernoulli 策略更新、兩組三參數最佳化，以及六秒原音的 log-Mel 特徵、遮罩插值和過去複製基準。</p>'''
+table(["檔案","裡面放什麼"],[
['<a href="experiments/speech_evolution_examples.py">speech_evolution_examples.py</a>',"所有數值計算與六張圖的繪製"],
['<a href="experiments/output/speech-evolution/results.json">results.json</a>',"設定、逐步權重／梯度、分段結果、兩種音訊基準的量測"],
['<a href="experiments/output/speech-evolution/arrays.npz">arrays.npz</a>',"原音浮點波形、598×80 特徵、中心位置、預測與誤差矩陣"],
['<a href="assets/audio/speech-codec/source-24k-mono.wav">source-24k-mono.wav</a>',"原片 07:05–07:11 的六秒輸入"]])
+r'''<p>想改動時，可以先挑一個可預測的方向。把切段 λ 提高，觀察段數如何改變；交換兩層的人造座標，看看權重是否跟著交換；增加遮罩跨度，檢查哪些聲音位置的誤差最先變大。這些修改都能從輸入、目標到輸出逐步追蹤。</p>
<p>課堂的完整來源為 2025 秋 <a href="https://www.youtube.com/watch?v=CbIPjrOj2Tc">語音語言模型發展史</a>與 <a href="sources/pdf/genai-ml2025-speechllm.pdf">128 頁投影片</a>。本篇詳寫前半段的表示、選層、無配對辨識與語音問答；後半段的對齊、生成與即時互動接到另外兩篇。</p>'''))

E=[
ex("DTW 比較 [0,1,0] 與 [0,0,1,1,0]，以本篇平方差和允許路徑計算，最低成本是多少？",["0","1","5"],0,"同一個 0 或 1 可以對應候選中的重複位置；選到的路徑每一格局部差值都為零。"),
ex("[0,1,0] 與 [0,0,1] 平均值相同，DTW 成本卻不同，主要原因是什麼？",["DTW 會先按大小排序","DTW 保留時間順序，平均值省略了順序","平均值計算必定有誤"],1,"DTW 的路徑只向前走，最後一個位置的不同也會計入成本；單一平均值無法呈現排列方式。"),
ex("原始 2016 Audio Word2Vec 實驗中，輸入單字的邊界怎麼取得？",["由模型只靠重建完全自行找出","每 20 ms 固定切一個單字","逐字稿搭配 forced alignment"],2,"原實驗先取得單字切點，再用 MFCC 重建訓練向量。後來的 Segmental 方法進一步學切段。"),
ex("已預先存好 M 個 d 維向量，暴力掃描所有候選的相似度，大致隨哪個量成長？",["M×d","只隨 d，完全不受 M 影響","M²×d²"],0,"每個候選要比較 d 個座標，共 M 個候選，因此約 O(Md)，另加這次查詢的編碼成本。"),
ex("九點例子切成三段，R＝0.08、λ＝3，原論文形式 r＝−max(R,λK/T) 給多少 reward？",["−0.08","−1","−1.08"],1,"λK/T＝3×3/9＝1，max(0.08,1)＝1，因此 reward 是 −1；−1.08 對應另一種加總式。"),
ex("九點例子 λ＝90 時，任意兩段切法的段數代價至少是多少？",["10","18.08","20"],2,"90×2/9＝20。單段目標值 18.08 較低，所以該設定選一段。"),
ex("切開機率 0.4，抽到切開；reward＝−1、baseline＝−1.5。沿 reward 梯度更新後，機率會往哪裡走？",["上升，因為 advantage＝0.5","下降，因為 reward 是負數","保持不變，因為機率尚未超過 0.5"],0,"表現比較的是 reward−baseline。advantage 為正，所以增加這次抽到動作的 log probability；本例更新後約 0.407221。"),
ex("若系統目標是把包含查詢詞的錄音排前面，Segmental 的哪個指標最貼近需求？",["每秒切出的片段數","Spoken term detection 的 MAP","只看邊界 F1"],1,"MAP 直接評估檢索排序；若要提供單字切點，再另外看邊界 precision、recall 和時間誤差。"),
ex("2018 GAN 實驗的 36.05% 指什麼？",["任何連續語音的 WER","所有字句完全正確的比例","已知音素邊界下，無關文字與六模型整合的音素分類正確率"],2,"Table 1 使用已切好片段，六個 Gumbel-softmax 模型 ensemble，報告的是 phoneme accuracy。"),
ex("兩批資料『沒有逐句配對』時，模型還可以使用哪個訊號？",["文字轉成音素後的序列分布","每段聲音的正確逐字稿配對","測試集答案作為每次更新的目標"],0,"2018 方法利用字典將文字轉成音素序列，再以 adversarial training 對齊兩批序列分布。"),
ex("Mockingjay 被選作目標的位置中，有一部分保留原值，這些位置怎麼處理？",["完全刪去，不能算 loss","仍計入預測 loss","直接當成測試集"],1,"原方法對選中的 15% 位置計算重建目標，其中保留原值的分支也參與訓練。"),
ex("24 kHz 的六秒原音，窗長 600、hop 240，只取完整窗，有幾個位置？",["600","599","598"],2,"floor((144000−600)/240)+1＝598。最後不足一窗的部分不另外補成新位置。"),
ex("25 ms 窗、10 ms hop 的連續七個特徵位置，曾參考多寬的波形範圍？",["85 ms","70 ms","175 ms"],0,"從第一窗到第七窗的起點差 6×10 ms，再加最後一窗的 25 ms，共 85 ms。"),
ex("中心對稱遮七格，最近的兩個可見位置距中心各幾格？",["3 格","4 格","7 格"],1,"被遮的是 t−3 到 t+3，因此最近可見位置是 t−4 與 t+4。"),
ex("本篇遮罩實驗的 2.063／5.074／9.401 dB，是如何得到的？",["訓練三個語音模型後的 WER","直接聆聽後給的主觀評分","相同 576 個中心，左右插值的 80 維 log-Mel 平均絕對誤差"],2,"三組只改遮罩跨度與可見鄰居距離；先對頻帶、再對中心平均，得到特徵預測的誤差。"),
ex("APC 預測 x(t+n) 時，模型可讀到哪些聲學特徵？",["x1 到 xt","整段語音，包含 x(t+n)","只有 x(t+n) 本身"],0,"APC 使用因果資訊條件。RNN 逐步讀取，Transformer 版本用因果遮罩。"),
ex("本篇引用的 frozen RNN APC，在列出的 n＝1、3、5、20 中，哪個 WSJ dev93 WER 最低？",["n＝1","n＝3","n＝20"],1,"Table 1 的 RNN 結果依序為 17.2、15.2、16.3、20.9%。最佳距離和模型、資料條件有關。"),
ex("用過去特徵直接複製的實驗，距離由 10 ms 增到 110 ms，量到什麼變化？",["參考語句變長","音訊取樣率提高","同批目標的平均特徵誤差從 3.003 升到 11.717 dB"],2,"輸入仍是同一段六秒原音，只改被複製的歷史位置，展示局部平滑線索隨距離減弱的情況。"),
];

E += [
ex("HuBERT 的離散預訓練目標主要從哪裡來？",["離線分群的群組編號","每個音素都由人工命名","任意把文字詞彙表按音高排序"],0,"先以聲學特徵或已學表示做分群，再把群組編號當 pseudo-label，訓練模型預測被遮位置。"),
ex("SUPERB 凍結 backbone 後，多層混合的權重為什麼還能學？",["凍結會自動把所有權重設為 1","混合權重與 head 是另外的可學參數","必須先把 backbone 全部解凍"],1,"固定的隱藏表示仍可作為輸入，任務 loss 會對後面的混合 logits 和 head 產生梯度。"),
ex("表中 HuBERT Base 的 ASV EER 是 5.11%，Large 是 5.98%。若任務是驗證兩段是否同一人，這一欄哪個較好？",["Large，因為模型大","兩者相同","Base，因為 EER 較低"],2,"這個 ASV 設定下 Base 的錯誤率較低；PR 與 SID 另外看各自欄位。"),
ex("三層第一維是 [0.2,1.0,0.3]，初始權重都為 1/3，預測 z 是多少？",["0.5","1.5","0.3"],0,"(0.2+1.0+0.3)/3＝0.5。目標為 1 時，半平方誤差為 0.125。"),
ex("三層例子的梯度是 [0.05,−0.083333,0.033333]，梯度下降首先增加哪個 logit？",["第 1 層","第 2 層","第 3 層"],1,"更新 a←a−ηg，第 2 層梯度為負，所以其 logit 增加；重新 softmax 後權重也上升。"),
ex("三層例子兩個任務的 loss 曲線重合，最終權重卻不同，原因是什麼？",["程式沒有真的更新參數","兩個任務必定需要相同層","兩份人造訊號交換前兩層，最佳比例也跟著交換"],2,"第一維偏好第 2 層，第二維偏好第 1 層。對稱資料與相同初始化造成相同的 loss 數值。"),
ex("wav2vec-U 第 15 層的選擇，原文以哪種分析取得證據？",["在凍結各層上訓練有音素標籤的 CTC probe","只看 embedding 的平均數","規定所有語音模型一律取第 15 層"],0,"逐層 probe 是有標籤的診斷；後續無配對 GAN 訓練的資料條件另列。"),
ex("固定 TIMIT matched、core test、4-gram 解碼，17.8% 到 12.0% PER 的差異對應什麼？",["把測試集換成另一種切分","加入後續 self-training 流程","只把模型最後一層改成第 15 層"],1,"17.8% 是該條件的 wav2vec-U，12.0% 是加上偽標籤、HMM 與後續模型訓練的結果。"),
ex("參考有 20 個音素，替換 2、刪除 1、插入 1，PER 是多少？",["10%","15%","20%"],2,"(2+1+1)/20＝0.2。插入也算入分子。"),
ex("REBORN 加 HMM self-training 的 5.4 與 9.6，在本篇 LibriSpeech test-clean 表中各指什麼？",["5.4% PER、9.6% WER","5.4% WER、9.6% PER","訓練與測試的分類正確率"],0,"PER 以音素序列評估，WER 以單字序列評估。圖上最右棒是 5.4% PER。"),
ex("固定音素預測器的邊界分析中，REBORN 邊界 F1 較低、PER 卻較好。若目標是辨識，應優先改善哪個量？",["和人工邊界一致就結束","直接量辨識 PER，並用它檢查切段效果","每秒段數越少越好"],1,"任務目標決定指標。某種切段可能讓現有預測器更容易使用表示，實際效果可由辨識 PER 觀察。"),
ex("REBORN 的舊序列 PPL＝20、新序列 PPL＝17，未正規化的 R_ppl 是多少？",["−3","37","3"],2,"定義為 PPL(舊)−PPL(新)＝20−17＝3，較低的新序列 perplexity 帶來正向回饋。"),
ex("DUAL 2022 的主要輸出是什麼？",["答案在語音文章中的起始與結束區間","自由生成一段新聲音回答","整段錄音的語者 ID"],0,"這是 extractive speech QA：利用問題找出原錄音中的答案聲音片段。"),
ex("20 ms 網格的 [3,3,7,7,7,2] 去重後選中 7，對應哪個區間？",["[20,60) ms","[40,100) ms","[60,120) ms"],1,"前面有兩格，所以起點 40 ms；到該 run 結束累積五格，所以終點 100 ms。"),
ex("DUAL Figure 3 的每個 WER 點是怎麼形成的？",["在同一題固定加入一個辨識錯誤","訓練到不同 epoch","將不同 dev 題目依 SpeechBrain ASR WER 分組"],2,"每個點是不同子集上的問答 FF1；這是分組觀察，若研究單一錯誤的因果影響，可另做同題受控擾動。"),
ex("DUAL 512 群在合成 dev 的 FF1 為 55.0、真人 test 為 17.3，這組觀察最值得追哪個因素？",["單位細節與合成到真人的資料分布差異","把 FF1 改名成 WER","假設群組越多就會在所有資料上越好"],0,"作者推測更細的單位保留聲學細節，增加跨語音來源的難度。可比較同一系統在不同來源與不同 K 的結果。"),
ex("去重後要把答案映回時間，除了單位編號還要保留什麼？",["編號排序後的名次","每個相鄰 run 的原始長度","碼本中的最大編號"],1,"run length 讓壓縮後的位置可透過累積和回到原始時間網格。"),
ex("遮罩插值與過去複製實驗，哪一項資訊條件不同？",["前者使用不同語者的原音","後者把取樣率改成 16 kHz","前者看左右兩側，後者只看更早的特徵"],2,"兩者使用同一份六秒特徵，分別對應雙向補缺與因果預測的基準。"),
]
sources=[dict(id="genai-ml2025-speechllm",title="2025 秋・語音語言模型發展史",url="https://www.youtube.com/watch?v=CbIPjrOj2Tc",year=2025,kind="video",pdf="sources/pdf/genai-ml2025-speechllm.pdf",read="本階段完整閱讀字幕索引 0–3097（00:00–1:41:59）及 PDF 1–73 頁；加上前階段已讀部分，合計完整閱讀 4,459 則字幕（00:00–2:29:01.032）、128 頁 PDF。影片 8941.098957 秒。官方項目 genai-ml2025-fall-t01-r016。本篇詳寫前半段新增歷史與機制，原兩篇承接 codec、對齊與生成。"),
dict(id="speech-six-second-audio",title="2025 春課程六秒實驗原音",url="https://www.youtube.com/watch?v=gkAyqoQkOSk&t=425s",year=2025,kind="video",read="本篇實驗取 07:05–07:11 的 24 kHz mono PCM16 WAV；同一原音用於遮罩插值與過去特徵複製。完整春季影片已在語音表示／生成階段讀完。")]
for key,(stem,title,year,read) in PAPERS.items():
    arxiv=stem.rsplit("-",1)[-1]
    sources.append(dict(id=stem,title=title,url="https://arxiv.org/abs/"+arxiv,year=year,kind="paper",pdf="sources/papers/"+stem+".pdf",read="實際閱讀 "+read))
lesson=dict(id="speech-model-evolution",title="語音表示怎麼學會：切段、遮罩與挑對模型層",topic="語音與語言",summary="從 2016 Audio Word2Vec 走到 REBORN 與 DUAL，沿著切段、遮罩、選層與答案時間對齊讀懂語音表示；附六秒原音的實測、完整手算與可重跑程式。",level="中階",minutes=145,prerequisites=["autoencoder-anomaly","attention-basics"],routes=["speech","train-small-model"],status="draft",sources=sources,sections=S,exercises=E,related=["speech-representation","speech-generation","autoencoder-anomaly","gan","self-supervised"],updated="2026-11-11",order=65)
out=ROOT.parent / ".qa/speech-model-evolution-full-draft.json"
out.write_text(json.dumps(lesson,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
manifest=dict(lesson=lesson["id"],date="2026-11-11",status="draft",source_video="CbIPjrOj2Tc",frames_seconds=adopted,original_frame_count=len(adopted),unique_original_frame_count=len(set(adopted)),all_native_frames_visually_reviewed=True,plots=plots,all_plots_visually_reviewed=True,section_count=len(S),exercise_count=len(E),output=out.relative_to(ROOT).as_posix())
(ROOT/"sources/notes/speech-model-evolution-draft-manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
print(json.dumps({**manifest,"bytes":out.stat().st_size},ensure_ascii=False))
