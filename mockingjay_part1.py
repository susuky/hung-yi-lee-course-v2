from mockingjay_common import *
def build():
 s=[]
 def add(*a,**k):s.append(section(*a,**k))
 add('learn-from-speech-before-labels','先聽大量語音，再把少量標籤用在需要的地方',
 p('同一段聲音裡，同時有「說了什麼」「誰在說」「語氣如何」等資訊。Mockingjay 想先從大量沒有文字標註的錄音學出一組表示，再交給音素、說話者或情感分類器。你可以把它想成：先練習把聲音整理成好用的線索，之後再用標籤教模型做特定判斷。這個出發點來自文字 BERT：先從大量無標註文字學表示，再透過特徵抽取或微調，接上問答、摘要等下游模型。')+
 p('這場 15 分鐘分享由 Andy T. Liu 主講，介紹 ICASSP 2020 的 Mockingjay。最醒目的結果出現在低資源實驗：只用 0.36 小時的音素標籤，微調後的表示得到 57.9% accuracy；直接使用 Mel 特徵的分類器，用完整 360 小時標籤得到 49.1%。這個對照的預訓練階段仍使用 360 小時無標註語音。後面會把兩個訓練階段與所有六個標註量逐一拆開。')+
 frame(60,'左側是文字 BERT，右側把輸入換成連續聲學影格；兩者都把學到的表示交給下游任務。'),[1,4],60)
 add('continuous-frames-and-hidden-representations','語音進來時，還是一格格連續數值',
 p('圖中的 A、B、C 是用來指認位置的小標籤。實際輸入是頻譜特徵向量，一格裡有許多實數；模型最後也輸出向量。對下游分類器來說，好的表示會讓它較容易分開音素、說話者或情感。')+
 p('文字 BERT 的遮罩目標是離散詞元；這篇直接處理連續聲學特徵，訓練時要重建被選中的聲學數值。論文也提到 vq-wav2vec 先把語音量化成離散單位的路線，藉此說明 Mockingjay 選擇直接重建連續特徵的設計。'),[1,2],60)
 add('future-prediction-and-current-frame','CPC、APC 預測未來，Mockingjay 補回當前缺口',
 p('講者先回顧 2018 年的 CPC 與 2019 年的 APC。CPC 用五層 CNN 加上 GRU，把過去的上下文整理成表示，再辨認未來的 latent 表示；APC 沿著文字語言模型的自回歸思路，預測未來聲學影格，以重建損失訓練。原片也交代，兩篇都用 phone 與 speaker 任務評估，APC 論文著重比較 CPC，並回報較好的結果。兩者把「目前累積的線索對未來有沒有用」當成學習訊號。')+
 p('Mockingjay 則把當前某些影格遮住，讓它從左邊與右邊一起找線索。預測目標還是那個位置原來的聲學內容。這個改動直接影響 attention 的可見範圍，也解釋為什麼作者選雙向 Transformer encoder。講者以會模仿聲音的鳥說明 Mockingjay 這個名字：模型在訓練時也練習把聲音補回來。')+
 table(['方法','可用上下文','學習目標'],[['CPC','先前上下文','辨認未來 latent'],['APC','先前上下文','重建未來影格'],['Mockingjay','被破壞序列的左右上下文','重建選中位置的當前影格']])+
 frame(180,'原片將 CPC、APC、Mockingjay 放在同一條時間軸，並列出 phone、speaker、sentiment 等比較任務。'),[1,4],180)
 add('walk-through-c-f-g-i','跟著 C、F、G、I 走一次完整訓練流程',
 p('先保留一份乾淨的 A…K 當答案，再把輸入的 C、F、G、I 清零。受破壞的序列進入雙向 encoder，每個時間位置都得到一個 hidden representation。訓練時，prediction head 把選中位置的表示轉回聲學特徵。')+
 frame(220,'輸入 C、F、G、I 已清零，encoder 仍為每個位置產生表示。')+
 p('接著只在選中的 C、F、G、I 比較預測與原答案。圖中用四個位置把資訊流畫清楚；實際訓練的選取比例設為 15%。')+
 frame(240,'紅框把 C、F、G、I 四個位置的輸入缺口、hidden representation、prediction head 與原始答案連起來。'),[1,2],220)
 add('selected-frame-l1','L1 的答案來自乾淨影格',
 p('令 M 為選中的位置，d 為重建特徵維度。下面用所有被計分數值的平均表示 L1；這也對應舊官方程式對 masked_select 結果使用 L1Loss 的方式。每個位置的每個特徵，都要拿預測值與乾淨答案相減、取絕對值，再加總平均。')+
 math(r'L=\frac{1}{|M|d}\sum_{t\in M}\sum_{j=1}^{d}|\hat x_{tj}-x_{tj}|')+
 p('例如兩格各有兩個特徵，四個絕對誤差為 0.2、0.3、0.1、0.4，loss 就是 1.0÷4=0.25。清零只是輸入端的處理，重建答案仍保留原數值。對沒有入選的位置，這個重建目標的直接輸出梯度為零；它們仍可能透過 attention 提供上下文而收到梯度。'),[2],240,['J02'],['mockingjay/model.py'])
 add('one-draw-for-the-whole-utterance','整句共用一次 80／10／10 抽籤',
 p('先選出約 15% 的位置，再為整句抽一次處理方式。抽到 80% 的分支，就把所有選中位置清零；抽到下一個 10%，就用同句的隨機影格替換；最後 10% 保持原值。三種情況都對選中的位置計算重建損失。')+
 frame(320,'原圖中的 B、D 同時走同一條分支：一起清零、一起換成 G/Y，或一起保持原樣。')+
 p('這個「整句共用」寫在論文第 3 頁，也出現在舊程式每個 utterance 只抽一個 dice 的位置。保留乾淨輸入的分支，讓預訓練也會看見之後抽特徵時使用的輸入形式。'),[2,3],320,['J01'],['utility/mam.py'])
 add('twenty-frames-three-selected','20 格選 3 格，機率要怎麼算？',
 p('取一個剛好能算的例子：20 格中選 3 格，正好是 15%。在很多句的平均下，走清零、替換、保持原樣的選中格數分別是 3×0.8=2.4、3×0.1=0.3、3×0.1=0.3。單一句的分支仍是三格一起走。')+
 table(['事件','機率'],[['指定一格入選','3/20=0.15'],['指定兩格都入選','(3/20)×(2/19)=3/190'],['已知兩格入選，兩格都清零','0.8'],['若改為各位置獨立抽分支，兩格都清零','0.8²=0.64']])+
 p('因此，寫模擬程式時，dice 放在 utterance 迴圈裡或 frame 迴圈裡，會產生不同的聯合分布。J01 把三種完整輸入矩陣和這些機率一起列出，改參數時可以直接看差別。'),[2,3],320,['J01'])
 add('dynamic-mask-on-each-visit','同一句再來一次，缺口可以換位置',
 p('Dynamic masking 會在每次把句子送進模型時重新抽位置。同一句錄音，這次可能補 C，下次可能補 F。相較於預先固定一份遮罩資料，模型能在不同缺口配置下練習利用上下文。')+
 p('論文使用 masked acoustic modeling 目標。作者也試過額外的句子預測任務，文中說初步結果沒有幫助，因此採用單一目標。'),[3],320)
 add('eighty-mel-plus-delta','160 維從哪裡來？80 維 Mel 加 80 維一階差分',
 p('原片的頻譜圖把每一格分成上下兩部分：80 維 Mel 特徵，以及對時間變化較敏感的一階差分，合計 160 維。橫軸是影格，縱軸是 feature channel，右邊色條顯示數值大小。')+
 frame(340,'下半與上半合起來共有 160 個 channel；黃框指出整列特徵被設為零的時間格。')+
 p('舊官方 audio.py 也設定 num_mels=80、delta=True、delta_delta=False，並在特徵抽取後逐 channel 做均值與標準差正規化。要重建的是這份特徵表示，所以圖上的零值是特徵座標中的零。'),[4],340,(),['utility/audio.py'])
 add('read-four-spectrogram-panels','Real、Pred、Repr、Masked Frames 要分別看什麼？',
 p('由下往上看最容易理解：Masked Frames 是受破壞輸入；Repr 是 encoder 產生的表示；Pred 是 prediction head 重建的頻譜；Real 是原始答案。Pred 和 Real 的紋理相近，顯示模型能利用表示補出聲學結構。')+
 frame(360,'四張圖的角色不同：被破壞的頻譜、內部表示、重建頻譜、原始頻譜。')+
 p('Repr 的縱軸是 hidden coordinates。下游任務接的是這一層；它好不好用，接著由分類實驗檢查。重建圖在這裡幫你確認訓練訊號從哪裡來，後面三種任務再展示表示裡保留了哪些資訊。'),[2,3],360)
 add('long-and-locally-smooth','語音很長，而且鄰近影格常常很像',
 p('如果只挖掉很窄的一格，附近幾格可能就足以把它猜回來。講者希望模型多利用較大範圍的結構，因此增加連續遮罩。另一方面，聲學序列的時間格很多，attention 的分數矩陣也會快速變大，所以先用堆疊縮短時間軸。')+
 p('這兩個設計分別處理兩個具體問題：堆疊降低序列長度，連續遮罩擴大必須補回的缺口。原圖先畫出短缺口，再逐步接上這兩種操作。'),[2,3],400)
 add('stack-three-consecutive-frames','把三格堆成一格，數值的順序仍保留',
 p('R=3 時，把連續三個 d 維影格接成一個 3d 維向量。九格變三格；每個新時間格保有原來三格的數值，只是時間軸變短、特徵軸變寬。')+
 frame(420,'九個彩色影格按時間順序三個一組堆疊；新序列有三格，每格寬度變三倍。')+
 math(r'(T,d)\longrightarrow(\lfloor T/R\rfloor,Rd)')+
 p('J01 的預設資料有 11 格、每格 2 維。R=3 後保留前 9 格，變成 3×6；最後 2 格另列出來。這與舊 down_sample_frames 對不足一組的尾端採取截斷的做法一致。'),[2],420,['J01'],['utility/mam.py'])
 add('mask-a-contiguous-span','連續遮罩把一小段一起蓋住',
 p('原圖用 C=3 示範：連續三個位置變灰，再把它們與 R=3 的堆疊配合。模型要從缺口外的聲學線索重建這段內容。')+
 frame(440,'右側三個連續灰格，在圖中正好對齊同一組堆疊。')+
 p('實作時要把 C 的單位寫清楚。論文圖先畫原始影格遮罩，再畫 downsample；舊程式先堆疊，再以堆疊後的索引處理遮罩。原始碼隨附的 Large 設定使用 R=3、mask_consecutive=1，這一個堆疊位置正好含三個原始影格。講義後面的索引例會把這兩種座標一起列出。'),[2,3],440,['J01'],['utility/mam.py','config/mockingjay_libri.yaml'])
 add('projection-and-position','先投影到 hidden 維度，再放進位置資訊',
 p('堆疊後的聲學維度與 Transformer 的 hidden 維度不同，所以先做線性投影。位置編碼告訴 attention：這些數值位在句子的哪一格。論文使用固定的 sin/cos 位置編碼，讓不同長度的語音都能依相同規則取得位置向量。')+
 math(r'\begin{aligned}e_t&=x_tW_{\rm in}+b_{\rm in}\\h_t^{(0)}&=\operatorname{LN}(e_t+PE_t)\end{aligned}')+
 p('舊程式接著做 dropout。若照原設定 H=768，無論 Base 的輸入寬 160 或 Large 堆疊後的寬 480，投影後都進入 768 維的 encoder。這也讓 residual 的兩條路能相加。'),[2,3],460,(),['mockingjay/model.py'])
 add('bidirectional-attention-in-four-rows','四格 attention，直接看左右兩邊如何提供線索',
 p('把每格表示乘成 Q、K、V。某格的 query 與所有 key 算相似度，再經 softmax 得到一列權重，最後把各格的 value 加權平均。Mockingjay 允許同一句中左右兩邊的有效影格互相注意。')+
 math(r'\begin{aligned}S&=QK^\top/\sqrt{d_k}\\A&=\operatorname{softmax}_{\rm row}(S)\\C&=AV\end{aligned}')+
 p('J02 用四格、每格兩維的例子，把 16 個分數與 16 個權重全部列出，再做一個只准看左側的 causal control。兩支路從同一組參數出發：預設雙向 loss 為 1.035078970，causal 為 1.083943811。比較時可以追到每一列到底增加了哪個可見位置。')+
 frame(260,'原片把整句上下文連到每格表示，再重建受破壞位置；J02 將這條資訊流縮成可逐項計算的四格例子。'),[2],260,['J02'])
 add('gradient-through-query-key-value','被遮住的一格，梯度會走回 Q、K、V 三條路',
 p('預測減去答案後，L1 在非零誤差處給出正負號梯度。它先穿過重建 head，再經 attention 的 value 加權與 softmax 分數，分別回到 V、Q、K。這就是未計分的上下文格也會參與訓練的原因。')+
 math(r'\begin{aligned}g_V&=A^\top g_C\\g_A&=g_CV^\top\\g_{S,ij}&=A_{ij}(g_{A,ij}-\sum_kA_{ik}g_{A,ik})\end{aligned}')+
 p('J02 列出全部 22 個參數的梯度、更新前後值，以及輸入側與答案側的導數。用 η=0.05 更新一次後，雙向 loss 從 1.035078970 變成 0.981439584。小例子保留一個 residual 與單頭 attention，讓這三條回傳路徑能完整印在表格裡。'),[2],260,['J02'])
 add('padding-mask-and-zero-frame','補齊長度的 padding，與挖掉內容的零格',
 p('一批錄音長度不同時，要用 padding 把矩陣補到共同長度。這些補出來的位置在 attention mask 中排除；原句裡被清零的聲學格仍是有效時間位置，會得到自己的表示並接受重建。')+
 p('舊程式分開傳入 spec_masked、mask_label、attn_mask：前者是受破壞輸入，第二個決定 loss 算哪些座標，第三個指出實際句長。檢查模型時，沿著這三個陣列走一次，就能看清楚每種 mask 的作用。'),[2,3],440,(),['utility/mam.py','mockingjay/model.py'])
 add('encoder-block-and-reconstruction-head','一個 encoder block 裡有哪些步驟？',
 p('原圖從下往上依序是 multi-head attention、Add & Norm、feed-forward、Add & Norm。兩個子層都保留 residual，並在相加後做 LayerNorm。原設定的 hidden 寬度是 768，FFN 中間寬度 3072，12 個 attention heads 各分到 64 維。')+
 frame(460,'原片把 768、3072、12 heads 對回 block 中的各個位置，並列出 Base/Large 層數與訓練步數。')+
 p('預訓練最後接兩層 feed-forward 的 reconstruction head，中間有 activation 與 LayerNorm。它將 encoder 表示轉回所需的聲學目標維度。當你要抽特徵給下游任務時，取 encoder 的 hidden states；重建 head 已完成提供預訓練訊號的工作。')+
 paper(2,'論文 Figure 2 補上原片簡圖未畫出的 projection、sinusoidal position encoding、downsample 與 prediction head。'),[2,3],460)
 return s
