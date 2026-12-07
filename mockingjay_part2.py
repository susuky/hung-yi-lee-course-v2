from mockingjay_common import *
def build():
 s=[]
 d=json.loads((ROOT/'assets/labs/conference_asr_separation_2020/mockingjay/results-default.json').read_text())
 src=json.loads((ROOT/f'sources/notes/{P}-mockingjay-original-tables.json').read_text())
 def add(*a,**k):s.append(section(*a,**k))
 add('base-and-large-change-four-settings','Base 與 Large 一次改了哪些設定？',
 p('原片先用 3 層與 12 層介紹兩個模型，論文 Table 1 還列出另外三項差異：重建目標、downsample factor 與連續遮罩長度。讀比較結果時，把整組設定放在一起看，才知道是哪一種模型在被評估。')+
 table(['設定','Base','Large'],[['輸入','Mel','Mel'],['重建目標','Mel','Linear spectrogram'],['encoder 層數',3,12],['R factor',1,3],['C number（原表）',7,3],['參數量（原文）','21.4M','85.4M'],['共同 hidden／FFN／heads','768／3072／12','768／3072／12']])+
 paper(3,'原論文 Table 1 同時列出 Target、L、R、C 與參數量，下面接著說明預訓練與微調設定。')+
 p('兩者吃進去的都是 Mel 特徵。Large 的重建目標改為 linear-scale spectrogram；目標維度由 prediction head 接回。深度增加之外，模型也在較短的時間序列上處理不同的重建任務。'),[3],460,['J05'])
 add('count-parameters-and-attention-work','參數約四倍，矩陣乘法量為什麼只多一些？',
 p('用 900 個輸入影格算一次。Base 保留 900 格；Large 的 R=3 把它縮成 300 格。單頭 attention score 由 900²=810,000 格變成 300²=90,000 格，正好是九分之一。')+
 table(['項目','Base','Large'],[['token 數',900,300],['每頭 score 格數',810000,90000],['encoder 參數（逐項計數）',21388800,85425408],['encoder 各層矩陣 MAC',22842777600,27139276800]])+
 p('J05 將 Q/K/V、attention output、FFN、LayerNorm、輸入投影的參數逐項相加。以這組長度，只計矩陣乘法的 MAC，Large 約是 Base 的 1.18809 倍；層數變多帶來的計算，一部分被較短的時間軸抵消。這個 MAC 表的計數範圍是 encoder 各層，bias、softmax、LayerNorm 與 activation 另列在方法說明中。')+
 math(r'\begin{aligned}P_{\rm layer}&=4H^2+2HF\\&\quad+9H+F\\{\rm MAC}_{\rm layer}&=4nH^2+2n^2H\\&\quad+2nHF\end{aligned}'),[3],460,['J05'],['mockingjay/model.py'])
 add('five-hundred-thousand-pretrain-steps','500k 步預訓練，前 35k 步暖身',
 p('預訓練資料是 LibriSpeech train-clean-360。論文用 Adam，總共 500,000 次更新，前 7% 的步數升到最高 learning rate 4×10⁻⁴，之後線性下降；dropout 設為 0.1。原文的 batch size 是 6，使用一張 1080Ti。')+
 p('500,000×7%=35,000，所以暖身區間是前 35,000 步。J05 用一條連續分段直線把這個時程寫成可重算例子：17,500 步為 0.0002、35,000 步為 0.0004、500,000 步降到 0。')+
 table(['step','本例 learning rate'],[[x['step'],x['learning_rate']] for x in d['J05']['schedule']])+
 p('下游微調在原文改用 learning rate 4×10⁻³，訓練 2 epochs，作者估計約 50k steps。「2」記的是這個下游訓練設定；預訓練早已完成 500k 步。'),[3],460,['J05'])
 add('freeze-the-encoder','接法一：凍結 encoder，只教新的分類器',
 p('拿掉重建 head，把 encoder 的最後一層表示餵給下游分類器。這個接法固定 encoder 參數，標籤只用來更新新分類器。你可以先算好表示，後面專心看分類器如何把它們分開。')+
 frame(520,'原片在 Mockingjay 外畫出 Frozen 區域，分類器則用少量配對標籤訓練。')+
 p('這裡的配對標籤依任務不同而改變：音素任務每格有一個類別，說話者與情感任務則是一段語音對應一個類別。表示的來源相同，分類器的讀取方式不同。'),[3,4],520,['J04'])
 add('weighted-sum-of-all-layers','接法二：讓下游任務選擇要看哪些層',
 p('最後一層不是唯一入口。原片再打開 encoder 的內部，把所有層在同一個時間位置的表示混合起來。示意圖的 Layer 1、2、3 權重分別是 0.5、0.2、0.3；實際權重由下游標籤學習。')+
 math(r'm_t=\sum_{\ell=1}^{L}\alpha_\ell h_t^{(\ell)}')+
 frame(560,'encoder 仍凍結；下游分類器與跨層混合權重可以訓練。圖上三層權重為 0.5、0.2、0.3。')+
 p('這個做法讓任務自己調整各層的貢獻。論文將它與 ELMo 的多層表示混合連在一起；實驗中的 Large-WS 就使用 Large 的所有 encoder layers。'),[3],560,['J03'])
 add('raw-and-normalized-layer-weights','權重直接學，或先過 softmax，更新會不同',
 p('論文說的是 learnable weighted sum。舊官方程式把兩種選項都留了下來：weighted_sum 直接使用可訓練係數；weighted_sum_norm 先把係數送進 softmax，使混合權重總和為 1。')+
 p('J03 讓兩支路從同一組混合比例 (0.5, 0.2, 0.3) 開始。直接係數使用這三個數；softmax 支路使用它們的自然對數當初值。第一個 forward 因此完全相同，loss 都是 0.766078907。')+
 table(['支路','一次更新後的混合權重','更新後 loss'],[[k,', '.join(fmt(x) for x in v['after']['weights']),v['after']['loss']] for k,v in d['J03'].items()])+
 p('同一個初始表示、同一個 loss，也會因參數化不同而走向不同的下一步。若要重算某一種 WS，就把用哪個分支與其初值一起寫出來。'),[3],560,['J03'],['downstream/model.py'])
 add('differentiate-the-layer-mixture','一個權重該加多少，取決於它那層提供的方向',
 p('令 gₜ 是 loss 對混合表示 mₜ 的梯度。第 ℓ 層的直接權重梯度，就是把各時間位置的 gₜ 與 hₜ⁽ℓ⁾ 做內積後加總。若採 softmax，還要乘上 softmax 的 Jacobian。')+
 math(r'\begin{aligned}u_\ell&=\sum_t g_t^\top h_t^{(\ell)}\\g_{a_\ell}&=\alpha_\ell(u_\ell-\sum_r\alpha_ru_r)\end{aligned}')+
 p('J03 把每一層、每個時間格的表示列出，接二分類 head，再完整算出混合權重與 head 的梯度。encoder 凍結時，它的 hidden 值固定；混合方式仍可因下游標籤而改變。'),[3],560,['J03'])
 add('fine-tune-both-encoder-and-head','接法三：把 encoder 一起調整',
 p('Fine-tuning 用預訓練參數初始化 encoder，再接上隨機初始化的下游分類器。分類 loss 的梯度一路傳回 encoder，所以語音表示本身也會朝這個任務調整。原片以 Not Frozen 標出這個差別。')+
 frame(600,'預訓練 encoder 的參數被搬到新任務，之後 encoder 與 classifier 一起更新。')+
 p('原文的 Base-FT2 微調 Base 兩個 epochs；Base-FT500 再檢查延長到 500k steps 的效果。Large 在這份研究中用於抽表示與 WS，原文沒有安排 Large fine-tuning 那一列。'),[3],600,['J04'])
 add('a-small-pretraining-run','先用小網路看一次「無標籤預訓練」',
 p('J04 把 encoder 縮成兩個 hidden units 的 tanh 層，方便把每個參數都印出來。給定四列上下文向量 X，先用 encoder 產生 h，再用重建 head 預測目標特徵；預設只在第 0、2 列計 L1。全部輸入與目標都列在詳解題首。')+
 math(r'\begin{aligned}h&=\tanh(XW+b)\\\hat Y&=hD+c\end{aligned}')+
 table(['預訓練更新','更新前 loss','更新後 loss'],[[x['step']+1,x['forward_backward']['loss'],x['after_loss']] for x in d['J04']['pretrain']])+
 p('四次更新把重建 loss 從 0.298471857 降到 0.177151556。接下來保留 encoder 的 W、b，把重建 head 換成分類 head。這個交接點正是大模型預訓練與下游任務之間的對應。'),[2,3],600,['J04'])
 add('three-downstream-training-traces','相同標籤、相同 head，並排看三條更新軌跡',
 p('接上二分類 head 後，J04 同時跑三條路：預訓練 encoder 凍結、預訓練 encoder 微調，以及直接從預訓練前的 encoder 初值訓練。三條路使用相同標籤、相同新 head 初值、相同 learning rate 與更新次數。')+
 table(['支路','六步後 BCE','六步後 accuracy'],[[k,v['final']['loss'],v['final']['accuracy']] for k,v in d['J04']['downstream'].items()])+
 p('這組很小的預設資料中，從原初值開始的支路得到較高的最終 accuracy；微調與凍結之間，微調的 BCE 稍低。改參數版則三條路都達到 accuracy=1，而微調的 BCE 最低。比較時同時讀機率、loss 與分類門檻，才看得見更新實際改了什麼。')+
 p('每一次更新都列出所有 activation、梯度與參數。凍結支路另列 applied_gradients：encoder 的數學梯度可算出，但實際更新量設為零。'),[3],600,['J04'])
 add('compare-representations-with-the-same-task-head','實驗先固定下游模型，再換表示',
 p('作者為每一種下游任務固定模型架構與超參數，再更換 Mel、APC 或 Mockingjay 表示。APC 使用作者原始實作與建議設定，hidden size 擴為 768，與這裡的表示寬度對齊。')+
 p('三個任務分別問：逐格能不能辨認音素、整句能不能辨認說話者、換到另一個資料集能不能讀出情感。後面完整列出原片三欄表與論文兩欄表，方便看每個模型到底在哪個任務勝出。'),[3,4],620)
 add('seventy-two-phone-classes','音素分類：每一格對一個 72 類標籤',
 p('音素任務使用 LibriSpeech train-clean-360 訓練，在 test-clean 測試。作者先用 Montreal Forced Aligner 取得逐影格的音素對齊，共 72 個可能類別。圖中的 0、0、0、3、3、8、8 是逐格分類結果的示意。')+
 frame(640,'原片明列 72 classes，並把特徵序列接到逐影格 feed-forward classifier。')+
 p('論文把這個分類器稱為 linear phone classifier，影片畫成 feed-forward classifier。舊程式的 LinearClassifier 類別實際包含兩個隱藏線性層與 ReLU，再接輸出層；要依舊程式重建時，可直接沿該 forward 讀取。這裡的論文結果依原研究的實驗描述保留。'),[4],640,(),['downstream/model.py'])
 add('sixty-three-speakers','說話者辨識：一段語音對一個類別',
 p('這個任務使用選定的 LibriSpeech 100 小時子集，共 63 位說話者。作者以 9:1 隨機分成 train/test，接一層 RNN classifier，把整段的表示讀成一個說話者類別。')+
 p('此處比較的是 speaker classification accuracy。從原表看，Mel 為 70.06%，Base 為 94.54%，Base-FT2 為 98.05%。標籤是誰在說話，所以需要的是能保留說話者線索、又方便分類器讀取的表示。'),[4],660)
 add('mosei-sentiment-transfer','情感分類：從有聲書轉到 MOSEI',
 p('encoder 在 LibriSpeech 上預訓練，情感任務改到 MOSEI，使用二分類標籤與一層 RNN classifier。原片在同一頁把 72 類 phone、63 類 speaker、2 類 sentiment 的粒度放在一起。')+
 frame(660,'原片明列 MOSEI 與二分類設定；逐影格的 phone 與整句的 speaker/sentiment 使用不同讀取方式。')+
 p('這個實驗特別關心換資料集後，表示是否仍有用。Large-WS 的情感 accuracy 為 71.05%，高於此表中的其他方法；它使用凍結 encoder 的跨層混合表示。'),[4],660)
 add('all-six-methods-three-tasks','把原片六列、三欄結果完整攤開',
 p('原片先顯示 Mel、Base、Large，再加入 Large-WS、Base-FT2 與 APC。下面保留原片顯示的一位小數，數值單位皆為 accuracy%。')+
 table(['方法','Phone','Speaker','Sentiment'],[[k]+[f'{x:.1f}' for x in v] for k,v in src['video_table'].items()])+
 frame(720,'原片完整六列結果，紅框讓讀者直接比較 Base 與 Base-FT2。')+
 p('在這張六列比較表的完整標註量結果中，Base 都高於 Mel，Large 又高於 Base。加入另外兩種接法後，Phone 與 Speaker 的最高列是 Base-FT2，Sentiment 的最高列是 Large-WS。'),[4],720,['J06'])
 add('paper-table-two-with-two-decimals','論文 Table 2 保留到小數點後兩位',
 p('論文將 phone 的不同標註量放在 Figure 3，Table 2 則列 speaker 與 sentiment。以下照原表保留兩位小數，讓差值能直接重算。')+
 table(['方法','Speaker accuracy%','Sentiment accuracy%'],[[k]+[f'{x:.2f}' for x in v] for k,v in src['paper_table2'].items()])+
 p('例如 Base-FT2 相對 Mel 的 speaker 提升是 98.05−70.06=27.99 個百分點；Large-WS 的 sentiment 提升是 71.05−64.63=6.42 個百分點。原文概述把它們四捨五入為 28.0 與 6.4。'),[2,4],720,['J06'])
 add('choose-the-representation-for-the-task','結果最好的接法，跟任務一起看',
 p('在這張六列比較表的完整標註 phone 任務，Base-FT2 為 84.3%，高於 APC 的 74.1% 與 Large-WS 的 69.9%。Speaker 也是 Base-FT2 最高。Sentiment 則由 Large-WS 的 71.05% 領先。')+
 p('這份表給了很實際的起點：想先固定 encoder，就比較最後一層與 WS；願意更新 encoder，就把 Base-FT2 的流程接起來。之後仍用同一任務的驗證資料，檢查你改過的模型與訓練時程。'),[3,4],720)
 return s
