# HW8 Seq2seq 2020：獨立來源互審

狀態：**passed（來源範圍）**。互審者：/root/resume_transfer_peer_rl18。

## 完整閱讀與原圖

已完整讀 27 頁官方 PDF、27 張 PPT（實質備註 0）、33 段全片 ASR、原 Colab 全 60 格（26 程式格）及留下的輸出、報告模板、三支前處理程式。Luong ACL 2015 全 10 頁與 Sennrich ACL 2016 全 11 頁（含參考資料）也已逐頁讀完。

共親看 24 張來源原圖：8 張官方頁、11 張論文頁、4 張原 Notebook 圖片與 888 秒原片。完整路徑、頁碼與程式格定位列在同名 JSON。這份記錄先固定來源；作者新實驗、Notebook 與正式講義另接互審。

## 最直接影響教學的程式細節

- 原輸入補到 50 個位置，推論使用 range(1,input_len)，實際走 **49 次 decoder**。模型迴圈一路跑完；轉成句子時才在 EOS 截斷。
- 每個時間點只抽一次 teacher-forcing 決定，整批共用；原程式固定 ratio=1。top1 是 argmax。
- 三層 Linear 之間沒有 activation，等價為一層 affine：W₃W₂W₁ 與偏移 W₃W₂b₁+W₃b₂+b₃。Attention 留為作業 TODO，預設關閉。
- 訓練 CE 對非 PAD token 取平均。原測試 batch=1，總結是各句 token 平均 loss 再平均；BLEU 是各句 BLEU-1 再平均。測試 loss 沿自己解出的歷史，目標仍按參考句位置對齊。
- 原碼每 300 步存檔，未實作最佳驗證停點選擇。測試函式另建 Config，load_model 預設 False；作業說明要求學生自己改成載入訓練權重。
- 原 test_output.txt 寫來源／預測／答案三元組；正式提交規格要每行一個預測句。

原 Colab 只保留資料下載／列檔輸出，execution_count 為 null。以上是完整程式閱讀結果；沒有把歷史檔宣稱為已完整執行。

## 前處理與資料範圍

原腳本先在整份語料上學英文 5,000 次 BPE merge，並建立頻率至少 3 的兩份字典，再過濾、去重、切成 18,000／500／其餘。英文先做 NLTK tokenization 和小寫，中文先 jieba 再逐 token 轉繁體。任一語言有至少 3 個 UNK 的配對會被排除。

去重使用 list(set(sentences))，接著才設 seed2020 並 shuffle；要沿用原作業實際切分，直接讀已發布的 split 檔。僅重設亂數種子，set 迭代順序仍可能不同。

## Attention 的原圖與原式

官方第 9 頁的圖來自 Luong：當前 hₜ 形成 alignment，再得到 context 與 tilde hₜ。作者新實作若用前一時刻 hidden 先算 context 再送進 GRU，應直接稱為採用的 Bahdanau 路徑。官方第 23 頁允許不同插入位置。

Luong PDF 第 3 頁 Eq.8 的 concat **實際印成 Wₐ[hₜ;hₛ]**，沒有 tanh 或 v。需要 additive tanh/v 公式時，引用對應的 Bahdanau 原式。第 4 頁局部高斯因子乘上 alignment 後，印刷式沒有第二次正規化；第 5 頁 input feeding 則是把前一步 tilde h 串入下一步輸入。

表 1 的 14.0→19.0 BLEU 同時包含 attention、input feeding 與 local-p 設定；圖 5 是測試 ln-perplexity。第 8 頁表 4 local-p(dot) 的 18.0→19.6，括號卻印 +1.9，實際相差 1.6；若採用此列，直接列兩端原值與正確差值。

## BPE 原文的結果與條件

Sennrich 第 4 頁 Figure 1 和 Algorithm 1 用不同的小語料；圖示的 low／lowest／newer／wider 與程式的 low×5／lower×2／newest×6／widest×3 應分開。

原文的 merge 不跨單字邊界，詞頻會加權配對次數；新字元或缺少的中間符號仍有具體處理問題。第 6 頁表 1 的兩種 BPE 設定分別有 0 與 32 個未知 token。

德文表 2 最高 BLEU 是 C2-50k 的 25.3；joint BPE 是 24.7，但 CHRF3、rare-word F1 較好。俄文表 3 則由 WDict 22.8 提升到 joint BPE 24.1。文中的八個 ensemble 成員來自兩個獨立 run 各四個 checkpoint 再續訓，依原設定描述即可。

## 作業版本與簡單算例

888 秒原片仍列 bash hw8_test.sh <data directory>；現行官方 PDF 第 19 頁已補 output file。第 23–25 頁要求預測句一行一筆，輸出參數是完整檔名，20 分鐘內完成。資料檔 test 的 2,636 筆與助教約 200 筆評分資料要各按原來源標示。

四道報告題全部必作，權重 20／30／30／20。第 12 頁 BLEU-1 範例的參考句 11 字、候選句 10 字、clipped matches=8，得到 0.8×exp(−0.1)=0.7238699344，與投影片一致。

本輪沒有改作者模型、資料或主文，也沒有重訓。
