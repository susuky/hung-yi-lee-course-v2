# CycleGAN：來源閱讀與作者校閱

## 成品與狀態
- 講義：content/lessons/gan-cycle-consistency.json，25節、20題。正文與數值已完成，維持draft供root同行覆核及網站閱讀檢查。
- 原片：wulqhgnDr7E，實際媒體1420.341406秒。
- 18張原幀、1張論文Figure 9原圖、1張四點映射實算圖，共20張圖。所有20個引用路徑存在。
- 沿用video-to-illustrated-lesson及im-human，先讀完整來源，再依教學轉折選圖。

## 全片閱讀
- sources/transcripts/wulqhgnDr7E.zh-TW.json（作者繁中字幕），659則，2.40–1419.96秒。
- 依1–230、231–460、461–659三段全文讀完，沒有使用搜尋命中替代全文。
- 來源影片：sources/video/wulqhgnDr7E.mp4，960×720 H264與AAC。
- 下載紀錄：sources/notes/author-math-gan-wulqhgnDr7E-acquisition.json。
- 投影片sources/pdf/ml2021-gan-v10.pdf與sources/text/ml2021-gan-v10.json的67–83頁全文，並讀48–95頁定位本片邊界。下載PDF與原片畫面頁碼不同，來源以PDF頁次與影片時間分別定位。

## 原幀
以既有scripts/extract_keyframes.py取得19個候選：49、175、270、359、431、560、652、686、729、894、944、963、1018、1038、1078、1155、1218、1254、1405秒。
先看三張contact sheet，再逐張打開19張完整1280×960原幀。
正文採用以上候選除1218秒外的18張；1254秒已完整呈現文字示範四組答案。
- 49、175：unpaired集合與真人／動漫域。
- 270、359、431：分布映射、D_Y的訓練資訊、任意角色輸出。
- 560、652、686：重建回程、資訊丟失與保留眼鏡的課堂示意。
- 729：可逆轉換與語意配對的歧義。
- 894：兩圈共享G/F及兩個D。
- 944、963：同時期三個雙向模型、StarGAN。
- 1018、1038：U-GAT-IT／Selfie2Anime的原片案例。
- 1078、1155、1254：文字轉換、序列重建、實際錯誤。
- 1405：摘要、翻譯、語音的研究方向。
圖片與圖說均放在對應正文旁，已核對畫面與字幕。

## 原論文與作者程式
- sources/papers/cyclegan-1703.10593v7.pdf與-text.json：18頁文字全部讀完（1–4、5–8、9–13、14–18）。
- 第9頁原頁另外渲染並打開，再抽取Figure 9為assets/diagrams/cycle-consistency/identity-paper-figure9.jpg；成品圖也已打開。
- sources/code/cyclegan-cycle_gan_model.py：全文，重點為兩向forward、identity輸入及係數、D命名、detach、G/D更新順序。
- sources/code/cyclegan-networks.py：GANLoss第209–275行、NLayerDiscriminator第518–555行全文。確認MSE、真假標籤、無sigmoid尾層及PatchGAN輸出網格。
- 原論文網址：https://arxiv.org/abs/1703.10593v7
- 作者程式：https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix/blob/master/models/cycle_gan_model.py

## 延伸來源的已讀範圍
以下讀官方arXiv摘要與投稿日期，用於對應原片提及的方法；本文沒有引用未讀的實驗成績。
- StarGAN：https://arxiv.org/abs/1711.09020
- U-GAT-IT：https://arxiv.org/abs/1907.10830
- DualGAN：https://arxiv.org/abs/1704.02510
- DiscoGAN：https://arxiv.org/abs/1703.05192
- 不成對摘要：https://arxiv.org/abs/1810.02851
- 詞彙翻譯：https://arxiv.org/abs/1710.04087
- 句子翻譯：https://arxiv.org/abs/1710.11041
- 音素辨識：https://arxiv.org/abs/1804.00316

## 實算
程式：experiments/cycle_consistency_examples.py。
結果：experiments/output/cycle-consistency/results.json。
環境：PyTorch 2.15.0+cpu、float64，CPU兩執行緒。

已實際執行的結果：
1. 每輪獨立隨機配對Y={8,9,11,12}的平方誤差=(u−10)²+2.5；u為8至12時依序6.5、3.5、2.5、3.5、6.5。
2. X={−2,−1,1,2}與Y={8,9,11,12}等機率，枚舉24種雙射並建反函數，24種兩向cycle與輸出W1都為0；指定加10映射的誤差，順序版0、反序版3。
3. G恆為10、F恆為0，兩向cycle MAE各1.5，總和3；兩向輸出W1各1.5。
4. LSGAN D_Y=0.0625、D_X=0.05；G/F對抗0.5/0.65；cycle 0.1/0.2、identity 0.05/0.08；權重10與5下總loss4.8。
5. G=ax+b、F=cy+d，參數1.2/0.3/0.8/−0.1，x=2、y=3；兩向cycle梯度3.9/1.8/6.3/2.2；lr0.001一次SGD後總cycle由0.12降至0.05716277。X向中間detach後G梯度為0。
6. 三個正確token機率0.7/0.5/0.8，平均NLL=0.4243218919376292；已用math算出並寫入結果，程式對應使用NumPy同式。
映射實算圖assets/diagrams/cycle-consistency/equally-valid-mappings.png已打開檢查。

## 編輯上的關鍵決定
- 開頭用兩個資料夾說明，明確保留domain資訊，沒有把unpaired寫成毫無任何標籤。
- 隨機配對平方誤差例明確指定每輪重新、獨立抽y，避免與固定隨機配對後記憶資料混淆。
- G不遵守輸入語意與完全輸出同一張圖分開用具體例子解釋：任意雙射與constant collapse都有數字。
- identity明確寫G(y)≈y、F(x)≈x；lambda_identity=0.5在cycle=10時實際係數5。
- 論文D_Y對應作者程式D_A，兩個生成器之間算cycle時保留梯度。
- 文字重建NLL及固定R/D後的policy-gradient式是補充教學推導；原片的連續圖片與離散文字差異在正文接清楚。
- Selfie2Anime按原片標示為U-GAT-IT；類比漫畫人物圖以課堂示意說明。
- 片尾文獻各自說明實際方法：詞向量對齊、去雜訊與回譯、聲學聚類到音素，沒有把所有論文改寫成同一套影像CycleGAN。
- 作者校閱已確認25個section id不重複、20題答案索引有效、20個圖片路徑存在。root負責後續同行及網站閱讀檢查。
