# GAN HW6：數值與實作交叉覆核

Reviewer: math_lessons  
Decision: PASS  
Reviewed draft: .qa/gan-workshop-draft.json  
Draft SHA-256: d57649061bb6092932cd3a87d2255b51c3b64237d6b62f012ba9359436f58b15

## 實際讀取範圍

- experiments/gan_workshop.py 全文，read_file 共 435 行；SHA 1a4dfaee4faeb871396b0c3337d29e7312671b7f58e185efcb9ddff3605446fe。
- experiments/output/gan-workshop/checks.json 完整解析，所有語義群組逐組讀取；SHA e8f5f0212a078216e39e033090d1d161899be7cccfc05a18b7e7ef367f293ea3。
- training 的 720 筆保存紀錄全部進入獨立檢查：更新索引、有限數值、終點對照、clip 範圍、clip 與 GP 的目標式、GP 平方平均的 Jensen 關係。
- 正文第 5–21、23–30 節及全部 12 題。這些段落包含模型形狀、初始化、BCE、梯度／BN、更新頻率、clip／GP／SN、實訓設定、曲線、像素診斷、FID／AFD、封裝與續訓。
- 原始 Notebook sources/code/ml2021-hw06.ipynb 的 cell 19 類別，cell 21–24 的設定與訓練迴圈。
- 原論文 sources/papers/wgan-gp-1704.00028v3-text.json 第 4–5 頁：Algorithm 1 的參數與順序、插值取樣、critic BatchNorm 條件。
- 實際打開 assets/experiments/gan-workshop/training-curves.webp 與 gaussian-moment-example.webp。曲線的目標、raw scores、GP 梯度長度及點集合／moments 圖說都對上。

## 獨立核算

獨立程式 .qa/math-gan-workshop-independent-review.py，SHA a52c83e31f9aefe5eeaa118e9d9f952410890372a4773424e1953e7bc3ba6ba7。

結果 .qa/math-gan-workshop-independent-review-20261110.json，SHA 8b53ec967c40a836000090a96ccd27e01387b4c0ab7ea8faf0f02b9879431347。87 項檢查全部通過。程序 2df95117032b4ee083616864739a9e91，exit 0，cursor 1262 全部讀完。

### 形狀、loss 與梯度

以層尺寸獨立列出參數公式：G 為 1050d²＋13145d＋3；原 BN 版 D 為 1050d²＋246d＋1，無 BN 版 D 為 1050d²＋218d＋1。代入 d=64／8，分別得到 5,142,083／172,363 與 4,316,545／68,945，與結果相符。轉置卷積輸出式逐層得到 4→8→16→32→64。

原 D 目標是兩組 mean BCE 再平均，B=2 時單個 logit 的導數分母是 4。獨立以 log1p／sigmoid 計算得到 D loss 0.7200948492805976、G loss 1.2200948492805979；五個 logit 的 minimax／non-saturating loss 與導數全相符。

原碼 steps 從 0 起算，D 更新後檢查餘數，因此 n_critic=5 對應已完成 D 次數 1、6、11、16。正文與題解正確區分完成五次再更新的 5、10、15、20。

### BN、GP 與 SN

逐步核對原碼的 forward 次數：D 階段 G 的 BN 計數加 1、D 加 2；接 G 階段後為 G 加 2、D 加 3。只凍結 D 參數時，G 梯度向量維持相同；切 eval 改用 running statistics，結果中的 loss、梯度與計數也隨之改變。

以一般 BN Jacobian 的閉式，獨立代入 [0,1,3]、母體變異數與 ε=10⁻⁵，重算全部 3×3 元素；對角線與每欄總和都吻合。grad_outputs=ones 加總各分數對輸入的偏導，跨樣本項因此進入 GP。

線性 critic 權重 (3,4)：norm=5、GP=16、λGP=160，權重梯度 20(5−1)(3,4)/5=(48,64)。create_graph 的說明與實際參數微分一致。

完整卷積矩陣 [[1,1,0],[0,1,1]]／√2 的 KKᵀ 特徵值為 1.5、0.5；最大奇異值 √1.5，單位輸入 (1,2,1)／√6 達到這個倍率。攤平 kernel 的 norm=1 與完整空間運算的數字均正確。

### 三組保存的訓練結果

720 筆紀錄為 3 組各 240 列，每列含一次 D 與一次 G 更新；各組共 240 次 D、240 次 G。逐列目標式、更新索引和有限值全部通過。

Clipping 每列的參數絕對值上界符合 0.01，loss 等於假圖平均減真圖平均。GP 每列都符合「假圖平均−真圖平均＋10×逐樣本 penalty」，也滿足平均平方至少等於平均值偏離 1 的平方。

本文已寫清 D 分數在本次 D 更新前計算，G loss 在 D 更新後使用另一批噪聲。BCE 第 160 步 G loss 0.1207008、GP 首步約 0.00142 與末步 1.1922047 均對上保存紀錄。三組使用同初始權重／資料索引／noise，但 optimizer 隨配方改變；64 張觀察圖用於固定終點診斷。

### 保存 Adam state 與 RNG 的獨立一步

直接讀取 resume-probe.pt 的 G／D 權重、14／10 組 Adam moments、step=240 與 Torch RNG。從這些保存張量出發，另寫 Adam recurrence，重新計算第 241 步；沒有呼叫作者的 train_step 或 optimizer.step。

恢復 moments 時，D loss=0.4400486350059509、G loss=1.221818208694458。把 moments 歸零、t 回到 1 時，同一批資料與 noise 得到 G loss=0.21966314315795898。兩個版本的 state 最大差分別為 G=0.0011147763580083847、D=0.0004399772733449936，精確重現報告值。索引、兩批 noise 與 alpha 的雜湊也相同。

這個步驟核對保存 state 對下一次更新的影響。三組各 240 次的主訓練沿用作者保存結果。

### 生成輸出與打包

實際開啟 images.tgz，大小 1,387,799 bytes，成員恰為根目錄 1.jpg 至 1000.jpg、全部 regular files。逐一解碼 1,000 個成員，皆為 RGB、64×64。

一維 moments 例子的平均、樣本變異數 4/3 與距離 0、AFD 143/1000=0.143 都以獨立算術核對。圖表與正文清楚標出像素診斷、教學 moments 例子和實際評估流程所對應的量。

## 結論

上述數學、程式行為、保存數字、指定正文及題解全部通過，無待修項目。
