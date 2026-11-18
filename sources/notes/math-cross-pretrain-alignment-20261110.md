# Pre-training / alignment：數值交叉覆核

日期：2026-11-10  
覆核者：math_lessons  
結論：通過，無待修數值項目。

## 實際讀取範圍

- experiments/pretrain_alignment_examples.py：277 行全文，SHA 0212885aaa217984affab9c62799c395222e3749144af4d51c5a20bea4689b32。
- experiments/output/pretrain-alignment/results.json：1,470 行全文，九組語義結果、23 個作者檢查；SHA 0a79ecfa7c56eea1c73260b349222255b0a607d8b085555cabf30c3a1b7bc778。
- 本次覆核數學、程式與數值。原論文表格、完整正文及原片圖像由作者與 root 覆核；此處對來源表格只核算術。
- 沒有重新執行作者程式，也沒有重跑訓練。

## 獨立重算

獨立紀錄：.qa/math-pretrain-alignment-independent-review.json。110 項核對全部通過。使用另一份 JS 推導，包含 logsumexp、幾何級數閉式、AM–GM、分數算術、erf 冪級數及子集合位元枚舉。

### Loss mask

以 logsumexp 重新計算逐位置交叉熵：response-only mean 為 0.7007798774379181，全 token mean 為 0.7303844413184063。response 分母為 4，含三個 answer token 與 EOS。24 個 direct-logit 梯度與存檔值一致，前兩列為零；作者的中心差分最大誤差約 4.05e-11。

程式將這組限定為獨立 logits，未建模 context embedding 圖；正文可沿這個範圍說明直接 loss mask，前文是否收到間接梯度需由實際序列模型的依賴決定。

### Aligned prefix 與自由生成

兩個模型只在第一步把 (0.51, 0.49) 對調，初始 total variation 為 0.02。沿 aligned 模型的 B-prefix 評估 base：第一個 B0 排名 2，其後 19 個 token 在該 prefix 下皆為機率 1，所以 rank-1 比例 19/20。自由 greedy 的兩條序列分別 A0–A19 與 B0–B19，逐位置相同率 0/20。逐項核過 20 個位置與機率。

### EOS 幾何分布

內容長度不含 EOS；固定每步 EOS 機率 p，q=1-p。未設上限的平均是 q/p；20-token 截斷的平均是 q(1-q^20)/p，最後一個 bin 的質量是 q^20。

p=0.02 與 0.2 對應未截斷平均 49、4；截斷平均 16.287209384、3.9538831398；到達 cap 的機率 0.6676079718、0.0115292150。EOS 相對 logit 加 log(12.25)=2.50552593699，會把 0.02 調成 0.2。所有質量與尾和吻合。

### Compute allocation

固定 6ND=600，因此 ND=100。對 L=1+2/sqrt(N)+1/sqrt(D)，代入 D=100/N 後，AM–GM 在 2/sqrt(N)=sqrt(N)/10 時取等號，得到 N=20、D=5，loss=1.8944271909999157。四倍預算下 N=40、D=10。這些 N、D 是作者明定的正規化單位；原程式也保持此範圍。

### Coverage 與效用

0.587×0.618=0.362766 為全體題目中的正確比例；錯誤比例 0.224234，拒答比例 0.413。相對全部回答正確率 0.43 的方案，取正確效用 +1、錯誤成本 c、拒答 0，損益兩平 c=0.1944494253338964。0、0.1、0.5、1 四個成本的兩邊效用都對上。

### Knownness 與抽樣

四組 greedy/sample 向量、長度與分類均正確。160 次 iid 抽樣零成功的三個機率、零成功的一側 95% 上界 0.01854913408 已獨立重算。程式明列 iid 條件，SliCK 的十個不同 prompt contexts 另外交代，沒有把所有 contexts 當作同一成功率的觀察直接推導實驗保證。

### GELU 固定 value

用 erf 冪級數重算 GELU(1)=0.8413447461、GELU(-0.5)=-0.1542687694。固定 value=(2,-1) 後，A 的機率由 0.9258096276 變為 0.3863203011，偏好確實反轉。正倍縮放輸入不改變精確 GELU 的正值區域；例子只討論這個 scalar toy 的符號與偏好。

### 其餘算術

以 32 個 verified 子集合重新枚舉，100-token 預算選出 B1/C1/D1，正好 100 tokens、三種主題。來源數字的 86.9pp、NIFT +0.35/-6.77pp、win-among-decided 0.6206434316、non-loss 0.717，以及 LIMA 750000×15=11250000 均相符。

## 教學條件

正文維持現有的條件標示即可：sampling EOS 的長度推導、同 prefix 的 rank 評估、normalized compute units、拒答效用設定，以及 direct-logit mask。這幾處已在 helper 的 scope 或輸入中明列。
