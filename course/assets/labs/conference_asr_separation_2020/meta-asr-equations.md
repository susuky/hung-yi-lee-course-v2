# MetaASR：六組可重算方程

輸入在 `meta_asr/inputs-default.json` 與 `inputs-custom.json`；完整輸出在同目錄的 `results-default.json` 與 `results-custom.json`。程式 `meta_asr.py` 只依賴 NumPy。向量都採直欄梯度，矩陣下標從 0 起算。

## M01：CTC 的所有路徑，以及 CER

每一列 logits 經 softmax 得 (p_{t,k})。符號 0 是 blank，1 是 A，2 是 B。列舉每一條長度 T 的路徑，機率為各時間格機率的乘積。Collapse 先合併相鄰重複，再刪除 blank；例如 A–blank–A 會留下 AA。

把 collapse 等於指定 target 的路徑機率相加，得到 P。條件 occupancy γ[t,k] 為「命中 target 且時間 t 選 k」的機率總和除以 P。CTC NLL = −ln P，對每格 logits 的梯度是 p−γ。列出全部 27／81 條路徑、每個因子、collapse、是否命中、條件機率及全部 occupancy／梯度。

CER 用 Levenshtein 編輯距離，代換、刪除、插入成本都為 1。回溯同分時依序選 diagonal（match/substitute）、delete、insert。每句分母是 reference 字元數；corpus CER = 所有錯誤數相加／所有 reference 字元數相加。另列逐句 CER 的簡單平均，讓兩種加權可以比較。Unicode 字元直接逐字算。

## M02：兩個二維任務的 MAML、FOMAML、MultiASR

第 k 個任務有 support 中心 a、query 中心 b、正定矩陣 Ht/Hq。

Ltr(θ)=1/2(θ−a)ᵀHt(θ−a)，Lq(θ′)=1/2(θ′−b)ᵀHq(θ′−b)。

一步適應 θ′=θ−αHt(θ−a)，J=I−αHt。

完整 MAML 梯度為 JᵀHq(θ′−b)；FOMAML 用 Hq(θ′−b)；MultiASR 用 Ht(θ−a)。兩任務取平均後，以外層步長 η 更新共同 θ。輸出每任務 support/query loss、梯度、J、MAML Hessian、三種更新及更新後所有值。

MAML 精確最優點由 Aθ=d 求得：A=mean[JᵀHqJ]，d=mean[JᵀHq(b−αHt a)]。MultiASR 的 A=mean[Ht]，d=mean[Ht a]。兩點都重新計算原始 support loss 與一步適應後 query loss。

## M03：共享 encoder 與各語言輸出頭

共享參數 e=(u0,u1,b)，各語言輸出頭為 (a,c)，合併 v=(u0,u1,b,a,c)。

對輸入 x=(x0,x1)：r=xᵀu+b、h=tanh(r)、z=a h+c、p=sigmoid(z)，L=ln(1+exp z)−y z。每個 support/query 集各兩筆，loss／gradient／Hessian 均取樣本平均。

令 q=(x0,x1,1)，s=1−h²：

- z 對 v 的 Jacobian 是 (a s q0,a s q1,a s q2,h,1)。
- z 的 Hessian：前三乘前三格為 a(−2hs)qqᵀ；前三格與 a 的交叉格為 s q；其他格為 0。
- L 的 gradient 為 (p−y)∇z。
- L 的 Hessian 為 p(1−p)∇z∇zᵀ+(p−y)∇²z。

Inner 同時更新全部五個參數 v′=v−α g_support；J=I−α H_support。Query 在 v′ 評估。

完整初值梯度 g_full=Jᵀg_query。Outer 只拿它前三格更新 encoder；各語言頭不做 outer 更新。本小例每次局部適應都從輸入給定的 head 起算，新 encoder 的 after 評估也沿相同規則。

Encoder 的完整梯度再分兩路：J[:3,:3]ᵀg_query[:3] 與 J[3:,:3]ᵀg_query[3:]。兩路相加必等於 g_full[:3]。FOMAML 直接拿 g_query[:3]。

完整輸出含每筆 r/h/s/z/p/loss、5 格梯度、5×5 Hessian、平均值、五參數 inner 更新、完整 J、兩條 encoder 梯度、兩種 outer 更新，以及各自再適應後的完整結果。這個二分類網路用來展開更新流程，CTC 路徑另在 M01 完整計算。

## M04：每一個預訓練 checkpoint 都真的再適應

沿 M02 的兩個二維任務，分別執行完整 MAML、FOMAML、MultiASR。預設各 6 次更新；custom 各 5 次。每個方法每一步都從自己當前的 θ 計算，沿相同初值與任務比較。

第 0 步以及每次更新後，都複製該 checkpoint 到目標任務。目標 loss 為 1/2(θ−t)ᵀHtarget(θ−t)，沿 target.learning_rate 做指定 adapt_steps 次普通 GD。預設 4 次、custom 5 次。所有 checkpoint 的目標適應都重新從該點出發，彼此不串接。

每個 checkpoint 輸出完整來源任務 episode、實際使用的 outer 梯度、更新後參數，以及目標適應的每一步參數、loss、gradient、Hessian。最終 method 排名依目標最後 loss 四捨五入到 12 位後由小到大，同分依 method 名稱；原始數值保持。

## M05：排除目標語言的 checkpoint 選擇

四種語言、四個預訓練 checkpoint 的 dev/test 錯誤數與 reference 字數全為教學輸入。每次指定一個目標語言，就只用其餘三語言的 dev 結果選 checkpoint。

macro CER = 三個語言各自 CER 的平均；micro CER = 三語言錯誤數總和／reference 字數總和。預設按 macro 選，custom 按 micro 選；選擇分數四捨五入到 12 位，同分保留較早 checkpoint。輸出兩種聚合分數，選到的 checkpoint，再從獨立 test 表取出該目標結果。

另算「只看目標本身 dev 所選的 checkpoint」作表內比較，但它不參與上述選擇。最終四目標 test 分別列 pooled CER 與 macro CER。原論文的 FLP 18／LLP 20 個 fine-tuning epochs 列為設定，這張教學表並未重新訓練 BABEL。

## M06：三份原表的每一格與版本差異

完整保存 2020 原片 FLP、2019 arXiv v1 FLP、v1 LLP：每份各 4 個 random baseline，加 3×4 個 Multi 與 3×4 個 Meta，共 84 個原始 CER。

每格的百分點降低 = reference CER−Meta CER；相對降低百分比 = 100×(reference−Meta)/reference。預設 reference=Multi，custom reference=random。所有方法誰低於誰都另外逐格列出。降低為負數時表示 Meta 較高。

每個目標語言再沿三組來源語言計算各方法均值與 population 標準差（分母 3）。這是三組已報實驗間的分散程度。完整原始表保持各版自己的語言組合：原片含 Telugu（Te），v1 含 Guarani（Gn）。

原始來源：影片 goav0eXKPwg 的 10:20–13:30；arXiv 1910.12094v1 第 2–4 頁。保存的 PDF 在 `../../../sources/papers/20261123-conference-asr-separation-full-meta-asr-icassp2020.pdf`。
