# 反偽造防禦：六個可重算例子的完整定義

來源是 ICASSP 2020〈Defense Against Adversarial Attacks on Spoofing Countermeasures of ASV〉，保存的 arXiv v1 共 5 頁。D05 使用原論文 p4 的全部 20 個準確率。D06 的特徵層尺寸取自 p2 Table 1；bias、儲存精度與改參數版全連接寬度都在輸入中明訂。D01–D04 是用來拆解原理的完整小模型。

所有實數陣列以 float64 計算。二分類標籤 0 表示 spoof，1 表示 bona fide。向量是一維座標列；內積 `w @ x` 的各項為 w_i x_i。表格的列、欄索引都從 0 開始。

## 共同二分類模型

z = sum_i w_i x_i + b；p = sigmoid(z) 是類別 1 的機率。

L(x,y) = log(1+exp(z)) − y z，即二元交叉熵；計算時用 logaddexp 保持數值穩定。

e = p−y；∂L/∂x_i = e w_i；∂L/∂w_i = e x_i；∂L/∂b = e。

以 p≥0.5 判為類別 1。計算保留完整浮點值；顯示四捨五入不回寫計算。

## D01：有明確目標類別的 PGD

輸入給完整 x、w、b、target、epsilon、alpha、steps。模型參數在整段攻擊中固定。

以原始 x 記為 x0，初始迭代值也是 x0。第 k 次先算目標交叉熵 L(xk,target) 及 gk=(p−target)w。

候選 u=xk−alpha·sign(gk)，逐格投影為 xnext_i=min(x0_i+epsilon,max(x0_i−epsilon,u_i))。投影箱始終以原始 x0 為中心。回傳每步的完整輸入、梯度、sign、未投影候選、投影結果、delta、最大絕對擾動與前後的機率/loss。

另逐步計算原論文 Algorithm 1 的「加號候選＋loss下降才接受」組合：uplus=clip(xk+alpha sign(gk))；只有 L(uplus,target)<L(xk,target) 才接受。這裡把原演算法 if 行的候選變數明訂為 uplus，讓更新可實際執行。兩設定中加號候選都提高目標 CE，所以這條支路維持原點。這與原片最大化 Diff 時用加號的目標定義對照。

## D02：完整九個 3×3 視窗

輸入是完整 5×5 spectrogram。採 valid 視窗：左上角 (i,j) 遍歷 i,j∈{0,1,2}，輸出為 3×3；不補邊界值。

mean 權重全為 1/9。Gaussian 權重矩陣為 [[1,2,1],[2,4,2],[1,2,1]]/16。median 是九值遞增排序後的第 5 個值，即索引 4。

每一視窗保存九個原值、排序、mean/Gaussian 的九個加權項與三種結果，最後列出三張完整輸出。這裡的 valid 邊界規則是小例的明訂條件。

## D03：把濾波也接進輸入梯度

輸入為 row-major 展平的 3×3 矩陣。濾波是 3×3 mean，邊界採 edge replication：超出範圍的列或欄各自夾回最近邊界。逐項展成 9×9 線性矩陣 S，每一輸出座標列和為 1。

filtered = Sx；z=wᵀSx+b；有效權重 a=Sᵀw。因此 ∂L/∂x = (p−target)Sᵀw = Sᵀ∂L/∂filtered。

回傳九個輸入座標各自收到九個 filtered 座標的梯度貢獻：contribution[i,j]=S[j,i]·g_filtered[j]，沿 j 加總。

base_attack 用原分類器 w,b 找擾動；filter_aware_attack 用完整 S→分類器的 a,b 找擾動。兩者皆採 D01 的目標 CE 下降更新、同 epsilon/alpha/steps，且原始 x0 固定。最後把原輸入、base attack、filter-aware attack 都放進原分類器與濾波後分類器，逐一列出全部值。這組完整管線比較是教學延伸；原論文 p4 的濾波實驗假設攻擊者不知道前置濾波。

## D04：先改輸入，再改四個模型參數

輸入含四筆 3 維特徵 x、真實標籤 y、初始 w(3)+b(1)、內層 PGD 設定、外層步數、混合權重 rho 與 learning_rate。

每一外層步驟固定當前 w,b，對每筆資料以 target=1−y 執行 D01 的 PGD。所得 adversarial_x 在這次外層求梯度時視為固定輸入。

對 clean 與 adversarial 各自以原真實 y 算平均 BCE、每筆四參數梯度及平均梯度。總目標為 (1−rho) mean L(clean,y)+rho mean L(adversarial,y)。總梯度依同權重相加，普通梯度下降更新 w,b；無正則、動量或其他參數。

每步保存內層每筆完整 PGD、兩種資料每筆 loss/gradient、平均與總梯度、全部更新後參數，並在「本步固定的 adversarial_x」上重算更新後目標。下一外層步重新對新模型產生攻擊。最後另外重生一次最終模型的攻擊，列 clean 與 fresh adversarial 全評估；它和前一步的固定批次評估分開保存。

## D05：原表的百分點與相對錯誤率

兩模型×五種輸入條件×對抗訓練前後的 20 個 accuracy_percent，全部來自原論文 p4 Tables 2/3。資料分割沿 p3 的 development set。

error_percent=100−accuracy_percent。

training_change_pp=after−before；training_relative_error_reduction=(after−before)/(100−before)。這個比值以 1 表示 100%；負值表示錯誤率增加。

comparison_reference 為同一模型的一個原表條件。各時點計算 accuracy−reference_accuracy 的百分點差，以及該差除以 reference_error_percent 的相對錯誤率下降。default 參照 adversarial，custom 參照 median。兩版保留相同 20 個原表數值。

## D06：逐層尺寸、參數與 MAC

完整特徵層尺寸按 p2 Table 1 固定。初始輸入 channel=1，每個卷積皆 3×3。對每個 Conv，weights=9·Cin·Cout，biases=Cout（若 include_bias=true），MAC=weights·Hout·Wout。pooling 層不列可訓練參數；此 MAC 計數只計卷積與全連接的乘積累加。

原表 Avgpool 輸出 512×7×7，flatten=25088。FC widths default=[4096,4096,2]，custom=[512,128,2]。每層 weights=Din·Dout，biases=Dout，MAC=Din·Dout。

參數記憶體=總參數×bytes_per_parameter；MiB=bytes/2^20。default 每參數 4 bytes，custom 2 bytes。這是儲存數量計算；數值例本身仍用 float64。額外 BN/optimizer 狀態及 activation 記憶體不在本式的項目中。
