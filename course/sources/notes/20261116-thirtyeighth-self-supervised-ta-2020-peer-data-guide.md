# 自監督學習 TA：Windows 恢復實算入口

程式：experiments/self_supervised_ta2020.py  
輸出：experiments/output/self-supervised-ta-2020/  
實際結果：results.json  
版本：windows-recovery-20261116，固定種子 38。

原暫存環境的實驗檔已失去。這次依已記錄的小例規格重建全部機制，兩個小網路另採下列明確的新初始化。正文、圖表請以這次 results.json 和 NPZ 的實際數值更新。

## 檔案與核算範圍

| 檔案 | 內容 |
|---|---|
| mlm.npz | 200 個 token、30 預測位置、24 MASK／3 隨機／3保留；第一個隨機抽回原 token，共26個位置實際改字；CE對30位置平均 |
| xlnet.npz | 原位置順序 [2,4,3,1]、rank [3,0,2,1]；query 嚴格小於、content小於等於；部分預測原位置 [3,1] |
| electra.npz | the cat sat on mat；選0、4，抽回the／car；real標籤 [1,1,1,1,0]；generator兩位置、discriminator五位置，保存sum與mean |
| bart.npz | 十詞原句、mask/delete/infill/句序/旋轉；decoder十一個目標含EOS |
| colorization.npz | 三色中心、T=1/.38/.1、prior混合反比權重；像素權重由soft target最大bin選出 |
| reconstruction.npz | 4×4中央四像素遮罩、誤差 [.1,−.2,.3,−.4]；missing-only MSE .075，外區梯度0 |
| jigsaw.npz | 225/75/64裁圖、九個offset、十二條實際gap、144個offset配對的期望11；兩個三排列集合的Hamming sum/min差異 |
| cpc.npz | 四候選雙線性前向、所有解析梯度、六個W座標差分；有限p(c),p(z|c)完整枚舉N=2/3/4/6 |
| simclr.npz | 6×3原向量，三組配對；全六anchor NT-Xent、正規化Jacobian、全部18座標差分、溫度/縮放、120°可達配置 |
| toy-data.npz | 三個6×6基底、六個固定view、原類別ID、兩種完整初始化、四種旋轉示例 |
| toy-random.npz | 新固定隨機初始化的300次SGD及301個完整狀態 |
| toy-collapsed.npz | 新固定相同輸出初始化的300次SGD及301個完整狀態 |

## 332參數小網路

採row-vector convention，X是6×36。

\[
H=\tanh(XW_1+b_1),\quad Z=HW_2+b_2,\quad U_i=Z_i/\|Z_i\|_2.
\]

W1為36×8、b1為8、W2為8×4、b2為4；共332個參數。flatten順序為W1、b1、W2、b2，NumPy C order。所有計算float64；單執行緒BLAS。

random使用numpy.default_rng(38)：先抽W1~N(0,.15²)，接著W2~N(0,.2²)，b1=0、b2=[.01,.02,.03,.04]。collapsed共享相同W2和bias，把W1設成精確0，因此初始六個raw輸出完全相同。view的種子為338，兩路共用同一批固定資料。

三組positive為0↔1、2↔3、4↔5。每個anchor分母排除自己，含一個positive與四個negative；六個anchor loss取平均，temperature=.5。projection層無tanh。SGD固定learning_rate=.08，無momentum、無weight decay、無裁剪或梯度閾值。

weights與gradients形狀301×332。第t列是更新前狀態與該狀態的解析梯度；t=0..299滿足：
\[
\theta_{t+1}=\theta_t-.08g_t.
\]
最後第300列保留final gradient，沒有第301次更新。其餘逐狀態raw／unit／hidden／cosine矩陣／positive probability／loss都保存；共602states與600updates。

NT-Xent雙側角色的梯度：
\[
D=(P-Y)/6,\qquad
G_U=(D+D^\mathsf T)U/\tau,
\]
\[
G_{Z_i}=\bigl(G_{U_i}-U_i(U_i^\mathsf T G_{U_i})\bigr)/\|Z_i\|_2.
\]

collapsed沿當次float64算出的梯度實際更新，數值是否離開相同輸出、離開步數與loss曲線，請直接讀保存結果。程式未把微小梯度截成0。

## 有限CPC枚舉

p(c)=[.4,.6]，p(z|c)=[[.7,.2,.1],[.1,.3,.6]]；p(z)=p(c)p(z|c)。每個事件的第0個候選從conditional抽，後N−1個各自從marginal抽；score用精確density ratio。每個N保存全部context/candidate事件、概率與loss。log(N)−E[loss]直接與離散互資訊比較。

## Author數值檢查與獨立peer

程式內另外計算CPC、SimCLR與每個網路三個首步座標的中央差分，沒有新增訓練。這份實驗的獨立數值複核由root另寫，狀態在首次results.json標為pending。先前失去的實驗passed記錄不套用於這批新資料。
