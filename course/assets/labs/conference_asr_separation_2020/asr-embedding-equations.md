# ASR詞嵌入六組演算定義

全部向量寫成 n×1 的直行（column vector）。E的每一橫列是一個固定詞向量；所有對數為自然對數。E01與E02給定同一個兩維decoder狀態h，分別從相同參數開始更新。普通機率頭為z=Wh+b、p=softmax(z)。詞向量頭明訂為u=B1h+c1、a=tanh(u)、e=B2a+c2。這個tanh與中間寬度是本小例的設定；原論文只說兩層fully connected。

## E01：CE加詞向量正則

c_v=cos(e,E_v)，J_v=E_v/(||e||||E_v||)−c_v e/||e||²。L=−ln p_y+lambda_reg(1−c_y)。

g_z=p−onehot(y)，g_e=−lambda_reg J_y。g_a=B2ᵀg_e；g_u=g_a⊙(1−a²)。梯度W=g_z hᵀ、b=g_z、B2=g_e aᵀ、c2=g_e、B1=g_u hᵀ、c1=g_u。輸入梯度拆成Wᵀg_z與B1ᵀg_u再相加。

只更新W/b/B1/c1/B2/c2，一次普通SGD，h與E固定。回傳更新前／後全部中間量、所有參數與梯度。投影片的CE−lambda_reg c_y與此loss相差lambda_reg，兩種loss數字均列出。

## E02：機率融合加詞向量正則

q=softmax(c/tau)，m=(1−lambda_f)p+lambda_f q。L=−ln m_y+lambda_reg(1−c_y)。lambda_f、tau與lambda_reg是固定超參數。

r_phi=(1−lambda_f)p_y/m_y；r_theta=lambda_f q_y/m_y。兩者總和1。g_z=r_phi(p−onehot(y))；cosine的CE梯度是r_theta(q−onehot(y))/tau，經Jᵀ回到e，再加上−lambda_reg J_y。之後沿E01的兩層鏈式法則。全部29個參數更新、輸入梯度分支與更新後輸出都列出。

## E03：機率加權與排名交點

輸入兩個正規化分布p/q。每個lambda_f計算m=(1−lambda_f)p+lambda_f q、−ln m_y及導數−(q_y−p_y)/m_y。另算softmax((1−lambda_f)ln p+lambda_f ln q)供並列閱讀。

兩候選i/j的交點lambda=(p_j−p_i)/[(q_i−p_i)−(q_j−p_j)]，以輸入十進位數字的精確Fraction求值；只列[0,1]內交點。每個交點列實際最高分的全部同分候選及最小索引，並列相鄰交點中點的argmax。一般輸出排名先round(score,12)，同分採較小原索引。

## E04：兩步beam與外部LM

三個token A/B/C，固定輸出兩步，不含EOS。輸入首步與每個prefix的p_phi/p_theta/p_lm。每步先混合p=(1−lambda_f)p_phi+lambda_f p_theta，再累加ln p+mu ln p_lm。這是明訂的小例shallow-fusion分數；原論文的beam寬20，此例用1/2/3以便列完。

列全部九條路徑的ASR乘積、LM乘積、每步log分數及總分。各beam在首步保留b個prefix，再展開其全部第二步候選並保留b個；與完整九路徑排序對照。排序用round(log_score,12)後降冪，同分取字典序較小的token索引列。

## E05：論文WER的絕對／相對改善

全部輸入WER以百分比記。各欄的絕對減少是WER_base−WER_candidate，單位百分點；相對錯誤減少是100×(WER_base−WER_candidate)/WER_base%。default高資源baseline→Skip-gram正則，低資源baseline→fusion；custom兩設定都比較正則→fusion。原表數字固定，custom只改選取的比較列。

## E06：參數、儲存與dense乘加

普通頭V×H權重加V bias。詞向量頭Q×H加Q bias，再D×Q加D bias。固定詞表V×D不更新；fusion沿用這兩個頭，總可學參數和regularization版本相同。

計算每token的dense矩陣乘加次數：普通頭VH，詞向量頭QH+DQ，所有cosine分子的dot products為VD；融合解碼合計VH+QH+DQ+VD。此計數列出dense乘加，tanh、norm、softmax、向量相加另依運算名稱說明。

default取H512/Q256/D256/V5000，其中Q256為小例明訂的中間寬度；custom H2/Q3/D2/V4對齊E01/E02的小網路。每個scalar4bytes，MiB以2²⁰ bytes換算。
