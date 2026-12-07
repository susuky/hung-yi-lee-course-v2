from mockingjay_common import *
import sys
sys.path.insert(0,str(ROOT/'assets/labs/conference_asr_separation_2020'))
from mockingjay_display import render_tree

LAB=ROOT/'assets/labs/conference_asr_separation_2020/mockingjay'
C=json.loads((LAB/'inputs-default.json').read_text())
R=json.loads((LAB/'results-default.json').read_text())
BODY={s['id']:s for s in json.loads((ROOT/f'sources/notes/{P}-mockingjay-body.json').read_text())}
OUT=[]

def add(group,title,sid,prompt,answer):
    inputs=render_tree(C[group],group+' 全部輸入')
    output=render_tree(R[group],group+' 全部中間值與結果')
    source=p('<a href="#'+sid+'">回到相關講解</a>；<a href="assets/labs/conference_asr_separation_2020/mockingjay-equations.md">完整計算約定</a>。')
    OUT.append({'id':'mockingjay-worked-'+group.lower(),'title':title,'group':group,
                'prompt':prompt+inputs,'answer':answer+output+source,
                'section_id':sid,'source_refs':BODY[sid]['source_refs'],
                'input_path':'assets/labs/conference_asr_separation_2020/mockingjay/inputs-default.json',
                'result_path':'assets/labs/conference_asr_separation_2020/mockingjay/results-default.json'})

add('J01','把影格堆疊、遮住，再看哪些位置真的計分','legacy-start-indices-and-loss-indices',
    p('原始 X 有 11 列、每列 2 維，R=3。依時間順序每三列串成一列，將指定 stacked 位置 1 分別清零、以位置 0 替換、保持原樣。請完整列出三份結果及未成組的尾格。')+
    p('另外做兩個獨立計算。第一個從 N=20 格均勻、不放回選 k=3 格，整句只抽一次機率為 (0.8,0.1,0.1) 的分支：算各操作格數期望，以及兩個指定位置都清零的條件與無條件機率。第二個沿舊 mam.py，以 xᵢ=i+1、N=40、C=3、proportion=0.15，起點 [1,2]、來源起點 [10,20]。逐 offset 改動整段，計分遮罩只標起點。請列出全部 40 個位置的原值、清零值、替換值與計分遮罩。索引從 0 起算。'),
    p('11÷3 得三組，保留前 9 格；第 9、10 格留在尾格表。第一組串接為 [0,0.05,0.1,−0.1,0.2,0.15]，第二組才是被選中的列。清零改動全部六個座標，替換則複製第一組的六個座標。')+
    math(r'\mathbb E[n_{\rm zero}]=3(0.8)=2.4')+
    math(r'\mathbb E[n_{\rm replace}]=\mathbb E[n_{\rm keep}]=0.3')+
    math(r'P(\text{兩格入選})=\frac{3\cdot2}{20\cdot19}=\frac3{190}')+
    p('已知兩格入選，整句共用同一個分支，所以同時清零機率為 0.8；乘上 3/190，無條件機率為 0.0126315789474。若各格各抽一次，條件機率會變成 0.8²=0.64。這個差別來自抽樣層級。')+
    p('舊程式要選 floor(40×0.15/3)=2 個起點。起點 1 會改到 {1,2,3}，起點 2 會改到 {2,3,4}，聯集只有四格；重疊格只算一次。清零比例為 4/40=0.1，計分遮罩比例為 2/40=0.05。替換按 offset 循環：起點 1 在 offset=1 再寫位置 2，會覆蓋前一輪由起點 2 寫入的值；完整表保留這個先後次序。'))

add('J02','沿 Q、K、V 三條路徑，把重建誤差傳回去','gradient-through-query-key-value',
    p('下表給出 X、五個 2×2 權重 E、W_Q、W_K、W_V、W_R、偏置 b、位置編碼與 η=0.05，共 22 個參數。將 X 的第 1、2 列清零得到 Xₘ，乾淨 X 同時作為固定目標。')+
    p('使用 H₀=XₘE+PE、Q=H₀W_Q、K=H₀W_K、V=H₀W_V、A=softmax(QKᵀ/√2)、H=H₀+AV、Ŷ=HW_R+b。loss 是第 1、2 列共四個座標的 L1 平均。完整算前向、22 個參數梯度、原輸入側及目標側梯度，做一步普通 SGD，再重算 loss。')+
    p('從同一組初值另跑 causal_control：第 i 列只允許 j≤i。兩條路徑各自更新。請比較注意力矩陣、梯度和更新後 loss。此小模型包含輸入投影、單頭注意力、殘差與重建讀出。'),
    p('先將兩個目標位置的輸入清零，再加位置編碼。即使該列聲學向量全零，PE 仍會產生 query；它可以向別的時間位置取回上下文。雙向矩陣四欄皆可使用，causal 對照的上三角機率為零。')+
    math(r'\begin{aligned}s_{id}&=\operatorname{sign}(\hat Y_{id}-X_{id})\\g_{\hat Y,id}&=\begin{cases}s_{id}/4,&i\in\{1,2\}\\0,&\text{其餘}\end{cases}\end{aligned}')+
    p('沿讀出先得到 g_R=Hᵀg_Ŷ、g_b=逐列加總，g_H=g_ŶW_Rᵀ。H 同時接殘差 H₀ 與 AV，所以 g_H 會直接回到 H₀，也會分別傳向 A、V。')+
    math(r'g_V=A^\top g_H,\qquad g_A=g_HV^\top')+
    math(r'g_{S,ij}=A_{ij}\left(g_{A,ij}-\sum_k A_{ik}g_{A,ik}\right)')+
    math(r'\begin{aligned}g_Q&=g_SK/\sqrt2\\g_K&=g_S^\top Q/\sqrt2\end{aligned}')+
    math(r'\begin{aligned}g_{H_0}={}&g_H+g_QW_Q^\top\\&+g_KW_K^\top+g_VW_V^\top\end{aligned}')+
    p('各投影梯度為 H₀ᵀg_Q、H₀ᵀg_K、H₀ᵀg_V；輸入投影梯度為 Xₘᵀg_H₀。受破壞輸入的梯度是 g_H₀Eᵀ，原輸入側再將被清零列設為零。乾淨目標側另有 −g_Ŷ，兩份表讓你看清同一份原錄音經過的兩條資料路徑。')+
    p('雙向 loss 約 1.035078970→0.981439584；causal 對照約 1.083943811→1.024369258。下面兩支路都列出完整 22 個更新前參數、梯度、更新後參數與新的四列預測。'))

add('J03','相同起始混合，為什麼兩種加權方式走向不同？','differentiate-the-layer-mixture',
    p('三層表示 H 的形狀為 3×2×2，完整值如下。encoder 固定，初始權重 α=(0.5,0.2,0.3)，二分類 head 的 w=(0.6,−0.3)、b=0.1，標籤 y=(1,0)。')+
    p('令 m_t=Σ_l α_lH_lt、z_t=m_t·w+b、p_t=sigmoid(z_t)，最小化兩筆 BCE 平均。分別使用直接參數 α，以及 a=ln(α)、α=softmax(a)。兩條支路以 η=0.2 同時更新混合參數、w、b 一次。求每筆混合表示、logit、機率、loss、全部梯度與更新後結果。'),
    p('第一筆混合是 0.5[0.2,0.8]+0.2[0.6,−0.1]+0.3[0.3,0.5]=[0.31,0.53]；第二筆為 [0.51,0.09]。對應 logits 為 0.127、0.379，兩種參數化起始預測完全相同。')+
    math(r'\begin{aligned}g_{z,t}&=(p_t-y_t)/2\\g_{m,t}&=g_{z,t}w\end{aligned}')+
    math(r'u_l=\sum_{t,d}g_{m,td}H_{ltd}')+
    p('直接訓練 α 時，u_l 就是該權重的梯度。softmax 分支要多經過一次正規化的 Jacobian：')+
    math(r'g_{a,l}=\alpha_l\left(u_l-\sum_r\alpha_ru_r\right)')+
    p('兩種方式的 head 梯度在初值時相同；混合參數梯度不同，更新後便走到不同表示。raw 分支的權重約為 [0.464105262213,0.248538638147,0.276472338334]，softmax 分支約為 [0.496512091455,0.203239039199,0.300248869347]。後者仍加總為 1。')+
    p('初始 BCE 約 0.766078906730；一步後 raw 約 0.742318542605，softmax 約 0.760861649623。各層表示的數學梯度 α_lg_m 也完整列出；本題 encoder 固定，實際更新的是混合係數與二分類 head。'))

add('J04','跑完預訓練，再分成凍結、微調與初始 encoder','three-downstream-training-traces',
    p('給定四筆二維上下文 X、四筆聲學目標 target、selected=[0,2]，以及 W、b、D、c 的全部 12 個初值。預訓練用 h=tanh(XW+b)、reconstruction=hD+c，對 selected 兩列的四個座標計 L1 平均，以 η=0.08 更新四次。')+
    p('接著使用同一組二分類 head 初值 w=(0.3,−0.4)、c=0.05 和標籤 [0,1,1,0]，分成三路：凍結預訓練後 encoder；一起微調預訓練 encoder 和 head；從預訓練前 encoder 開始訓練。下游 loss 為四筆 BCE 平均，各做六次 η=0.2 的普通 SGD。p≥0.5 判為類別 1。')+
    p('逐次列出 activation、每筆預測、全部數學梯度、實際套用的梯度、更新後參數與 loss。比較三條路徑的終點 loss 和正確率。'),
    p('預訓練的反向由四個被計分的重建座標開始；其餘列的讀出梯度為零。回到 tanh 時，每個座標乘上 1−h²，再向 W、b 傳回。')+
    math(r'\begin{aligned}g_D&=h^\top g_{\hat Y}\\g_c&=\sum_tg_{\hat Y,t}\\g_h&=g_{\hat Y}D^\top\\g_z&=g_h\odot(1-h^2)\end{aligned}')+
    math(r'g_W=X^\top g_z,\qquad g_b=\sum_tg_{z,t}')+
    p('四次重建更新將 L1 由約 0.298471857203 降到 0.177151555612。將這個終點的 W、b 複製到 frozen 和 fine_tune，兩路 head 也採同一初值；第三路從預訓練前 W、b 開始。')+
    p('下游讀出梯度為 (p−y)/4。凍結路徑照樣可以計算 encoder 的數學梯度，實際套用的 W、b 梯度設為零。其餘兩路把 W、b、w、c 全部更新。')+
    p('六次更新後，frozen 的 BCE 約 0.701266525585、accuracy=0.25；fine_tune 約 0.700251504386、accuracy=0.25；初始 encoder 路徑約 0.700061183181、accuracy=0.5。這組標籤與短訓練長度下，初始 encoder 路徑略優。可改參數 Notebook 另給一組完整 custom 輸入，讓你比較預訓練目標、分類目標與更新次數的交互影響。')+
    p('以下從每一輪的更新前參數一路列到更新後參數；step=0 表示第一次更新。最後再列完整終點預測與梯度。'))

add('J05','堆疊省下多少注意力？多九層又花回多少？','count-parameters-and-attention-work',
    p('輸入長度 N=900，每格 160 維；hidden H=768、FFN F=3072、12 heads。Base 使用 L=3、R=1；Large 使用 L=12、R=3。計 encoder 參數：輸入投影含 bias、輸入 LayerNorm 含 gain/bias；每層含 Q/K/V/O 四個投影及其 bias、兩個 FFN 投影及 bias、兩個 LayerNorm。')+
    p('逐項算參數數、單頭注意力 score 格數，以及矩陣乘法的 multiply-accumulate（MAC）：QKV/O、QK與AV、FFN三部分。再用 total=500000、warmup=7%、peak=0.0004 的連續分段直線，計下表指定步數的 learning rate。此 MAC 計數涵蓋矩陣乘法；bias、softmax、LayerNorm 與 activation 分開處理。'),
    math(r'N_{\rm layer}=4H^2+2HF+9H+F')+
    p('四個 H×H 權重給 4H²；FFN 的 H×F 與 F×H 給 2HF。投影 biases 合計 4H，FFN biases 是 F+H，兩個 LayerNorm 的 gain/bias 共 4H，所以線性項為 9H+F。代入得到每層 7,087,872 個參數。')+
    math(r'N_{\rm enc}=L N_{\rm layer}+RD_{\rm in}H+3H')+
    p('Base 得 21,388,800，Large 得 85,425,408，四捨五入就是原論文的 21.4M、85.4M。Large 的時間位置由 900 減為 300，單頭 score 由 810000 格變成 90000 格，恰為九分之一。')+
    math(r'\begin{aligned}M_{\rm layer}={}&4nH^2+2n^2H\\&+2nHF\end{aligned}')+
    p('層數也要乘回來：Base 的 encoder 層矩陣乘法共 22,842,777,600 MAC，Large 共 27,139,276,800，比例約 1.18809。注意力矩陣縮小與總模型加深會同時影響運算量。')+
    p('warmup 結束點是 500000×0.07=35000。這裡用連續直線：前段 lr=peak×step/35000，後段 lr=peak×(500000−step)/(500000−35000)。17500 步為 0.0002；35000 步到 0.0004；500000 步回到 0。'))

add('J06','把原圖的六條曲線全部算清楚','all-thirty-six-phone-values',
    p('下表給出原論文 Fig.3 的六種方法、六個標註預算，共 36 個 phone accuracy，加上 Base-FT500 在 360h 的 88.2；另保留論文 Table 2 的兩任務兩位小數及原片三任務表的一位小數。')+
    p('以 Mel 為 baseline，逐方法、逐標註預算算百分點差與相對錯誤率降低，算各曲線從最大到最小標註量下降多少。找出 Base 高於 Large 的所有欄，計六個 WS−Large 差值及平均，並比較 Large-WS／FT2 在 0.36h 和 Mel 在 360h 的差值。再換算各預算占 360h 的比例與分鐘，對 speaker／sentiment 表也列完整差值與最優方法。'),
    math(r'\begin{aligned}\Delta_{\rm pp}&=a-b\\{\rm RER}&=\frac{a-b}{100-b}\end{aligned}')+
    p('a、b 都以百分比數字輸入。例如 360h 的 Base=60.9、Mel=49.1，提升 11.8 個百分點；Mel 錯誤率為 50.9%，所以相對錯誤率降低 11.8/50.9≈0.231827112，即 23.18%。輸出 RER 欄以比例表示。')+
    p('六個 WS−Large 差值依序是 5.6、4.5、4.1、6.5、7.6、6.2 個百分點，平均為 5.75。Base 在 3.6h 高 2.2 個百分點，在 1.8h 高 2.7 個百分點；這兩欄也完整保留在結果中。')+
    p('0.36h=21.6 分鐘，占 360h 的 0.001，也就是 0.1%；標註時數相差 1000 倍。Large-WS 小預算 52.8 相對 Mel 全預算 49.1 高 3.7 個百分點；Base-FT2 小預算 57.9 相對同一 Mel 全預算高 8.8。若改成與 Mel 小預算 35.2 比較，差值則為 22.7。上述 Mockingjay 各列的預訓練都使用原研究的 360h 無標註語音。')+
    p('Table 2 的 speaker 最優為 Base-FT2 98.05，sentiment 最優為 Large-WS 71.05。原片表的 98.1、71.1 是一位小數顯示，兩份原數值各自列出。custom Notebook 將比較基準改為 APC，可直接看出同一組原始結果換 baseline 後，百分點和 RER 如何改變。'))

if __name__=='__main__':
    save(f'sources/notes/{P}-mockingjay-worked-problems.json',OUT)
    print(len(OUT),'worked',sum((x['prompt']+x['answer']).count('<tbody>') for x in OUT),'tables',
          sum(len(x['prompt']+x['answer']) for x in OUT),'HTML chars')
