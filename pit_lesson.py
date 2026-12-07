from lesson_common import *

LID='interrupted-cascaded-pit-2020'
VID='RUhkc6ihyYI'
SID='pit-icassp2020'
LAB='assets/labs/conference_asr_separation_2020/cascaded_pit'
inputs=json.loads((ROOT/LAB/'inputs-default.json').read_text())
values=json.loads((ROOT/LAB/'results-default.json').read_text())
body=[]

def add(sid,title,html,pages,seconds=None,groups=None):
    refs=[{'source':SID,'page':n} for n in ([pages] if isinstance(pages,int) else pages)]
    if seconds is not None:refs.insert(0,{'source':'video-'+VID,'seconds':seconds})
    body.append(section(sid,title,html,refs,groups))

def vector(x):
    return '['+', '.join(fmt(a) for a in x)+']'

def plot(name,caption):
    return fig(LAB+'/figures/default/'+name+'.png',caption)


add('two-voices-one-mixture','兩個人同時說話，模型要把兩條聲音拆開',
    p('把兩個人同時說話的聲音送進模型，希望輸出兩條各自清楚的語音。訓練資料已經有混合音訊，也有混合前的兩條原始語音，問題卻還差一步：第一個輸出通道該對哪個人？')+
    p('Gene-Ping Yang 在這場分享問了一個直接的問題：配對一定要每輪重選嗎？他先試事前固定配對，再觀察動態配對的切換，最後把 PIT、固定配對訓練和 PIT 接成三段。整篇的主角是標籤怎麼分配，以及這個分配如何帶動參數更新。'),1,0)

add('two-output-channels-two-matchings','輸出沒有姓名，所以有兩種合理配對',
    frame(VID,60,'同一個混合訊號 x₁ 產生 y₁₁、y₁₂；兩條真實語音都可能對上任一輸出通道。')+
    p('用 A、B 表示兩條真實語音，模型輸出 y₁、y₂。可以比較 y₁↔A、y₂↔B，也可以比較 y₁↔B、y₂↔A。兩種都要把整句配好，每個來源用一次。')+
    p('訓練資料給了 A、B 的波形；我們現在選的是它們與模型輸出通道的對應關係。後面的 label assignment 都指這個配對。'),1,24,['P01'])

add('pit-selects-the-smaller-total-cost','PIT：兩種成本都算，再沿較小的那一種更新',
    frame(VID,80,'綠色圈選出本次成本較小的完整配對，上下兩個輸出一起決定這個選擇。')+
    p('Permutation Invariant Training（PIT）先算每個完整配對的 loss，再選最小值。以兩通道的平均成本來寫，第一種是 (C₁A+C₂B)/2，第二種是 (C₁B+C₂A)/2。選好後，梯度沿著選中的配對傳回模型。')+
    math(r'\begin{gathered}C_{kj}=\frac1F\sum_f(y_{kf}-s_{jf})^2,\\L_\pi=\frac1N\sum_k C_{k,\pi(k)},\\L_{\rm PIT}=\min_\pi L_\pi.\end{gathered}')+
    p('這裡先用平均平方誤差 MSE 展開計算。原論文的訓練分數使用後面會推開的 SDR 式子；配對的列舉方式相同。'),[1,2],70,['P01'])

r=values['P01']['cases'][0]
add('calculate-both-assignments','把六個預測值代入，完整算一次',
    table(['訊號','座標0','座標1','座標2'],[['來源A']+inputs['P01']['cases'][0]['sources'][0],['來源B']+inputs['P01']['cases'][0]['sources'][1],['輸出0']+inputs['P01']['cases'][0]['predicted'][0],['輸出1']+inputs['P01']['cases'][0]['predicted'][1]])+
    matrix(r['cost_matrix'],'輸出',['來源A','來源B'])+
    table(['通道0／1所對來源','平均MSE'],[[vector(x['permutation']),x['loss']] for x in r['all_permutations']])+
    p('選中的配對是 '+vector(r['chosen']['permutation'])+'，loss='+fmt(r['chosen']['loss'])+'。例如輸出0對來源A的三個差值是−0.2、0.3、−0.3；平方相加再除以3，得到成本矩陣左上角。')+
    p('整個例子有2×3=6個座標，所以每格梯度為2×差值/6。詳解列出兩個配對的全部梯度；也把兩個輸出交換一次，重新算出同一個最小 loss。'),1,None,['P01'])

add('three-speakers-six-permutations','三個人時，把六種配對都列出來',
    p('三通道、三來源共有3!=6種完整配對。每個候選仍是一對一，不能讓兩個輸出都拿同一條最容易擬合的來源。')+
    table(['通道0、1、2所對來源','平均MSE'],[[vector(x['permutation']),x['loss']] for x in values['P01']['cases'][1]['all_permutations']])+
    plot('assignment-costs','教學例的兩來源與三來源成本矩陣；圈選的位置組成各自選中的一對一配對。')+
    p('這個三來源例選 '+vector(values['P01']['cases'][1]['chosen']['permutation'])+'。詳解給出全部輸入、六條候選及六份輸出梯度，Notebook 可以改任一預測值，觀察哪一條候選成為最小值。'),1,None,['P01'])

add('each-mixture-has-its-own-assignment','換下一句混合音訊，配對也跟著重新選',
    frame(VID,100,'原片把三筆混合音訊的配對並列：每筆各自選擇使成本最小的來源順序。')+
    p('第一句的通道0可能對 A，下一句的通道0可以對另一位說話者。PIT 每次看當前模型對這筆資料的輸出，再計算這筆資料的配對。')+
    p('原文用 batch size M 表示一次參數更新看的混合句數。各句先各自選最小 loss，再合成這個 batch 的目標；T筆資料約經過T/M次更新，就完成一個 epoch。'),1,92)

add('the-implicit-two-clusters','把所有通道0收在一起，就得到一種隱式分群',
    frame(VID,120,'原片把被分到輸出通道1的來源句收為Cluster 1，另一通道的來源句收為Cluster 2。')+
    p('講者接著換一個看法：收集整份訓練資料裡被配給第一通道的原始語音，就得到第一群；另一通道形成第二群。PIT 一邊訓練模型，一邊更新這種分群。')+
    p('這裡分的是來源句與輸出通道的對應。圖中的同一群可以包含許多說話者的句子。這個看法引出下一個想法：能不能在訓練前，就先把所有來源句分成兩群？'),1,108)

add('how-many-assignment-configurations','每句兩種，整份資料就有 2ᵀ 種配置',
    table(['每句來源數N','混合句數T','每句N!','整份(N!)ᵀ'],[[x['speakers'],x['mixtures'],x['per_mixture'],x['dataset_assignments']] for x in values['P01']['counts']])+
    p('四筆雙人混合資料，各句有兩種選擇，所以整份配對有2⁴=16種。換成四筆三人混合資料，就是6⁴=1296種。原文用這個數量提醒：除了網路參數，配對本身也有很大的選擇空間。')+
    p('在一次已知模型輸出的 PIT 計算中，各句的 loss 相加且配對可獨立選，所以逐句列舉 N! 種即可。前面的兩句計算表，就是這一步。'),1,None,['P01'])

add('where-the-separation-mask-enters','波形、特徵與 mask：配對發生在輸出之後',
    p('原文背景提到，分離模型通常先把混合波形換成 spectrogram 或一維卷積編碼出的特徵，再替不同來源估 mask。將 mask 與混合特徵逐格相乘後，就能得到各來源的特徵與重建波形。')+
    p('模型最後產生多個輸出，loss 需要把這些輸出接回正確的來源句。這篇保留既有分離架構，改動的地方就是訓練時如何選擇、固定與重新開放這個配對。'),1,None)

add('preassign-by-energy','第一個固定配對法：聲音較大的放第一通道',
    frame(VID,180,'原片提出兩種事前分群：按能量排序，或按speaker embedding分群。')+
    p('能量法的規則很直接：每筆混合句中，較大聲的來源放第一通道，另一條放第二通道，整段訓練都沿用。論文再補了一個計算細節：自動偵測並移除靜音後，使用每個有效 frame 的平均能量。')+
    p('我們的小例直接列出有效格的 mask。mask=1 的格保留；先將振幅平方，再把保留格相加，除以保留格數，這樣分母就清楚了。'),2,125,['P03'])

add('energy-after-removing-silence','四格訊號，靜音移除後的分母是多少',
    table(['混合句','來源','訊號','保留格','能量和','有效格數','平均能量'],[[i,j,vector(x['signal']),vector(x['active_mask']),x['active_energy_sum'],x['active_frames'],x['mean_active_energy']] for i,r in enumerate(values['P03']['energy_assignment']) for j,x in enumerate(r['sources'])])+
    p('第一句來源A是[0,2,2,0]，保留中間兩格，平均能量=(4+4)/2=4；來源B四格都是1，平均能量=4/4=1。因此A排在第一通道。')+
    p('最後一筆來源A的有效格平均能量是1，來源B是2.25，因此選B先。把平方和直接除以原始長度，會把靜音長短也混進排序。'),2,None,['P03'])

add('speaker-embeddings-with-a-pair-constraint','說話者向量分群，還要保留「同句分到不同群」',
    paper_figure(SID,2,'原文第2頁同時列出能量法、受限speaker embedding聚類、PIT取得固定配對，以及訓練分數。')+
    p('第二種方法先用預訓練的說話者驗證模型，把每一條原始來源語音轉成 embedding，例如 d-vector、i-vector 或 x-vector。接著把2T個向量分成兩群。')+
    p('聚類多了一個關鍵條件：同一混合句的兩個來源必須分到不同群。給定群中心m₀、m₁，要比較 d(s₀,m₀)+d(s₁,m₁) 與 d(s₀,m₁)+d(s₁,m₀)，選成本較小的完整配對，再用所有新成員更新群中心。'),2,172,['P03'])

add('a-constrained-clustering-round','兩個向量都靠近同一群時，限制怎麼介入',
    p('教學例用平方歐氏距離，初始中心是[0,0]、[4,4]。第三筆的兩個向量[0,1]、[1,0]都靠近第一群；完整配對仍須各分一個。')+
    table(['混合句','原順序總距離','交換總距離','群0／1接到的來源索引'],[[x['mixture'],x['identity_cost'],x['swapped_cost'],vector(x['source_indices_for_clusters'])] for x in values['P03']['clustering_trace'][0]['pairs']])+
    p('第三筆兩種成本都是26。原文的規則寫成「前者嚴格小於後者就用前者，否則交換」，所以這個同分例取交換。程式明列12位小數的比較鍵，原始距離仍完整保留。')+
    p('三筆配好後，把各群三位成員取平均，得到新中心：')+
    matrix(values['P03']['clustering_trace'][0]['centroids_after'],'群')+
    p('詳解繼續把每輪距離、所有成員與群中心更新列完，直到配對不再變。'),2,None,['P03'])

add('the-first-fixed-assignment-results','先固定雖然方便，這兩種規則的結果較低',
    frame(VID,220,'原片比較validation SDRi：能量法14.17 dB、d-vector法15.18 dB、動態PIT為16.17 dB。')+
    p('同樣訓練100個epochs，能量固定配對收斂到14.17 dB，d-vector固定配對到15.18 dB，動態PIT到16.17 dB。於是講者先得到一個結果：這兩個事前規則給的配對，學出來比動態選配對差。')+
    p('下一步的焦點是配對從哪裡來。既然PIT會根據模型的分離結果選配對，也許可以先讓它找出一組較合適的配對，再固定下來訓練。'),[2,3],200,['P06'])

add('one-mixture-switches-back-and-forth','同一句話，這輪接A，下輪卻接B',
    frame(VID,280,'同一個輸入x，在i、i+1、i+2輪依序出現原順序、交換、原順序的配對。')+
    p('PIT 的配對會隨模型輸出而變。尤其剛開始訓練，兩個輸出都很差，兩種配對的成本可能很接近；一次更新後，較小的那一邊就換了。')+
    p('原文觀察到，到了20或30個epochs，仍有相當多句子在相鄰兩輪交換配對。講者認為這會讓模型反覆被推向不同方向，於是把這種切換明確計數。'),2,237,['P04'])

add('the-gradient-changes-at-the-branch-boundary','兩條 loss 曲線在哪裡換邊？',
    p('先用一個只有一個參數的例子看清楚：模型輸出[t,−t]，真實來源是[1,−1]，loss 取兩個通道的平均平方誤差。')+
    math(r'\begin{gathered}L_I(t)=(t-1)^2,\\L_S(t)=(t+1)^2,\\L_{\rm PIT}(t)=\min(L_I,L_S),\\L_I^\prime=2(t-1),\\L_S^\prime=2(t+1).\end{gathered}')+
    table(['t','原順序loss','交換loss','選中配對0/1','選中分支梯度'],[[x['t'],x['identity_loss'],x['swapped_loss'],x['chosen_index'],x['chosen_gradient']] for x in values['P04']['boundary']])+
    p('t在0左邊時選交換，右邊選原順序。剛好t=0時兩者都是1，左右導數是+2、−2；此處我們依索引規則選原順序，表中的−2就是這個分支的梯度。兩側的小數例讓「成本很接近，梯度方向卻不同」變成可直接檢查的計算。'),2,None,['P04'])

add('count-consecutive-epoch-switches','黑色曲線到底在數什麼？',
    frame(VID,340,'黑線用左軸表示相鄰epochs的配對切換數；藍線用右軸表示validation SDRi。紅圈標出切換增加與分數下降相伴的區段。')+
    p('對同一筆訓練資料，比較第e輪與第e−1輪的配對；不同就記1，相同記0，再把全部句子加總。這就是原片的 label assignment switches。')+
    p('原論文指出，epoch35以前常出現數千次切換，最高接近20%，在7–20和31–35之間有明顯跳動。從36附近開始，切換減少、validation SDRi較穩定地上升。影片用「40以前」概括這一段早期現象。'),3,296,['P04'])

add('compare-adjacent-and-reference-counts','同一張標籤表，可以回答兩種不同問題',
    matrix(inputs['P04']['labels_by_epoch'],'epoch',['句0','句1','句2','句3','句4','句5'],inputs['P04']['epoch_names'])+
    table(['epoch','與上一輪不同','與第4輪不同'],[[r['epoch'],'—' if r['adjacent_switches'] is None else r['adjacent_switches'],r['reference_differences']] for r in values['P04']['epochs']])+
    p('第3輪到第4輪有兩筆改變，所以相鄰切換數是2；第4輪和它自己相比，固定參考差異就是0。接著第5輪完全沒改，兩種數字都為0。第6輪改了一筆，兩種都變成1。')+
    plot('switch-counts','左圖把相鄰切換數與固定參考差異分開畫；右圖展示兩條MSE分支與選中的最小值。')+
    p('讀原文時也沿這個方法先找比較對象：Fig.1比相鄰輪，Fig.2比L=80的配對，Table 1最後一欄比第三階段完成時的配對。'),[3,4],None,['P04'])

add('the-papers-sdr-objective','原文的 SDR，先把內積與能量寫短',
    p('原文 Eq.1 給的是一個與輸出縮放無關的分數。令s為真實來源、y為預測，a=s·y，E=‖s‖²，H=‖y‖²，就可把分子、分母分別看清楚。')+
    math(r'\begin{gathered}a=s^\top y,\\E=s^\top s,\quad H=y^\top y,\\D=EH-a^2,\\{\rm SDR}=10\log_{10}\frac{a^2}{D}.\end{gathered}')+
    p('接著把y投影到s的方向：投影係數q=a/E，投影向量是qs，剩餘誤差是y−qs。投影能量為a²/E；誤差能量為H−a²/E。兩者相除，正好就是a²/(EH−a²)。'),2,None,['P02'])

r=values['P02']['all_pairs'][0][0]
add('project-a-four-coordinate-waveform','四格波形，投影與殘差都算出來',
    table(['訊號','0','1','2','3'],[['來源s']+inputs['P02']['sources'][0],['預測y']+inputs['P02']['predicted'][0],['投影qs']+r['projection'],['殘差y−qs']+r['residual']])+
    table(['量','值'],[[k,r[k]] for k in ['dot','source_energy','prediction_energy','coefficient','projection_energy','residual_energy','ratio','score_db']])+
    p('這些輸入本來就是零平均值。先算a和E得到q，再逐格相乘，最後把殘差平方加總。詳解對兩個輸出、兩個來源的四種組合全部做相同計算，依平均分數選出配對。')+
    plot('projection-waveforms','四格原始來源、模型預測與投影；下方殘差連回能量比的分母。'),2,None,['P02'])

add('differentiate-the-projection-score','從分數一路求回波形座標',
    p('模型要更新參數，先需要分數對輸出y的梯度。a的梯度是s，D的梯度是2Ey−2as。把log的導數逐項套上，就得到：')+
    math(r'\begin{gathered}g=\nabla_y{\rm SDR},\\g=\frac{10}{\ln10}\left(\frac{2s}{a}-\frac{2Ey-2as}{D}\right).\end{gathered}')+
    p('兩來源的訓練 loss 設成負的平均分數，每個選中通道就再乘−1/2。這份例子的完整梯度為：')+
    matrix(values['P02']['loss_gradient_outputs'],'輸出通道')+
    p('在一個配對已被選中的區段，這些梯度再接回分離模型。原文研究的動態配對問題，正是選中的區段可能在下一次更新後換邊。'),2,None,['P02'])

add('subtract-the-mixture-baseline','SDRi：先問比原本混在一起進步多少',
    table(['來源','混合訊號對該來源的分數'],[[i,x['score_db']] for i,x in enumerate(values['P02']['mixture_baseline_by_source'])])+
    table(['輸出通道','配到來源','提升dB'],[[i,j,values['P02']['improvements_db'][i]] for i,j in enumerate(values['P02']['chosen_permutation'])])+
    p('對每個來源，把分離輸出的分數減掉混合訊號的基準分數，得到 improvement；再平均兩個來源。這個四格小例的平均提升是'+fmt(values['P02']['mean_improvement_db'])+' dB。')+
    p('把預測乘2.5或−2後，分子與分母同乘比例平方，分數維持相同。Notebook 把新投影、殘差和梯度一起列出來；可以看見波形座標改了，能量比仍相同。原實驗表的SI-SNRi與SDRi則分欄保留。'),[2,4],None,['P02'])

add('keep-the-assignments-restart-the-network','留下標籤，把模型重新開始',
    frame(VID,380,'第一階段把第L輪配對送往第二階段；訓練好的模型那條箭頭被劃掉，第二階段接入新的random model。')+
    p('作者的做法有一個容易漏掉的動作：第一階段PIT跑到L後，保存每筆訓練資料的配對，接著重新初始化模型，再用這份固定配對訓練100個epochs。')+
    p('因此兩個階段之間傳過去的是標籤表。第二階段的模型從新的參數開始學同一份分離資料，而每句的通道對應保持一致。'),2,348,['P05'])

add('the-snapshot-L-and-the-training-axis','L=80，和三段圖上的100／200／300怎麼接？',
    p('作者比較L=1、10、20，一直到100的配對快照。每一組快照都各自重新訓練一個固定配對模型100個epochs，再看validation與test結果。')+
    p('最後的三段總圖，第一段仍畫完整100個PIT epochs，但第二階段採用的是其中第80輪保存的配對。第二階段畫101–200，第三階段畫201–300。快照來自哪一輪，和圖上累計訓練到哪一輪，各自有一個數字。'),[2,3],398,['P05'])

add('read-the-L-sweep','L 越晚就越好嗎？先看完整原圖',
    frame(VID,460,'紅線為validation、藍線為test；兩條水平線是100 epochs PIT基準。L=80在這批快照中最高。')+
    table(['L','原圖明標valid SDRi','原圖明標test SDRi'],[[r['L'],r['valid_db'],r['test_db']] for r in inputs['P06']['fig2_labeled_scores']])+
    p('原片先顯示validation，再加test與兩條PIT基準。L=1的固定配對結果較低；從L=10開始，結果已超過原PIT基準。最高點在L=80：validation17.66、test17.36 dB。')+
    p('L=100反而落到17.31／16.93 dB。這張圖裡「晚一點保存」和「最後分得更好」沒有一路同方向增加；選快照時仍要看validation表現。'),3,398,['P06'])

add('all-eleven-label-difference-bars','灰柱：和 L=80 相比，究竟差了幾筆',
    frame(VID,520,'灰柱以右軸顯示與L=80配對不同的句子數，紅藍分數仍使用左軸。')+
    table(['L','不同配對數','以右軸推得T=20000的百分比'],[[r['L'],r['different_labels'],r['percent_inferred_from_axis']] for r in values['P06']['fig2_counts_and_rates']])+
    p('L=1與L=80有1848筆配對不同；原圖右軸以2000對10%，可反推這裡的分母是20000，因此1848是9.24%。L=80和自己相比，自然是0。')+
    p('L=90只有63筆不同，L=100只有47筆不同，最後分數仍有差。灰柱描述配對差多少；紅藍曲線描述依那份配對重訓後的結果，兩個軸一起閱讀才接得起來。'),3,506,['P06'])

add('the-three-stage-training-curve','紅色箭頭重設參數，綠色箭頭接著訓練',
    frame(VID,540,'epoch100處重新初始化，固定配對訓練到200；epoch200接續同一模型恢復PIT，validation最後17.99 dB。')+
    p('藍色第一段是PIT，最後16.17 dB。紅色第二段從新的模型開始，用L=80配對重訓，最後17.66 dB。綠色第三段直接沿用紅色終點的模型，重新允許PIT選配對，再訓練100個epochs，最後17.99 dB。')+
    p('這次固定配對已讓模型學到較好的分離方向，所以第三段可以從較好的輸出開始重選。原圖在100處的大幅落差對應參數重設；200處則是訓練規則由固定改為動態。'),[2,3,4],529,['P05'])

add('pit-with-a-better-initial-model','同樣100輪PIT，起點會改變切換曲線',
    frame(VID,640,'左邊是從未訓練模型開始的第一階段；右邊是固定配對訓練後的第三階段，各有100個epochs。')+
    p('兩張圖都使用PIT。左邊從隨機參數開始，早期黑線高且跳動明顯；右邊從第二階段的模型開始，切換數較低、變化也比較平滑，藍色分數最後較高。')+
    p('這個比較把三段的用途接起來：第一段找配對，第二段在固定配對下重訓，第三段再用已有的好模型更新配對。'),[3,4],594,['P04','P05'])

add('the-complete-eight-row-result-table','原論文八列結果，valid 和 test 分開看',
    paper_figure(SID,4,'原文第4頁保留完整三段曲線、八列內部比較Table 1，以及六列前人工作比較Table 2。')+
    table(['方法','valid SDRi','test SDRi','相對第三段最終配對不同%'],[[r['method'],r['valid_db'],r['test_db'],r['different_percent']] for r in inputs['P06']['table1']])+
    p('這裡還補上影片曲線沒有逐一念出的x-vector與i-vector列。PIT、L=100固定配對、L=80固定配對的最後一欄都列1.4%，但三者的分數各不相同。')+
    p('最後一欄的參考是第三階段epoch300的配對；它與前面Fig.2的L=80參考不同。原表把固定、動態與串接的訓練方式各自列出，讀表時也保留這個脈絡。'),4,None,['P06'])

add('compute-the-gains-with-the-right-column','1.54、1.82、1.92 dB，各是哪一個差值',
    table(['比較','計算','增加dB'],[
      ['固定L=80 vs PIT，test','17.36−15.82',values['P06']['stage2_test_gain_over_pit']],
      ['第三段 vs PIT，valid','17.99−16.17',values['P06']['stage3_valid_gain_over_pit']],
      ['第三段 vs PIT，test','17.74−15.82',values['P06']['stage3_test_gain_over_pit']],
      ['第三段 vs 第二段，test','17.74−17.36',values['P06']['stage3_incremental_test_gain']]])+
    p('影片講到固定配對的test提升1.54 dB；原文三段曲線則突出validation提升1.82 dB。把兩個集合的數字各放回自己的欄，就能接回整份結果。')+
    p('第三段相對第二段的test增量是0.38 dB，三段總共相對原PIT增加1.92 dB。Notebook可以改成以L=80那列當基準，一次重算八列差值。'),[3,4],480,['P06'])

add('labels-and-model-parameters-both-matter','配對差得少，還要看模型怎麼學',
    p('原文把配對差異與分離分數放在一起，觀察到兩者有強烈關聯。表內也能看見更細的差別：d-vector的差異是43.1%，比x-vector的41.5%更大，但test分數14.88又比13.87更高。')+
    p('三列都標1.4%的PIT相關方法，test仍分別是15.82、16.93、17.36。要解釋一列結果，就把配對來源、固定或動態、初始化及訓練階段一起讀。這正是本文同時研究配對與參數的原因。'),4,None,['P06'])

add('the-complete-prior-work-comparison','再讀六列前人比較，星號和兩種指標都保留',
    table(['方法','參數百萬數','SI-SNRi dB','SDRi dB','數值註記'],[[r['method'],r['parameters_million'],r['si_snri_db'],r['sdri_db'],'本文重做，原表有*' if r['author_reimplementation'] else '原表數值'] for r in inputs['P06']['table2']])+
    p('Table 2全部是WSJ0-2mix test結果。Prob-PIT後面的星號，表示這兩個數字來自本文作者的實作。Yang et al.一列是作者先前的cross-domain方法，這次三階段實驗沒有加上那個模組。')+
    p('這張表的TasNet-v2列列15.0 dB；本文內部PIT基準Table 1列15.82 dB，分別沿兩張原表保留。三段方法Table 1的17.74在Table 2以一位小數列為17.7。'),4,None,['P06'])

add('the-recording-and-paper-model-names','結尾的模型名稱，沿兩份來源各自對照',
    frame(VID,680,'原片結尾把17.7 dB結果寫在Conv-TasNet model上，並總結固定配對與接續PIT的做法。')+
    p('錄影結尾與這張投影片使用Conv-TasNet名稱；原文v1第2頁說明實驗使用TasNet第二版，第4頁也明列TasNet-v2、8.8M參數。本講義的結果表沿原論文的列名，原片則保留在上圖供對照。')+
    p('講者最後提出這個訓練策略可以接到不同的分離模型：先取得固定配對，藉它重訓模型，再恢復PIT。原片講解到結論後接致謝與頻道片尾。'),[2,4],649)

add('a-tiny-network-with-eighteen-parameters','把三階段縮成18個參數，就能逐格追更新',
    p('接下來的可執行例子有四筆資料；每筆兩個來源，各有兩格波形，輸入就是兩來源逐格相加。模型用兩個tanh隱藏單元，輸出四個數，再排成兩通道、各兩格。')+
    math(r'\begin{gathered}A=XW_1+b_1,\\H=\tanh A,\\Z=HW_2+b_2,\\Y={\rm reshape}(Z),\\W_1:2\times2,\ b_1:2,\\W_2:2\times4,\ b_2:4.\end{gathered}')+
    table(['樣本','來源0','來源1','相加後輸入'],[[i,vector(s[0]),vector(s[1]),vector(values['P05']['mixture_inputs'][i])] for i,s in enumerate(inputs['P05']['sources'])])+
    p('參數數量是4+2+8+4=18。訓練目標用四筆、兩通道、兩格共16個平方誤差的平均。全部初始參數在詳解與Notebook參數格中列出。'),[1,2],None,['P05'])

add('backpropagate-the-selected-matching','先選配對，再把16個誤差傳回共享參數',
    p('令Sπ表示按當前訓練配對重新排好的真實來源。每格輸出梯度是2(Y−Sπ)/16，再依輸出reshape的相反方向排回gZ。使用橫列資料，反向傳播就是：')+
    math(r'\begin{gathered}g_Z={\rm reshape}\!\left(\frac{2(Y-S_\pi)}{16}\right),\\g_{W_2}=H^\top g_Z,\quad g_{b_2}=\sum_i g_{Z_i},\\g_H=g_ZW_2^\top,\\g_A=g_H\odot(1-H^2),\\g_{W_1}=X^\top g_A,\quad g_{b_1}=\sum_i g_{A_i}.\end{gathered}')+
    p('第一步先列四筆的兩種候選成本與選中的配對：')+
    table(['樣本','原順序MSE','交換MSE','訓練配對'],[[i]+r+[vector(values['P05']['stage1']['trace'][0]['before']['training_labels'][i])] for i,r in enumerate(values['P05']['stage1']['trace'][0]['before']['candidate_losses'])])+
    p('詳解把四筆對每個共享參數的梯度貢獻分欄，沿列相加得到18個總梯度，再用η=0.25做普通GD。更新後重新前向計算，檢查loss和下一輪配對。'),2,None,['P05'])

add('save-the-snapshot-and-reset-the-weights','小例第2步保存標籤，第二段改用另一組初值',
    table(['樣本','保存的通道0／1來源索引'],[[i,vector(x)] for i,x in enumerate(values['P05']['fixed_assignments'])])+
    p('預設第一段跑4步，但在第2次更新後保存一次配對。第二段重設為initial_B，固定用表中四組配對再跑4步。第三段接第二段最終參數，恢復PIT跑4步。')+
    p('每一步都記錄訓練實際使用的配對，以及當前模型重新選出的動態配對。第二段固定標籤，因此實際訓練配對的相鄰切換數為0；另列的動態最小值可以用來觀察模型當下會怎麼配。'),[2,3],None,['P05'])

add('read-all-three-small-training-phases','三段的 loss，把重設處保留下來',
    table(['時點','累計更新','當前動態PIT MSE'],[[r['name'],r['updates'],r['dynamic_pit_loss']] for r in values['P05']['summary']])+
    plot('training-phases','18參數小模型的實跑曲線：三階段在第二段入口重設參數，另一條曲線從相同initial_A連續做PIT；下方列各步配對切換。')+
    p('第一段末尾MSE約0.12268。第二段從initial_B開始，跑完4步後約0.17222；第三段接著降到約0.10075。這些是每個時點用當前模型重新選配對得到的MSE。')+
    p('圖上明示重設，所以可以直接看見為什麼第二階段的起點換了。詳解還列出第二階段固定配對目標的loss，讓訓練用的數字和動態評估數字都可追溯。'),[2,3],None,['P05'])

add('compare-with-the-same-update-budget','相同12步下，這份小資料是連續 PIT 較低',
    p('這份四筆資料的小例，從同一個initial_A連續做12步PIT，最後MSE約0.05210；三段共12步得到約0.10075。程式保留了連續PIT的全部12步，能對照哪一次配對切換、每個參數如何移動。')+
    p('這裡改的是18參數模型與四筆資料的MSE。原論文則在WSJ0-2mix和它的分離架構上，用100／100／100個epochs取得Table 1的SDRi。兩套資料各自留下完整結果；練習時可以改初始值、保存標籤的步數或三段預算，直接看這些條件如何影響訓練。'),[2,3,4],None,['P05'])

add('run-and-change-the-six-examples','開啟 Notebook，從想改的那一格開始',
    p('預設版與改參數版都會計算六組例子：完整配對、投影分數、能量與聚類、標籤差異、三階段小網路，以及原表差值。每組先顯示輸入，再顯示中間表與結論。')+
    table(['想研究的變化','修改位置'],[['讓某個通道換配對','P01 predicted'],['波形縮放與投影','P02 predicted／scales'],['同句兩個向量都靠近同群','P03 embedding_pairs／initial_centroids'],['相鄰切換與固定參考','P04 labels_by_epoch／reference_epoch_index'],['重新初始化與訓練預算','P05 initial_B／phase_steps／label_snapshot_step'],['改結果比較基準','P06 reference_row']])+
    p('<a href="notebooks/interrupted-cascaded-pit-2020.ipynb">預設 Notebook</a> · <a href="notebooks/interrupted-cascaded-pit-2020-custom.ipynb">改參數 Notebook</a> · <a href="assets/labs/conference_asr_separation_2020/README-cascaded-pit.md">執行與改參數說明</a>')+
    p('兩版都保留實際跑出的圖表。想手算時可先做下方六題詳解，再回來改一個輸入；每張表的索引和程式使用的0起算一致。'),[1,2,3,4],None,['P01','P02','P03','P04','P05','P06'])

save(f'sources/notes/{P}-pit-body.json',body)
print('PIT body',len(body),'sections',sum(x['html'].count('<figure>') for x in body),'figures')
