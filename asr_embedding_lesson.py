from lesson_common import *

LID='asr-word-embedding-2020'
VIDEO='1j46kdawA4Q'
PAPER='asr-embedding-icassp2020'
LAB='assets/labs/conference_asr_separation_2020/asr-embedding'
C=json.loads((ROOT/LAB/'inputs-default.json').read_text())
R=json.loads((ROOT/LAB/'results-default.json').read_text())
RC=json.loads((ROOT/LAB/'results-custom.json').read_text())
BODY=[]

def refs(page,seconds=None):
    out=[{'source':PAPER,'page':page}]
    if seconds is not None:out.insert(0,{'source':'video-'+VIDEO,'seconds':seconds})
    return out

def add(sid,title,html,page,seconds=None,groups=None):
    BODY.append(section(sid,title,html,refs(page,seconds),groups))

add('more-text-for-recognition','聲音的逐字稿很貴，額外文字能幫上什麼忙？',
 p('你要訓練辨識器聽懂一句話，通常得同時拿到錄音和正確逐字稿。換成資料少的語言或特定領域，這份成對資料很快就成為瓶頸。Alexander H. Liu這篇報告從另一種比較容易取得的材料出發：大量只有文字、沒有對應錄音的句子。')+
 p('這些文字先拿去學詞向量，再把詞向量帶進語音辨識的訓練。想讓模型多學到的，是詞與上下文之間的關係。最後評估的任務仍是把聲音寫成正確文字，指標是WER。'),1,17)

add('text-to-embedding-to-asr','文字先變成詞向量，再接到辨識器',
 frame(VIDEO,60,'左側把未配對文字交給詞向量演算法；中間把學到的詞向量與語音／逐字稿配對資料一起送進ASR訓練。右側畫出CNN、BLSTM、attention與LSTM decoder。')+
 p('圖中央有兩種資訊。配對資料告訴模型「這段聲音的正確字是什麼」；預訓練的詞向量則為正確字提供另一個連續目標。訓練時，正解字可以查到自己的向量，decoder的狀態也能經過一個小網路投影到同一個向量空間。')+
 p('純文字真正進入辨識器的路徑就是這條額外監督訊號。講者後面會再加一步：把預測向量與整張詞表逐一比對，做出第二個候選字分布。'),1,48)

add('why-off-the-shelf-embeddings','為什麼挑詞向量作為入口？',
 frame(VIDEO,100,'講者列出三個理由：現成方法容易取得、向量帶有語境資訊、ASR訓練所增加的計算較少。')+
 p('詞向量把文字資料裡的關係濃縮成一張表。像Skip-gram、CBOW這類現成方法可以先把表學好；ASR只需加上小型投影頭，就能把decoder狀態往正解詞的方向拉。這也留下可以實驗的選擇：換一種詞向量，辨識結果會不會跟著改？原報告會比較Skip-gram、CBOW與BERT。'),1,72)

add('the-how-one-hot-target','一般訓練：把 how 那一格的機率拉高',
 frame(VIDEO,140,'深藍色的一熱目標只在how那格為1，淺綠色是模型目前的候選字機率。兩者之間以交叉熵訓練。')+
 p('先給decoder目前的狀態一個名字h。普通輸出頭把h轉成每個候選字的分數z，再做softmax得到p。正解若是how，這一步的損失就是−log p(how)。提高正解的機率，損失就會下降。')+
 math(r'\begin{aligned}z&=Wh+b,\\p&=\operatorname{softmax}(z),\\L_{\rm CE}&=-\log p_y.\end{aligned}')+
 p('一熱目標的其他格都是0，目標本身沒有列出詞與詞的相似程度。本文保留這個直接辨識正解的目標，再加上一份來自詞向量的訊號。'),2,114,['E01'])

add('direct-vector-target-tried-first','先試過直接預測向量，結果沒有成功',
 frame(VIDEO,200,'how、are、you各有自己的目標向量；decoder依序預測向量，圖下方直接標出這個嘗試在實驗中失敗。')+
 p('講者先展示一個很直覺的想法：讓每一步直接輸出詞向量，與how、are、you各自的向量比cosine相似度。他接著說，這個做法在實際實驗中表現很差，於是保留原來的機率分類目標，改把向量預測當作額外的正則目標。')+
 p('這個轉折讓後面兩個方法更容易理解。第一個方法讓同一份狀態接受兩種監督；第二個方法才把向量分支做出的分布接回解碼。'),2,158)

add('one-state-two-targets','同一個狀態，交出兩份答案',
 frame(VIDEO,240,'上路預測整張詞表的機率，下路預測連續向量；右側同一個正解you，同時決定一熱目標和要查出的詞向量。')+
 p('普通分支Fφ交出p，回答「目前各個字有多大機率」。向量分支Fθ交出e，回答「目前狀態在詞向量空間裡應該往哪裡去」。兩條路從同一個h分出去，所以兩份損失的梯度最後會在h相加。')+
 paper_figure(PAPER,2,'原論文Figure 1把普通辨識、詞向量正則與機率融合排成三層；每一層右側都沿著同一個正確詞作訓練。'),2,220,['E01','E02'])

add('fixed-table-trainable-projection','查表的向量固定，投影頭負責追上它',
 p('原論文把預訓練詞表E固定下來。正解y選中E的第y個向量，ASR則學會把自己的h投影到附近。正式模型的普通頭是一層線性轉換加softmax；向量頭是兩層fully connected。')+
 p('為了把每一格梯度列完，小例使用h∈ℝ²，向量頭先到3維，再到2維；中間明訂用tanh。四個候選詞為how、what、are、you。以下都是這個可重算小例的初值。')+
 matrix(C['E01']['E'],'詞',['維度0','維度1'],C['E01']['vocabulary'])+
 math(r'\begin{aligned}u&=B_1h+c_1,\\a&=\tanh(u),\\e&=B_2a+c_2.\end{aligned}')+
 p('參數W、b、B₁、c₁、B₂、c₂會更新。詞表E固定；例題也把輸入h固定，另外列出傳回h的梯度，讓你看到接回完整decoder時會收到什麼。'),3,240,['E01','E02'])

add('minus-cosine-or-one-minus-cosine','投影片減去cosine，論文加上1−cosine',
 frame(VIDEO,260,'這張投影片把目標寫成LCE−λreg LCS，這裡的LCS指cosine相似度。')+
 p('想把預測向量拉向正解，可以提高cosine相似度。投影片直接在交叉熵後減去λreg乘cosine；論文則把向量損失定成1−cosine再加上去。固定λreg時，兩種寫法只差一個常數。')+
 math(r'\begin{gathered}L_{\rm paper}=-\log p_y+\lambda_r(1-c_y),\\L_{\rm slide}=-\log p_y-\lambda_r c_y,\\L_{\rm paper}-L_{\rm slide}=\lambda_r.\end{gathered}')+
 p(f'小例λreg＝0.7，更新前論文式loss為{fmt(R["E01"]["loss_before"])}，投影片式為{fmt(R["E01"]["slide_loss_before"])}。兩者差0.7，對全部可學參數的梯度相同。'),3,258,['E01'])

add('cosine-gradient-bends-the-vector','cosine的梯度，為什麼會沿方向轉動？',
 p('cosine把兩個向量都除以長度，因此先看方向。對預測向量e微分時，內積會貢獻朝向目標的項，分母中的‖e‖也會貢獻一項。兩項一起算，才是把方向拉近所需的梯度。')+
 math(r'\begin{aligned}c_v&=\frac{e^\top E_v}{\|e\|\|E_v\|},\\J_v&=\frac{E_v}{\|e\|\|E_v\|}-\frac{c_ve}{\|e\|^2}.\end{aligned}')+
 p('這裡Jᵥ是cosine對e的梯度，寫成2×1直行。正則項傳回e的訊號就是−λreg Jᵧ。程式把四個Jᵥ排成四列，形成一個4×2的Jacobian；後面融合解碼會把四個候選詞的訊號一起乘回來。'),2,240,['E01','E02'])

add('through-both-projection-layers','把梯度一路傳回兩層投影',
 p('先記住gₑ是loss對e的梯度。第二層輸入是a，所以B₂的每個元素收到「輸出梯度乘輸入座標」；回到tanh之前，再乘上1−a²。接著同樣做一次外積，得到B₁的梯度。')+
 math(r'\begin{aligned}g_a&=B_2^\top g_e,\\g_u&=g_a\odot(1-a^2),\\\nabla B_2&=g_ea^\top,\\\nabla B_1&=g_uh^\top.\end{aligned}')+
 p('兩個bias的梯度分別是gₑ與gᵤ。E01詳解把全部29個參數的初值、梯度及一次更新後的值列出；先檢查矩陣尺寸，就能確認每個外積接在哪一層。'),3,260,['E01'])

add('two-gradients-meet-at-h','辨識與向量兩路，在哪裡合流？',
 p('普通softmax頭傳回h的是Wᵀ(p−onehot(y))。向量頭傳回h的是B₁ᵀgᵤ。把兩個向量相加，才是這一步總損失對decoder狀態的要求。')+
 matrix([R['E01']['grad_h_probability'],R['E01']['grad_h_embedding'],R['E01']['grad_h_total']],
        '路徑',['h₀梯度','h₁梯度'],['機率頭','向量頭','合計'])+
 p(f'小例用學習率0.03更新兩個頭後，總loss從{fmt(R["E01"]["loss_before"])}降到{fmt(R["E01"]["loss_after"])}。完整ASR會再沿h把這份合計梯度傳進decoder及attention；這裡先把兩個輸出頭的29格完整算完。'),3,260,['E01'])

add('regularization-at-training-time','做完正則訓練，解碼仍沿原機率頭',
 frame(VIDEO,280,'投影片最後補上：解碼時只需要機率預測。向量分支已透過訓練改變共享狀態。')+
 p('第一種方法訓練時同時算交叉熵與向量目標，實際辨識時沿普通頭pφ挑選字。向量分支的作用已留在訓練出的參數裡。接下來的fused decoding會把這個分支在推論時也利用起來。'),3,278)

add('turn-all-cosines-into-probabilities','把預測向量與每個候選詞都比一次',
 frame(VIDEO,340,'向量分支把預測e與詞表每個向量算cosine，再經cosine-softmax形成第二個機率分布。')+
 p('有了e，可以依序算它和how、what、are、you的相似度。把每個cosine除以溫度τ，再做softmax，就得到q＝pθ。分母會用到整張詞表，因此某個字的機率也取決於其餘候選的分數。')+
 math(r'\begin{aligned}c_v&=\cos(e,E_v),\\q&=\operatorname{softmax}(c/\tau).\end{aligned}')+
 p('這張投影片下方印成「Minimize Cosine Similarity」；沿前頁與論文式(3)，向量正則的方向是增加正解的cosine，也就是最小化1−cosine。'),3,292,['E02'])

add('temperature-with-five-thousand-words','τ控制這張分布有多集中',
 p('cosine落在−1到1之間。除以較小的正值τ，分數差距會被放大，softmax機率也會更集中。原論文高資源設定τ＝0.1，低資源設定τ＝0.02；正式詞表有5,000個subword。')+
 p('梯度也包含1/τ。把τ改小，會同時改變機率q以及梯度的倍率；算例把兩者都重新計算。這與只在原梯度上乘一個固定倍數的結果不同，因為q本身也跟著變了。'),3,340,['E02'])

add('mix-probability-distributions','融合的是兩張機率表',
 frame(VIDEO,360,'普通頭與cosine-softmax的分布送進weighted-sum，再對合成後的分布訓練。圖中另保留向量正則路徑。')+
 math(r'm=(1-\lambda_f)p+\lambda_f q')+
 p('λf＝0.3時，每個候選字的機率都拿普通頭的70%，再加向量頭的30%。兩張表各自加總為1，這個凸組合也加總為1。λreg則是向量損失的權重；它控制的是訓練目標，和這裡的分布加權各有自己的位置。')+
 table(['分布']+C['E02']['vocabulary'],[['pφ']+R['E02']['before']['p_phi'],['pθ']+R['E02']['before']['p_theta'],['融合m']+R['E02']['before']['p_fused']]),3,350,['E02','E03'])

add('mixing-logs-changes-the-answer','先取log再平均，會得到另一種分布',
 p('拿兩張已知機率表來算，這個差異最直接。普通頭給how 0.55、what 0.25；向量頭則給how 0.15、what 0.60。機率加權時，how與what在λf＝0.4相遇，兩者都是0.39。')+
 p('若先把每格機率取log，加權後再做softmax，實際上是在把pᵥ^(1−λf)qᵥ^λf重新正規化。E03把兩種結果逐格並列，並算出各對候選的交點。原論文採前一節的線性機率混合。')+
 table(['λf','機率混合預測','log混合預測','正解what的負log'],[[x['lambda_f'],C['E03']['vocabulary'][x['prediction']],C['E03']['vocabulary'][x['log_mixture_prediction']],x['loss']] for x in R['E03']['sweep']]),3,360,['E03'])

add('fusion-keeps-the-vector-objective','融合版的loss仍含向量正則',
 p('融合版用−log mᵧ訓練正確詞，並保留λreg(1−cosine)這一項。於是向量頭會收到兩條訊號：一條來自融合機率，一條來自正解向量的方向。')+
 math(r'L=-\log m_y+\lambda_r(1-c_y)')+
 p('原片360秒的上方標成「Maximize Cross Entropy」。依原論文式(7)，此處的目標是最小化−log mᵧ；增加正解機率會降低它。小例與後面的所有更新都沿這個明確的目標計算。'),3,360,['E02'])

add('responsibility-of-each-branch','正解機率裡，兩個分支各貢獻多少？',
 p('要對−log mᵧ微分，先看正解那一格。普通頭提供(1−λf)pᵧ，向量頭提供λf qᵧ；各自除以合成後的mᵧ，得到兩個責任權重rφ與rθ。它們加起來等於1。')+
 math(r'\begin{aligned}r_\phi&=\frac{(1-\lambda_f)p_y}{m_y},\\r_\theta&=\frac{\lambda_fq_y}{m_y}.\end{aligned}')+
 table(['量','值'],[['rφ',R['E02']['responsibility_phi']],['rθ',R['E02']['responsibility_theta']]])+
 p('因此普通logits的梯度是rφ(p−onehot(y))；cosine分數的交叉熵梯度是rθ(q−onehot(y))/τ。再把後者經Jacobian傳回e，與正則梯度相加，就能沿兩層投影往回走。'),3,360,['E02'])

add('one-fused-step-in-full','實際做一次融合版更新',
 p('E02沿用E01的全部初值，只換成融合目標。下面先把向量頭收到的兩份梯度和總和放在一起，再到詳解看它們如何影響B₂、B₁和bias。')+
 matrix([R['E02']['grad_embedding_ce'],R['E02']['grad_embedding_regularizer'],R['E02']['grad_embedding_total']],
        '來源',['e₀梯度','e₁梯度'],['融合機率','向量正則','合計'])+
 p(f'本步融合loss為{fmt(R["E02"]["loss_before"])}，29個參數更新後為{fmt(R["E02"]["loss_after"])}。兩本Notebook保留每個中間量與更新後機率；改λf、τ或λreg時，也能看到兩條路各自如何改變。'),3,380,['E02'])

add('autoregressive-search-with-beam','每一步的機率，最後要組成一句話',
 p('decoder按順序產生字，每一步的分布都依賴已保留的前文。原論文用beam size 20解碼：保留多個候選prefix，各自擴展後再依累積分數篩選。模型的選擇依clean development set的WER；表格報告不同隨機初值的平均WER。')+
 p('小例把詞表縮成A、B、C，固定輸出兩步，完整句子只有九種。每個prefix的第二步分布都明列出來，這樣可以直接比較beam 1、2、3與全部枚舉的結果。'),3,None,['E04'])

add('all-nine-paths-and-pruning','先弱後強的句子，可能在第一步就被刪掉',
 p('預設例中，C開頭的第一步分數較低；但C之後，A的條件機率很高。把兩步和外部LM分數完整相加，最佳句是C A。beam 1與2在第一步已丟掉C，後面就只剩A、B開頭的句子可選。')+
 table(['beam寬','保留後的最佳句','等於完整枚舉'],[[x['width'],' '.join(C['E04']['vocabulary'][i] for i in x['winner']),'是' if x['equals_exhaustive'] else '否'] for x in R['E04']['beams']])+
 p('改參數版提高C開頭在LM中的機率，並調整融合權重，這次beam 2就能保留C並找到C A。E04詳解逐輪列出候選、總分與留下的路徑；兩種結果都能用同一套規則重算。'),3,None,['E04'])

add('external-language-model-alongside-fusion','外部RNN-LM還有自己的分數',
 p('論文另外訓練RNN語言模型，使用的文字語料與詞向量相同，並在解碼時共同計分。原表以「w/ LM」分開列出。向量分支的q來自目前ASR狀態h；外部LM則依文字prefix給下一個詞的機率。')+
 p('E04明訂一個可完整列舉的shallow-fusion小例：每步累加log mᵥ＋μ log pLM(v)。這個分數越大越好；exp(總分)用來畫圖時保留原值，所有九條路徑都使用同一個μ。'),3,480,['E04'])

add('four-sixty-plus-five-hundred','460＋500與100＋360：資料從哪裡進來？',
 frame(VIDEO,420,'投影片列出100／460小時的成對聲音、其餘逐字稿作額外文字，以及CNN、LSTM、subword與兩個權重。')+
 table(['設定','有聲音及逐字稿','額外只有文字','文字訓練總量'],[['高資源','460小時','500小時錄音的逐字稿','960小時錄音的逐字稿'],['低資源','100小時','360小時錄音的逐字稿','460小時錄音的逐字稿']])+
 p('口述與投影片強調額外的500或360小時文字；論文寫的是文字總量960或460小時。兩個數字沿這張加總表就能對上。額外部分加入的是逐字稿，ASR配對聲音仍分別使用460或100小時。'),3,383)

add('the-full-acoustic-model-settings','把正式設定補齊：5,000個subword與兩種溫度',
 table(['元件或設定','原論文內容'],[
 ['encoder','4層CNN＋5層雙向LSTM；每方向hidden size 512'],['decoder','1層LSTM，hidden size 512，location-aware attention'],
 ['普通輸出頭','一層線性轉換＋softmax'],['詞向量投影','兩層fully connected'],['詞表','5,000個subword'],['FastText向量','256維，Skip-gram或CBOW'],
 ['BERT','預訓練12層，於LibriSpeech文字微調，對每個token取各層表示的平均'],['高資源','λreg＝10，τ＝0.1，λf＝0.1'],
 ['低資源','τ＝0.02，encoder在訓練時另有CTC多任務目標，測試時不使用CTC輸出'],['解碼與選模','beam size 20；以clean dev WER選模']])+
 p('投影片把λreg＝10、λfusion＝0.1列為共同設定；論文在高資源段明列這兩個值，低資源段另外說明溫度與CTC。Notebook使用明列的小型參數，讓全部矩陣能在頁面內讀完。'),3,420)

add('skipgram-cbow-and-contextual-bert','同一個字的目標，可以固定，也可以跟著上下文變',
 p('Skip-gram和CBOW為詞表提供固定的向量；此研究用FastText取得subword的256維表示。BERT則把完整文字上下文帶進每個token的表示，作者先在LibriSpeech文字上微調，再取各層表示的平均作為向量正則目標。')+
 p('因此，同樣是在預測一個連續向量，目標裡能帶入的資訊仍取決於預訓練方法。報告後面的實驗把其他架構固定，對照這三種詞向量的辨識結果。'),3,500)

add('bert-targets-and-future-context','BERT在這裡用完整逐字稿提供訓練目標',
 p('訓練時已有完整正確逐字稿，BERT可以看到前後文字，再為正確token提供目標表示。自迴歸解碼時，未來詞還沒有產生。原論文因此只把BERT用於正則訓練，融合實驗則使用固定詞表的Skip-gram向量。')+
 p('這個設定也解釋原表為什麼有BERT regularization一列，卻沒有BERT fused decoding一列。閱讀程式或設計延伸時，要先決定每個候選字的向量在當下可用哪些上下文，再定義它的計分方式。'),4,500)

add('high-resource-slide-results','先看報告中的16格高資源結果',
 frame(VIDEO,440,'原片以一位小數列出高資源clean Dev/Test，左半沒有外部LM，右半有LM。')+
 table(['方法','Dev','Test','LM Dev','LM Test'],[['Seq2seq ASR',13.4,14.3,11.2,12.4],['Skip-gram正則',12.2,12.8,10.8,11.6],['CBOW正則',12.7,13.1,11.5,12.2],['BERT正則',11.8,12.8,10.6,11.8]])+
 p('每格是WER百分比，越低越好。這張投影片取的是論文的clean欄位；下一節把other欄位與fusion那一列也補齊。'),4,440,['E05'])

add('all-forty-high-resource-values','回到原表，讀完五列與八個欄位',
 paper_figure(PAPER,4,'原論文Table 1保留兩位小數及clean／other各組結果；同頁Table 2另列低資源與半監督方法比較。')+
 table(['方法']+C['E05']['high']['columns'],[[name]+values for name,values in C['E05']['high']['rows'].items()])+
 p('Skip-gram正則在這八個欄位都比baseline低。加上fusion後，部分欄位再下降、部分上升，例如clean Test從12.78到13.06；有LM的other Test則從38.13到38.00。作者把fusion較清楚的額外增益留到低資源實驗討論。'),4,440,['E05'])

add('rounding-and-relative-improvement','12.8與12.8之下，還有原表的差異',
 frame(VIDEO,500,'講者把三種詞向量的clean Dev/Test框在一起，說明詞向量演算法的選擇會影響結果。')+
 p('投影片上，Skip-gram與BERT的Test都四捨五入成12.8。原表分別是12.78與12.82；這一欄Skip-gram稍低。BERT在其他多個欄位較低，所以作者以整體趨勢描述它的效果。')+
 p('「約10%改善」指相對錯誤減少。以clean Test的baseline 14.28與Skip-gram 12.78計算，減少1.50個百分點；相對減少是1.50÷14.28，約10.50%。E05同時列這兩個量，方便讀不同論文的表。'),4,480,['E05'])

add('regularization-and-lm-together','加上LM之後，還剩多少空間？',
 frame(VIDEO,480,'這一步先比較baseline加LM的11.2／12.4，與BERT正則但未加LM的11.8／12.8。')+
 frame(VIDEO,520,'再沿BERT那一列看從沒有LM到加入LM：11.8／12.8變成10.6／11.8。')+
 p('講者用這兩次框選說明：詞向量正則本身已帶來一部分文字資訊，而外部LM還能再改善結果。以論文精確值看，baseline clean Test加LM從14.28到12.37；BERT正則從12.82到11.79。原論文將增益的重疊解讀為部分語意資訊與語言模型功能重疊。')+
 p('比較時沿同一欄與同一方法走。比如CBOW在有LM的other Test為39.59，高於baseline的38.96；這一格反映這種詞向量在該設定下的結果。完整表讓每個結論都能回到實際欄位。'),4,520,['E05'])

add('low-resource-three-methods','只剩100小時聲音時，fusion多帶來一步',
 frame(VIDEO,540,'低資源表依序列baseline、詞向量正則、再加fusion，並各自比較有無外部LM。')+
 table(['方法']+C['E05']['low']['columns'],[[name]+values for name,values in C['E05']['low']['rows'].items()])+
 p('沒有LM的Test依序為22.3、21.5、21.2；有LM時依序為19.9、19.3、19.1。這四個欄位中，fusion都比只有正則再低一點。原文敘述這項增益時把行號寫成(b)對(a)，依表格方法名稱，這一步實際比較的是(c)對(b)。'),4,540,['E05'])

add('one-percentage-point-in-the-slide','原片說的1%，落在什麼單位？',
 frame(VIDEO,580,'紅框比較baseline與fusion的Dev/Test；投影片以約1%描述低資源改善。')+
 frame(VIDEO,600,'最後一個框選沿fusion那列，比較加入外部LM後的18.2／19.1。')+
 p('低資源Test從22.3%到21.2%，差1.1個百分點，相對錯誤減少約4.93%。若只看在正則上加fusion，則是21.5%到21.2%，差0.3個百分點，約1.40%相對減少。把比較起點寫出來，兩個數字就各有清楚的意義。'),4,580,['E05'])

add('comparison-with-semisupervised-methods','把原表另外三種方法也放回來',
 table(['方法','Dev','Test','LM Dev','LM Test'],[['baseline',21.7,22.3,19.1,19.9],['正則',20.4,21.5,18.5,19.3],['fusion',20.2,21.2,18.2,19.1],['Back-translation',23.5,23.6,21.6,22.0],['Criticizing-LM',19.1,19.2,17.1,17.3],['Semi-ASR w/ TTS','—',17.9,'—',17.0]])+
 p('原論文把先前半監督研究的數字一起列出。此表中的詞向量方法比back-translation低，Criticizing-LM與Semi-ASR w/ TTS的Test又更低。作者強調的另一個軸是成本：那些方法另訓練TTS或discriminator；本方法額外學一個小型向量投影，預訓練詞向量約占其總訓練時間的2%。'),4)

add('count-the-added-head','把「小型投影」換成實際參數數',
 p('普通字分類頭有V(H＋1)個參數。向量頭若中間寬度為Q、輸出D維，則增加Q(H＋1)＋D(Q＋1)個參數。固定詞表另外存V×D個數值。')+
 table(['項目','本例值'],[['普通頭參數',R['E06']['ordinary_head_parameters']],['新增向量頭參數',R['E06']['extra_trainable_parameters']],['固定詞表數值',R['E06']['fixed_table_scalars']],['固定詞表MiB（float32）',R['E06']['fixed_table_MiB']]])+
 p('這裡代入H＝512、D＝256、V＝5000，並為演算明訂中間寬度Q＝256。融合沿用這兩個頭，沒有再增加可學參數；推論時會多算向量頭與整張詞表的cosine。E06另外列出dense矩陣乘加次數，把參數量、儲存量和每步計算分開讀。'),3,640,['E06'])

add('follow-the-authors-code-entry','從作者程式入口走完資料到WER',
 frame(VIDEO,660,'原片最後提供作者程式碼的QR入口；原論文第一頁腳註列出同一個GitHub專案。')+
 p('<a href="https://github.com/Alexander-H-Liu/End-to-end-ASR-Pytorch">作者GitHub專案</a>的README依序列出：先建立字元／詞／subword詞表，再用YAML指定模型及資料，訓練ASR或外部LM，最後切到測試模式產生辨識稿與beam候選。')+
 p('測試結果中的output.csv存最佳辨識稿，beam.csv存候選；eval.py再計算WER/CER。作者也要求以這個測試流程取得最後結果，訓練日誌上的error rate留作訓練過程觀察。')+
 p('<a href="sources/code/asr-embedding-2020/README.md">閱讀已保存README</a>。本講義的兩本Notebook則從小型輸入直接跑完六個例子，包含所有29個頭部參數、九條候選句與改參數後的結果。'),1,660)

add('two-ways-to-use-the-same-text','帶著兩條路徑，再看一次報告結尾',
 frame(VIDEO,640,'報告結尾將方法整理成詞向量正則、額外文字、較小訓練開銷，以及與既有解碼方法相容。')+
 p('現在可以把整篇研究沿資料走一遍：純文字先形成詞向量；配對語音把decoder訓練到能同時認字、預測正解向量；要把向量也用於解碼，就對整張詞表算cosine-softmax，再與普通機率頭加權。最後用完整句子的WER比較不同詞向量、資料量與LM設定。')+
 p('和前一篇翻譯研究接起來看，共同的做法是把文字學到的向量空間帶進聲音模型。本篇的ASR保留普通機率頭，並研究正則與融合兩種用法；前一篇的三角翻譯模型則用詞向量目標改變其中的來源辨識支路。'),4,603)

add('six-embedding-walkthroughs','六個例子，從一格機率走到一整句',
 table(['例子','可以追的完整過程'],[['E01','普通CE＋cosine正則、兩層tanh投影與29參數更新'],['E02','機率融合、兩分支責任權重與完整梯度'],['E03','機率／log機率混合、所有候選交點與正解loss'],['E04','全部九條兩步路徑、外部LM、三種beam寬'],['E05','原表WER的百分點與相對改善'],['E06','新增參數、固定詞表儲存與dense乘加']])+
 p('每題先給完整輸入，再列中間量與答案。兩本Notebook分別對應預設與改參數設定；可以先沿預設表看懂一輪，再改一個權重或一個條件機率，觀察整條計算如何改變。'),3,None,['E01','E02','E03','E04','E05','E06'])

save(f'sources/notes/{P}-asr-embedding-body.json',BODY)
print(json.dumps({'lesson_id':LID,'sections':len(BODY),'figures':sum(s['html'].count('<figure>') for s in BODY)},ensure_ascii=False))
