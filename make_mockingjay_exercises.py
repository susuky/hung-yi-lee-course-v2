from mockingjay_common import *
import random
Q=[]
def q(sid,question,options):Q.append((sid,question,options))
q('learn-from-speech-before-labels','Mockingjay 的 masked acoustic modeling 預訓練，直接拿什麼當重建答案？',[
('被選中位置原本的乾淨聲學特徵。','原始錄音先保留乾淨特徵，受破壞版本作輸入，乾淨版本作重建目標。',True),
('人工逐字稿中的下一個字。','這是文字目標；本篇的預訓練重建連續聲學特徵。',False),
('下游說話者的身分編號。','說話者編號用在下游分類，不是聲學重建目標。',False),
('每句的情感正負標籤。','情感標籤用在 MOSEI 下游分類。',False)])
q('future-prediction-and-current-frame','依這場分享，Mockingjay 與 CPC／APC 的核心資訊流差別是什麼？',[
('Mockingjay 用左右上下文重建選中位置的當前影格。','CPC／APC 由過去上下文預測未來；Mockingjay 補回當前的選中位置。',True),
('Mockingjay 只能看當前位置左側。','原模型使用雙向 encoder，允許左右有效位置提供上下文。',False),
('APC 以左右上下文重建同位置，Mockingjay 才預測下一格。','這把本片兩條方法的預測方向對調了。',False),
('三種方法都必須先將錄音轉成文字詞元。','本片介紹的三種語音表示方法可從聲學訊號或特徵學習。',False)])
q('walk-through-c-f-g-i','原圖清零 C、F、G、I 後，每個時間位置都有 encoder 表示。重建 loss 直接在哪些輸出位置計算？',[
('C、F、G、I。','選中集合決定重建計分位置；圖中的四個 prediction head 對應這四格。',True),
('A 到 K 全部位置。','原圖的 loss 只接在選中位置，其他位置仍能提供上下文。',False),
('只在 K，因為它是最後一格。','這是逐位置重建；沒有把全部 loss 集中在最後一格。',False),
('只在沒有被清零的 A、B、D、E、H、J、K。','乾淨上下文提供線索，重建目標接在選中的缺口。',False)])
q('selected-frame-l1','兩個選中位置各有兩維，絕對誤差為 0.2、0.3、0.1、0.4。以所有四個數值的平均定義 L1，loss 是多少？',[
('0.25。','四個誤差相加為1.0，除以4得到0.25。',True),
('1.0。','1.0 是總和，題目要求平均。',False),
('0.5。','除以兩個位置後還需處理每格兩維；本題分母是4。',False),
('0.075。','0.075 是這四個誤差的平方平均，題目要求絕對值平均。',False)])
q('one-draw-for-the-whole-utterance','已知同一句的兩個位置都入選，依原片整句共用的 80／10／10 分支，它們同時走清零分支的機率是多少？',[
('0.8。','整句只抽一次分支，抽到清零時兩格一起清零。',True),
('0.64。','0.8² 對應兩個位置各自獨立抽分支。',False),
('0.15。','0.15 是選取位置的設定；題目已給定兩格都入選。',False),
('0.12。','0.15×0.8 是單格入選且清零的邊際機率。',False)])
q('one-draw-for-the-whole-utterance','一個 utterance 抽到最後 10%「保持原值」分支時，已選中位置的重建 loss 怎麼處理？',[
('仍以原始答案計分。','選中集合仍是 loss mask；保持原值改的是輸入操作。',True),
('整句完全不計 loss。','原方法仍在選中格訓練重建。',False),
('把答案也改成零。','原始乾淨特徵始終保留作答案。',False),
('改算情感分類 loss。','分支選擇只處理聲學輸入，不會更換成下游任務。',False)])
q('dynamic-mask-on-each-visit','Dynamic masking 對同一句訓練錄音的做法是什麼？',[
('每次送進模型時重新抽遮罩配置。','同一句可以在不同訪問時補回不同缺口。',True),
('資料前處理時抽一次，以後固定。','這是靜態遮罩配置。',False),
('每次把標籤改成另一個說話者。','動態的是聲學遮罩，不是下游標籤。',False),
('每次一定遮住整句。','選取比例仍由設定決定，原文為約15%。',False)])
q('eighty-mel-plus-delta','原片 160 維輸入特徵由哪些部分組成？',[
('80 維 Mel 加 80 維一階差分。','原圖與 audio.py 的 num_mels、delta 設定對得上。',True),
('160 個文字詞元的 one-hot。','這裡每格是連續聲學特徵，沒有這個詞彙維度。',False),
('80 維 Mel 加 80 位說話者標籤。','後80維是時間差分特徵。',False),
('40 維 Mel 加一階與二階差分，共160維。','40×3=120，而且此舊設定沒有追加二階差分。',False)])
q('stack-three-consecutive-frames','依舊 down_sample_frames，11 格、每格 2 維，R=3，輸出形狀與尾端處理為何？',[
('3×6，最後2格截斷。','保留floor(11/3)×3=9格，再把每三格接成6維。',True),
('4×6，自動補一格零。','這份舊函式採尾端截斷，沒有這個補零步驟。',False),
('3×2，對每三格平均。','方法是串接數值，不是平均。',False),
('11×6，保留原時間長度。','堆疊會把時間軸縮短為3格。',False)])
q('mask-a-contiguous-span','為什麼作者加入連續遮罩？',[
('把缺口拉長，促使模型使用較大範圍的上下文。','語音局部平滑，狹小缺口可能僅靠近鄰就容易重建。',True),
('讓重建答案變成說話者標籤。','重建目標仍是聲學特徵。',False),
('把 encoder 改成只能看未來。','連續遮罩改變輸入缺口，encoder 仍雙向。',False),
('直接把每個 hidden 向量壓成一個整數。','這不是量化步驟。',False)])
q('padding-mask-and-zero-frame','哪個位置應在 attention 中依句長排除？',[
('為了對齊 batch 長度而補出的 padding 位置。','padding 不是實際語音位置；原句內的聲學零格仍可有表示與重建目標。',True),
('所有被清零但屬於原句的位置。','這些是需要重建的有效時間格。',False),
('所有沒有入選重建的位置。','它們是模型利用的上下文。',False),
('所有出現在 query 右側的位置。','這是 causal mask，原模型允許雙向上下文。',False)])
q('base-and-large-change-four-settings','依論文 Table 1，Large 的輸入與重建目標是哪一組？',[
('輸入 Mel，重建 Linear spectrogram。','兩個模型都輸入Mel；Large把重建目標改成Linear。',True),
('輸入 Linear，重建 Mel。','這把輸入與目標對調了。',False),
('輸入文字，重建說話者編號。','原表的目標是聲學頻譜。',False),
('輸入與目標都是文字詞元。','此研究直接處理連續語音特徵。',False)])
q('encoder-block-and-reconstruction-head','hidden dimension=768、attention heads=12，標準平均分頭時每頭寬度是多少？',[
('64。','768÷12=64。',True),
('12。','12 是頭的數量。',False),
('3072。','3072 是 FFN 中間維度。',False),
('768。','768 是所有頭串接後的 hidden 寬度。',False)])
q('count-parameters-and-attention-work','固定一頭，將 token 數由900縮為300，完整 self-attention 的 score 矩陣格數變成原來多少？',[
('1/9。','300²/900²=1/9。',True),
('1/3。','1/3 是序列長度比例，score 矩陣有兩個時間軸。',False),
('3倍。','序列變短，score格數隨平方下降。',False),
('保持相同。','head width不變，但兩個token軸已縮短。',False)])
q('five-hundred-thousand-pretrain-steps','原文預訓練共500,000步，前7% warmup。暖身步數是多少？',[
('35,000。','500,000×0.07=35,000。',True),
('350,000。','這使用了0.7，並非題目中的7%。',False),
('50,000。','50k是原片估計的兩epochs微調步數。',False),
('3,500。','這把7%再縮小了十倍。',False)])
q('weighted-sum-of-all-layers','Large-WS 的下游訓練，哪些量可以隨標籤更新？',[
('跨層混合權重與下游分類器，encoder固定。','WS從凍結的多層表示學習任務需要的混合方式。',True),
('只更新原預訓練 reconstruction head。','下游分類使用hidden表示，不接這個聲學重建head。',False),
('所有encoder參數都必定一起更新。','這描述fine-tuning，原WS接法固定encoder。',False),
('所有量都固定。','新的分類器與混合權重仍需由標籤訓練。',False)])
q('raw-and-normalized-layer-weights','直接係數(0.5,0.2,0.3)，與以ln(0.5),ln(0.2),ln(0.3)為logits的softmax權重，在首次forward有何關係？',[
('混合權重相同；普通SGD後通常不同。','初始softmax還原同一分布，但兩種參數化的梯度不同。',True),
('首次權重就必定不同。','三個係數總和為1，softmax(log α)=α。',False),
('每一步更新後都必定相同。','softmax支路還要乘softmax Jacobian。',False),
('softmax會把三個權重都改成1/3。','只有三個logits相同時才得到均勻權重。',False)])
q('fine-tune-both-encoder-and-head','Base-FT2 中的 FT2 指哪個流程？',[
('預訓練Base後，encoder與新下游head一起微調2個epochs。','原片估計這段約50k步；先前預訓練另有500k步。',True),
('只預訓練2次梯度更新。','2指下游epochs，不是預訓練更新次數。',False),
('固定encoder，只將最後兩層平均。','這不是FT2的微調流程。',False),
('只訓練重建head兩層。','FT2接的是下游分類head，encoder也更新。',False)])
q('seventy-two-phone-classes','原片三個下游任務的類別數是哪一組？',[
('Phone72、speaker63、sentiment2。','640與660秒原圖明列這三個數字，情感資料集是MOSEI。',True),
('Phone73、speaker63、sentiment2。','原圖與paper寫72；73出現在自動轉錄的誤辨識。',False),
('Phone72、speaker100、sentiment2。','100是該說話者實驗選定子集的小時數。',False),
('Phone72、speaker63、sentiment7。','原片的情感設定明列二分類。',False)])
q('choose-the-representation-for-the-task','依原片六列、三欄的比較表（Mel、Base、Large、Large-WS、Base-FT2、APC），Phone、Speaker、Sentiment 的最高方法依序為何？',[
('Base-FT2、Base-FT2、Large-WS。','原片三欄最高分依序為 84.3、98.1、71.1；論文 Table 2 的後兩欄原值為 98.05、71.05。',True),
('Large、Large、Large。','Large高於Base，但表中還有FT2與WS。',False),
('APC、APC、APC。','APC phone74.1很強，仍低於FT2的84.3；另外兩欄也非最高。',False),
('Base-FT2、Large-WS、Base-FT2。','這把speaker與sentiment的最佳接法對調了。',False)])
q('six-label-budgets','0.36小時占360小時的多少，並相當於幾分鐘？',[
('0.1%，21.6分鐘。','0.36/360=0.001=0.1%；0.36×60=21.6。',True),
('1%，21.6分鐘。','分鐘正確，比例多了十倍。',False),
('0.1%，0.216分鐘。','小時轉分鐘要乘60。',False),
('10%，36分鐘。','兩個換算都與原始時數不符。',False)])
q('large-does-not-win-every-column','在3.6h，Base57.7、Large55.5；在1.8h，Base54.8、Large52.1。哪個讀法符合這四個數字？',[
('這兩個預算下Base分別高2.2、2.7個百分點。','逐欄相減得到57.7−55.5=2.2、54.8−52.1=2.7。',True),
('Large在兩欄都較高，因層數更多。','直接讀數字，兩欄都是Base較高。',False),
('兩種模型完全同分。','兩組差值都非零。',False),
('由這四格可算出層數是唯一造成差異的原因。','Base與Large還同時更換重建目標、R與C設定。',False)])
q('weighted-sum-gains-five-point-seven-five','Large-WS−Large的六個差值為5.6、4.5、4.1、6.5、7.6、6.2。其平均應如何寫？',[
('5.75個百分點。','總和34.5除以6=5.75，這裡相減的是accuracy百分數。',True),
('5.75%的相對錯誤率下降。','相對錯誤率下降還需除以各欄原錯誤率。',False),
('34.5個百分點的平均。','34.5是六個差值的總和。',False),
('0.575個百分點。','這把平均值縮小了十倍。',False)])
q('fine-tune-with-twenty-one-minutes','Base-FT2用0.36h標籤得57.9%，Mel用360h標籤得49.1%。這個跨預算對照的accuracy差與預訓練資料設定為何？',[
('差8.8個百分點；Mockingjay預訓練仍使用360h無標註語音。','57.9−49.1=8.8，0.36h是下游標註預算。',True),
('差22.7個百分點；預訓練也只用了0.36h。','22.7是FT2與Mel同在0.36h的差值，且預訓練仍為360h。',False),
('差3.7個百分點；使用Large-WS。','這是52.8−49.1的另一個對照。',False),
('差8.8個百分點；所有360h語音都有人工音素標籤參與預訓練。','差值正確，masked acoustic pretraining使用聲學重建目標。',False)])
if __name__=='__main__':
 body=json.loads((ROOT/f'sources/notes/{P}-mockingjay-body.json').read_text())
 byid={x['id']:x for x in body};out=[]
 for i,(sid,question,options) in enumerate(Q,1):
  options=list(options);random.Random(20200503+i).shuffle(options);answer=next(j for j,x in enumerate(options) if x[2])
  out.append({'id':f'mockingjay-q{i:02d}','question':question,'options':[x[0] for x in options],'answer':answer,
   'explanation':options[answer][1],'option_explanations':[x[1] for x in options],'section_id':sid,'source_refs':byid[sid]['source_refs']})
 save(f'sources/notes/{P}-mockingjay-exercises.json',out)
 print(len(out),'questions',sum(len(x['option_explanations']) for x in out),'option feedback')
