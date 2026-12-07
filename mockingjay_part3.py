from mockingjay_common import *
def build():
 s=[]
 d=json.loads((ROOT/'assets/labs/conference_asr_separation_2020/mockingjay/results-default.json').read_text())
 src=json.loads((ROOT/f'sources/notes/{P}-mockingjay-original-tables.json').read_text())
 acc=src['phone_accuracy'];hours=src['phone_hours']
 def add(*a,**k):s.append(section(*a,**k))
 add('six-label-budgets','六個標註量，從 360 小時縮到 21.6 分鐘',
 p('低資源實驗保持原先預訓練好的表示，逐步減少下游 phone classifier 能使用的標註資料。橫軸由左往右是 360、45、18、3.6、1.8、0.36 小時。圖上的點等距排版，時數並非等差變化。')+
 table(['標註小時','占360小時','分鐘'],[[h,f'{h/360*100:g}%',h*60] for h in hours])+
 frame(760,'第一個動畫階段只畫 Mel 的六點；橫軸每個數字都對應一份下游標註預算。')+
 p('0.36 小時是 21.6 分鐘，也是完整 360 小時的 0.1%。每一個預算都要重新依該條件訓練下游模型，再在相同 test-clean 上讀 accuracy。'),[4],760,['J06'])
 add('base-above-mel-at-every-budget','Base 在六種標註量都高於 Mel',
 p('加入 Base 後，先逐點比較同一個時數。完整標註量的差距是 60.9−49.1=11.8 個百分點；最少標註量的差距是 45.1−35.2=9.9 個百分點。六個條件都往同一方向。')+
 table(['標註小時','Mel','Base','Base−Mel'],[[h,m,b,b-m] for h,m,b in zip(hours,acc['Mel'],acc['Base'])])+
 frame(780,'第二個動畫階段加入綠色 Base；每個綠點都高於同標註量的藍點。'),[4],780,['J06'])
 add('large-does-not-win-every-column','在 3.6 與 1.8 小時，Base 高於 Large',
 p('這張轉場把 Large 加進來。原圖下方寫 Mel&lt;Base&lt;Large；逐格看數字，有兩個值得保留的例外：3.6 小時時 Base=57.7、Large=55.5；1.8 小時時 Base=54.8、Large=52.1。')+
 frame(790,'在 3.6 與 1.8 小時這兩個條件，綠色 Base 高於黃色 Large。',True)+
 table(['標註小時','Base','Large','Large−Base'],[[h,b,l,l-b] for h,b,l in zip(hours,acc['Base'],acc['Large'])])+
 p('Base 與 Large 同時改了層數、重建目標、R 與 C，所以這份表呈現的是整組設定的結果。若要追問是哪項設計造成交會，可在固定其他設定的條件下安排新的消融比較。'),[3,4],790,['J06'])
 add('weighted-sum-gains-five-point-seven-five','平均 5.75，算的是六個百分點差值',
 p('Large-WS 在六個標註量都高於 Large。把六個 accuracy 差值相加，再除以六，就得到原片寫的平均提升 5.75。')+
 table(['標註小時','Large','Large-WS','差值（百分點）'],[[h,l,w,w-l] for h,l,w in zip(hours,acc['Large'],acc['LargeWS'])])+
 p('六個差值是 5.6、4.5、4.1、6.5、7.6、6.2，加總 34.5，平均為 5.75 個百分點。若想改算相對錯誤率下降，要另用「差值÷原錯誤率」；J06 同時列出這兩種欄位。')+
 frame(800,'第四個動畫階段加入 Large-WS，並標出 avg 5.75% improvement；講義依原數值明寫為百分點。'),[4],800,['J06'])
 add('frozen-ws-with-point-one-percent-labels','凍結的 Large-WS，用 0.1% 標籤超過 Mel 全量標籤',
 p('這次比較跨了兩個橫軸位置：Large-WS 在 0.36 小時得到 52.8%，Mel 在 360 小時得到 49.1%。差距是 3.7 個百分點，標註小時數則相差 1,000 倍。')+
 frame(820,'箭頭從 Mel 的360小時49.1，連到 Large-WS 的0.36小時52.8；兩端使用不同標註量。')+
 p('Large-WS 的 encoder 在下游訓練中固定，會學習的是跨層混合與 classifier。這使它成為一個清楚的例子：無標註語音預訓練得到的表示，能讓後續標籤更有效率。'),[3,4],820,['J06'])
 add('two-epochs-and-five-hundred-thousand-steps','Base-FT2 的完整曲線，與 FT500 的單一點',
 p('Base-FT2 在六個標註量的 accuracy 是 84.3、82.9、79.7、72.4、68.7、57.9。原圖另外在 360 小時的位置標出 Base-FT500=88.2；這個額外點與 FT2 的 84.3 相差 3.9 個百分點。')+
 frame(840,'第五個動畫階段畫出 Base-FT2 六點；Base-FT500 只有完整標註量的88.2一點。')+
 p('原文據此說明兩個 epochs 的微調已能帶來大幅提升。表中 FT500 放在 360h 那一欄，其餘五欄保持空白。'),[3,4],840,['J06'])
 add('fine-tune-with-twenty-one-minutes','21.6 分鐘標籤，Base-FT2 得到 57.9%',
 p('在 0.36 小時條件，Base-FT2=57.9%，高於同條件的 Mel=35.2%，差 22.7 個百分點。再與 Mel 全量標籤的 49.1% 比較，差距是 8.8 個百分點。這是兩種不同標註預算的比較，表裡分開計算。')+
 table(['比較','差值'],[['FT2 0.36h − Mel 0.36h','57.9−35.2=22.7 pp'],['FT2 0.36h − Mel 360h','57.9−49.1=8.8 pp'],['標註小時比','360/0.36=1000']])+
 frame(860,'原片用箭頭將 Base-FT2 的0.36小時結果，對到 Mel 的360小時結果。'),[4],860,['J06'])
 add('apc-at-full-and-low-resource','APC 在完整標註量很強，少標籤時曲線降得更快',
 p('完整標註量時，APC=74.1%，高於 Base、Large 與 Large-WS 的凍結表示結果。到 0.36 小時時，APC 下降到 26.6%，而 Mel 為 35.2%。原片的最後一張結果圖正是在提醒讀者看這個預算依賴。')+
 frame(874,'灰色 APC 在完整標註量達 74.1%，到 0.36 小時降至 26.6%；六個標註預算的結果一併列出。',True)+
 p('APC 從完整標註到最少標註相差 47.5 個百分點。這份實驗說明在作者的下游分類設定中，各種表示對標註量的敏感程度不同；選表示時可以直接比較你實際能取得的標註預算那一欄。'),[4],874,['J06'])
 add('all-thirty-six-phone-values','六種方法、六個標註量：完整數字表',
 p('以下收齊原圖的 36 個 phone accuracy，單位是百分比。所有值都由 Figure 3 與原片數字標籤逐項讀取。')+
 table(['方法']+[f'{h:g}h' for h in hours],[[k]+v for k,v in acc.items()])+
 paper(4,'論文第4頁同時包含完整 Figure 3、Table 2、三項下游任務設定與結論。')+
 p('J06 可把 baseline 從 Mel 改成 APC，逐格重算百分點差、相對錯誤率下降與完整到低資源的落差。原圖數字保留原樣，計算欄位由程式產生。'),[4],874,['J06'])
 add('where-the-unlabeled-hours-enter','無標註時數與下游標註時數，分開列預算',
 p('這個低資源實驗減少的是下游音素標籤。Mockingjay 預訓練仍用 train-clean-360 的無標註聲學特徵。把資料預算寫成兩欄就很清楚：預訓練語音 360 小時；下游標註依條件為 360 到 0.36 小時。')+
 p('想規劃自己的實驗，可以固定無標註語音集合，逐步增加標籤；也可以固定標籤，改變預訓練語音的量或領域。這兩種安排回答的是不同的實驗變因，讀結果時依表上的兩個預算欄判讀即可。'),[3,4],860)
 add('legacy-start-indices-and-loss-indices','直接展開舊程式：蓋住的格與計分的格',
 p('舊 mam.py 先決定起點，再用 chosen_index+i 延伸連續遮罩；設定 loss 時則只有 mask_label[chosen_index]=1。J01 用 40 格、C=3、比例0.15與起點1、2，把這段程式攤平。')+
 table(['項目','結果'],[['起點數','floor(40×0.15/3)=2'],['第一段遮罩','1,2,3'],['第二段遮罩','2,3,4'],['真正被蓋住的聯集','1,2,3,4（4格）'],['loss標記','1,2（2格）'],['被蓋比例','4/40=10%'],['被計分比例','2/40=5%']])+
 p('這個例子也讓重疊效應看得見：兩個起點的連續區間可以重疊，所以被蓋住的格數要算聯集。正文前面的公式用 M 泛指實際計分位置；照舊程式執行時，就由 mask_label 定出 M。詳解保留完整 original、zero、replace、loss mask 四列。'),[2,3],None,['J01'],['utility/mam.py','mockingjay/model.py'])
 add('extract-last-or-all-layers','實際取表示：all_layers 與 tile 怎麼選？',
 p('官方 example_extract.py 用形狀 (3,800,160) 的張量示範：batch=3、每筆800格、每格160維。all_layers=True 回傳各 encoder 層，False 取最後一層；tile 控制是否把堆疊後表示展回較細的時間軸。')+
 table(['設定','輸出軸'],[['all_layers=True','batch × layers × time × hidden'],['all_layers=False','batch × time × hidden'],['tile=False','time=floor(T/R)'],['tile=True','沿原實作展回保留的原始時間格']])+
 p('R=3 時800不能整除3，downsample先保留798格，再得到266個時間位置。下游程式也處理了這種尾端長度差：將特徵與逐格標籤裁到共同長度。設定與可執行路徑比 README 裡兩個互換的變數解釋更直接；hidden_size 對應768，downsample_rate 對應堆疊倍率3。'),[2,3],None,(),['README.md','example_extract.py','utility/mam.py','downstream/model.py','mockingjay/solver.py'])
 add('paper-settings-and-legacy-example-settings','讀原論文與舊設定檔時，把採用值寫在旁邊',
 p('原始庫首頁將自己標為論文初發表時的 legacy implementation，並連到後續的 S3PRL。講義保存這份舊碼，是為了對照這場分享的資料處理與模型接線。')+
 p('兩個地方最值得附上採用值：Large YAML 的 mask_consecutive=1 是在 R=3 堆疊後的索引；example_finetune.py 的 warmup_proportion 寫0.7，而論文預訓練的暖身比例是0.07。Notebook 的 J05 依原文預訓練比例畫連續時程，微調小例 J04 的 learning rate 則直接列在輸入中。')+
 p('若從舊碼開始跑，先將 dataset path、checkpoint、特徵維度、all_layers/tile 與 optimizer 設定逐項填入。完整 README、模型與特徵處理程式都在來源入口，可沿實際檔案回看。'),[3],None,(),['README.md','config/mockingjay_libri.yaml','example_finetune.py'])
 add('six-experiments-you-can-change','把六組算例接回你剛讀完的圖',
 table(['算例','可改的輸入','完整輸出'],[['J01','原始影格、R、選中格、起點與C','堆疊、三分支、遮罩/計分聯集與機率'],['J02','四格特徵、22參數、位置向量、η','雙向/causal所有attention與梯度、一步更新'],['J03','三層表示、混合初值、分類head','raw/softmax WS兩條完整更新'],['J04','重建/分類資料、encoder與head初值','全部預訓練與三條下游訓練軌跡'],['J05','N、R、H、F、層數、時程','逐項參數/MAC與learning rate'],['J06','比較baseline','全部原表與差值、標註量換算']])+
 p('先執行預設本，再開改參數本對照。每一組詳解都附完整輸入與中間表；Notebook 也逐格顯示同一份結果。修改 J02 的可見範圍、J03 的參數化或 J04 的凍結範圍，能最直接看見這篇方法的三個關鍵選擇。'),[2,3,4],None,['J01','J02','J03','J04','J05','J06'])
 add('what-the-paper-leaves-for-the-next-task','接下來把表示帶到哪些任務？',
 p('論文最後提出的方向包括 ASR、voice conversion 與 speech translation。這場分享已用逐格音素、整句說話者與跨資料集情感三個角度，展示同一套預訓練表示的用途。')+
 p('往下一個任務走時，保留這裡最清楚的接線：無標註聲音提供預訓練目標，下游標籤決定要讀哪些層與更新哪些參數。再用完整驗證表，對照你選的表示、訓練預算與資料領域。'),[4,5],880)
 return s
