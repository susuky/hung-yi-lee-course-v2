from lesson_common import *

LID='adversarial-spoofing-defense-2020'
VID='sKwz5GvxGgI'
SID='asv-defense-icassp2020'
LAB='assets/labs/conference_asr_separation_2020/antispoof'
inputs=json.loads((ROOT/LAB/'inputs-default.json').read_text())
values=json.loads((ROOT/LAB/'results-default.json').read_text())
body=[]


def add(sid,title,html,pages,seconds=None,groups=None):
    refs=[{'source':SID,'page':n} for n in ([pages] if isinstance(pages,int) else pages)]
    if seconds is not None:refs.insert(0,{'source':'video-'+VID,'seconds':seconds})
    body.append(section(sid,title,html,refs,groups))


def vector_table(labels,rows):
    return table(['項目']+[str(i) for i in range(len(rows[0]))],[[a]+b for a,b in zip(labels,rows)])


add('a-protector-for-speaker-verification','先守住語音驗證前面的那一道門',
    p('假設你對系統說了一句話，系統要確認這是不是某位使用者本人。這是 automatic speaker verification，簡稱 ASV。現在有人拿錄音、合成語音或轉換過的聲音來嘗試通過：我們希望在說話者驗證前，先辨認這段音訊是不是偽造的。')+
    p('這篇研究由 Haibin Wu 分享，問題就落在這個前置反偽造模型：它原本已經能分出真假，如果有人再對輸入做很小、經過設計的修改，它的判斷會如何改變？影片沿著「找出會判錯的輸入→加一道濾波→重新訓練」三步走，最後用 SENet 與 VGG 的完整結果表比較。'),1,0)

add('replay-synthesis-and-conversion','三種偽造來源，先認得它們在做什麼',
    p('Replay 把原本錄下的聲音再次播放；text-to-speech（TTS）從文字合成語音；voice conversion（VC）把一段聲音轉成另一種說話者特徵。原片用錄音機、文字變音訊，以及變聲的圖像並列這三種情境。')+
    frame(VID,60,'原片列出 audio replay、text-to-speech 與 voice conversion 三種偽造音訊來源。')+
    p('ASVspoof 2019 把它們分成兩個情境：logical access（LA）包含 TTS 與 VC 產生的語音；physical access（PA）處理重播。這篇實驗選 LA，後面的表都沿這個資料設定解讀。'),1,48)

add('spoof-or-bonafide','反偽造模型輸出的是「偽造」或「真人語音」',
    p('原片先讓 VC 語音走進模型，輸出 spoofing；使用者原本的語音走進模型，輸出 non-spoofing，通過後再交給 ASV。於是這一篇可以專心看前面的二分類判斷。')+
    frame(VID,140,'上方的 voice conversion 被標為 Spoofing；下方使用者語音被標為 Non-spoofing。')+
    p('後面的小模型固定用 y=0 表示 spoof、y=1 表示 bona fide。機率 p 指向類別 1；p≥0.5 時判為真人語音。這個標籤約定會一路用到攻擊與訓練表。'),1,100)

add('a-small-delta-changes-the-label','同一段偽造語音，加上 δ 後改了判斷',
    p('影片的起點是一段已被辨認為偽造的 x。攻擊者選出擾動 δ，送入 x̃=x+δ，希望模型改判 non-spoofing。原圖把兩條路徑畫在一起：上方原輸入被擋下，下方修改後的輸入通過。')+
    frame(VID,220,'原輸入 x 被判為 Spoofing；加上經設計的 δ 後，x̃ 被判為 Non-spoofing。')+
    p('論文把這件事寫成 targeted attack：指定另一個目標類別，讓它的機率增加。這裡是二分類，所以目標就是 1−y。相對地，若只想降低真實類別的機率，就會寫成 non-targeted 目標。'),[1,2],146)

add('fix-the-model-change-the-input','反向傳播這次走到輸入，模型參數固定',
    p('訓練時常見的做法是固定資料、調整模型參數 θ。現在先把一個訓練好的模型固定下來，對輸入 x 求梯度，讓輸入往容易判錯的方向移動。每次更新後都再送進同一個模型看結果。')+
    frame(VID,300,'原片明列 Fix model parameters，並把擾動搜尋寫成讓兩次輸出差異變大的最佳化問題。')+
    p('影片把想放大的輸出差異記成 Diff(f(x),f(x̃))。要做出可逐格計算的例子，我們接著把目標明確定成「指定類別的交叉熵下降」，這樣每個梯度與更新方向都有確切數值。'),2,244,['D01'])

add('the-box-around-the-original-input','ε 限制的是每一格離原輸入有多遠',
    p('∞-norm 就是擾動向量中最大的絕對值。要求 ‖δ‖∞≤ε，等於每一格都必須留在原值上下 ε 的範圍內。九格特徵若都移動 0.3，∞-norm 是 0.3。')+
    math(r'\begin{gathered}\|\delta\|_\infty=\max_i|\delta_i|,\\x_{0,i}-\epsilon\leq \tilde x_i\leq x_{0,i}+\epsilon.\end{gathered}')+
    p('例如第一格原值是 0.2、ε=0.3，可用範圍就是 [−0.1,0.5]。第二次、第三次更新仍然使用這個範圍；中心一直是原始 x₀。把每一步都當成一個新的中心，總擾動就會隨步數累積。'),2,300,['D01'])

add('the-slide-pgd-loop','原片的 PGD：求梯度、取符號、移動、投影',
    frame(VID,340,'影片最大化 Diff，更新使用加號；clip 把候選拉回以原始輸入為中心的可行範圍。')+
    p('從 x₀=x 開始，每一輪先算 Diff 對當前輸入的梯度。sign 只留下正、負或零；乘上步長 α 後，加到當前輸入，再逐格 clip。K 決定重複幾次。')+
    p('原論文實驗設定 ε=5、α=0.5、K=10。這些量用在實驗的聲學特徵座標上。後面九格小例改用較小的 ε 和 α，方便把每一格完整列出來。'),[2,3],323,['D01'])

add('read-the-objective-before-the-sign','目標 CE 要下降，這一式就用減號',
    p('論文 p2 的文字說明是固定模型，對指定目標類別做 gradient descent；Algorithm 1 卻在候選更新寫了加號，下一行又要求 Loss 下降才接受。if 行的候選還少了帽號。把 loss 的定義與候選變數寫完整，就能直接檢查更新是否朝向目標。')+
    paper_figure(SID,2,'原論文第2頁保留 Algorithm 1 的原式，右下方也列出完整 VGG-like 架構。')+
    p('我們令 Lₜ=−log P(target|x)，因此採用 x′=clip(x−α sign(∇ₓLₜ))。這與影片的最大化 Diff 使用加號各自對應到自己的目標。小例也實算「目標 CE 的加號候選，再檢查是否下降」：預設四次候選都被拒絕，輸入停在原點。')+
    math(r'\begin{gathered}u=x_k-\alpha\,\operatorname{sign}(\nabla_xL_t),\\x_{k+1,i}=\min(x_{0,i}+\epsilon,\\\max(x_{0,i}-\epsilon,u_i)).\end{gathered}'),2,340,['D01'])

add('nine-coordinates-one-logit','九格輸入如何生出機率與梯度',
    p('先用一個能手算完的分類器：把九格特徵攤平成 x，算 z=wᵀx+b，再用 sigmoid 得到真人語音的機率 p。目標類別 t 的二元交叉熵是 log(1+exp(z))−tz。')+
    math(r'\begin{gathered}z=\sum_iw_ix_i+b,\qquad p=\sigma(z),\\L_t=\log(1+e^z)-tz,\\\frac{\partial L_t}{\partial x_i}=(p-t)w_i.\end{gathered}')+
    vector_table(['x₀','w'],[inputs['D01']['x'],inputs['D01']['w']])+
    p('這一組 b=−0.1，target=1，ε=0.3，α=0.12，共四步。原始 z='+fmt(values['D01']['targeted_descent']['initial']['logit'])+'，p='+fmt(values['D01']['targeted_descent']['initial']['p_bonafide'])+'。因為 p−1 是負的，w 正的座標會往上移，w 負的座標會往下移。'),2,None,['D01'])

attack=values['D01']['targeted_descent']
add('follow-all-four-projected-steps','四步都列出來，就看得到 clip 在哪裡介入',
    table(['步','更新後 p(真人)','目標 CE','‖δ‖∞','更新後 x'],[[t['step'],t['after']['p_bonafide'],t['after']['loss'],t['linf'],', '.join(fmt(x) for x in t['after_x'])] for t in attack['trace']])+
    p('第一、二步各移動 0.12，第三步的未投影候選會到距離 0.36，clip 把它拉回 0.3。第四步再往同方向提候選，投影後仍留在邊界。最後目標 CE 從 '+fmt(attack['initial']['loss'])+' 降到 '+fmt(attack['final']['loss'])+'，p 從 '+fmt(attack['initial']['p_bonafide'])+' 升到 '+fmt(attack['final']['p_bonafide'])+'，跨過 0.5。')+
    p('完整詳解保留每步九格梯度、符號、投影前候選與投影後向量。改參數版把目標換成 0，可以沿同一公式追到反方向的更新。'),2,None,['D01'])

add('a-filter-before-the-classifier','第一種防禦：在分類器前先做濾波',
    p('原片把輸入拆成原訊號加攻擊訊號，接著在分類器前插入 filter，希望保留原本可辨識的結構，同時減弱讓模型判錯的擾動。分類器的參數在這個做法中保持原值。')+
    frame(VID,420,'Filter 位於輸入與反偽造模型之間；原片用兩條訊號示意保留原訊號並削弱攻擊訊號的目的。')+
    p('實作的操作位置是 spectrogram 上的局部視窗。鄰近的時間、頻率格會共同決定中間那一格的新值。接下來三種濾波都使用同一個 3×3 視窗。'),3,386,['D02'])

add('three-filters-on-one-window','平均、高斯與中位數：同九個數，三種算法',
    frame(VID,460,'原片用 a 到 i 標出3×3視窗，並列三種中心值的計算方式。')+
    p('平均濾波給九格相同的 1/9 權重。高斯濾波讓中央格權重最高、上下左右次之、四角最小。中位數則先把九個值排序，再取第5個。')+
    table(['濾波','九格規則'],[['Mean','九格加總後除以9'],['Gaussian','權重 [[1,2,1],[2,4,2],[1,2,1]] / 16'],['Median','遞增排序後的第5個值']])+
    p('高斯權重加總為 16，所以除以 16 後仍是加權平均。中位數的輸出一定來自九個原值之一；另外兩種會把多個值混合。'),3,438,['D02'])

center=values['D02']['windows'][4]
add('calculate-the-center-window','把突出的 30 放進視窗，三種結果差在哪裡',
    p('這份教學矩陣的中央格是 30，附近多半在 2 到 4。先只看中間的 3×3 視窗：')+
    matrix(center['window'])+
    table(['方法','中心輸出'],[[k,v] for k,v in center['values'].items()])+
    p('排序後是 '+', '.join(fmt(x) for x in center['sorted'])+'。中位數取中間的 3；平均把 30 攤給九格；高斯給中央格 4/16 的權重，因此這個突出的值在加權平均中占比較高。這也說明「平滑」有好幾種不同效果，要看值出現在哪一格。'),3,None,['D02'])

add('slide-the-window-over-the-whole-array','把視窗移完九個位置',
    p('完整輸入是下面這張 5×5 表。這個小例採 valid 視窗：只算能完整容納 3×3 的位置，因此輸出為 3×3。左上角視窗對應輸出 [0,0]，中央視窗對應 [1,1]。')+
    matrix(inputs['D02']['spectrogram'])+
    ''.join('<h3>'+name+'</h3>'+matrix(output) for name,output in values['D02']['outputs'].items())+
    p('詳解與 Notebook 另外列出九個視窗各自的原值、排序，以及平均和高斯的九項乘積。改中央值或附近一格後，就能追到哪些輸出跟著變。'),3,None,['D02'])

add('what-the-attacker-knows-about-the-filter','原實驗的攻擊先對準分類器，防禦再加入濾波',
    p('論文 p4 寫明這組濾波實驗的資訊設定：攻擊者能完整存取訓練好的分類器，但不知道分類前還有 spatial smoothing。它先找出對原分類器有效的擾動；評估時再把擾動後特徵送過濾波器。')+
    p('因此原表回答的是這個流程下，濾波能把準確率拉回多少。若把前置濾波也納入已知的計算圖，梯度會多經過一層。我們用下一個九格例子把這條路徑展開，讓兩種輸入資訊設定各有一張可核對的表。'),4,660,['D03'])

add('differentiate-through-the-whole-pipeline','濾波寫成 S，梯度就乘回 Sᵀ',
    p('這次保留 3×3 的輸入與輸出，邊界採最近格重複。左上角視窗會多次用到左上角值。把每個輸出對原九格的權重列成一列，就得到 9×9 矩陣 S；每一列權重加總都是1。')+
    math(r'\begin{gathered}x_f=Sx,\qquad z=w^\top x_f+b,\\\nabla_xL=S^\top\nabla_{x_f}L\\=(p-t)S^\top w.\end{gathered}')+
    matrix(values['D03']['smoothing_matrix'])+
    p('所以同一個輸入座標會收到多個濾波輸出的梯度。完整表用 contribution[i,j]=S[j,i]×g_filtered[j] 列出81個貢獻，再沿每列加總，得到九格輸入梯度。'),[3,4],None,['D03'])

add('compare-the-two-attack-paths','同一個 ε，對準哪條計算路徑會改變結果',
    vector_table(['原分類器 w','含濾波的有效權重 Sᵀw'],[inputs['D03']['w'],values['D03']['effective_weight']])+
    table(['輸入','原分類器 p(真人)','先濾波再分類 p(真人)'],[[r['name'],r['unfiltered']['p_bonafide'],r['filtered']['p_bonafide']] for r in values['D03']['evaluations']])+
    p('這個小例的原標籤是 0，目標為 1。兩條攻擊都用 ε=0.45、α=0.18、四步。對準原分類器的擾動經濾波後，p 約為0.4584；對準 S→分類器的擾動，p 約為0.9032。差別就在前一節的有效權重與梯度符號。')+
    p('這是我們的九格模型演算。原論文的 SENet/VGG 數值另列在後面，沿它們各自的實驗流程閱讀。'),4,None,['D03'])

add('alternate-finding-and-fixing','第二種防禦：先找判錯的輸入，再用它訓練',
    frame(VID,520,'上半部固定模型，用 PGD 產生 adversarial examples；下半部把原資料與擾動資料一起交回模型更新。兩種資料都保留原本的真實標籤。')+
    p('先用原資料訓練出一個模型，再重複兩步：第一步固定當前參數，用 PGD 找對抗輸入；第二步把這批輸入加回訓練，更新參數。模型更新後，下一輪重新找它當下容易判錯的輸入。')+
    p('論文把前段正常訓練記為 T₁ epochs，後段對抗訓練記為 T₂ epochs。這篇沒有列 T₁、T₂ 的具體數字；Notebook 直接給定小模型的初始參數，完整跑完明訂的三次外層更新。'),3,468,['D04'])

add('the-target-changes-only-in-the-inner-loop','找攻擊用錯的目標，訓練仍用真的標籤',
    p('若一筆資料原本是 spoof（y=0），內層會以 t=1 尋找讓模型誤認真人的輸入。產生 x_adv 之後，外層訓練仍用 y=0，要求模型把它認回偽造。')+
    table(['階段','固定什麼','改什麼','使用標籤'],[['內層PGD','w、b','輸入x','攻擊目標t=1−y'],['外層訓練','原輸入與本輪生成的x_adv','w、b','原本真實標籤y']])+
    p('外層求梯度時，這輪已生成的 x_adv 當成固定訓練資料。這就把「對輸入的梯度」和「對參數的梯度」接成一個實際可跑的迴圈。'),3,500,['D04'])

add('make-the-clean-adversarial-mixture-explicit','混合比例寫出來，整個目標就完整了',
    p('影片和論文 p4 的說明都使用 clean 與 adversarial 的混合資料；p3 Algorithm 2 的第12行只列了 adversarial batch。下面採影片所畫的混合方式，並把比例明訂為 ρ=0.5。')+
    math(r'\begin{gathered}J=(1-\rho)\,\overline L_{\rm clean}\\+\rho\,\overline L_{\rm adv},\\\nabla_\theta J=(1-\rho)\nabla_\theta\overline L_{\rm clean}\\+\rho\nabla_\theta\overline L_{\rm adv}.\end{gathered}')+
    p('兩個平均各自在自己的四筆資料上計算，所以把 ρ 設成0.5就讓兩邊等權。改參數版用0.7，仍保留兩邊的逐筆 loss 和梯度，能看出權重如何改變更新。'),[3,4],520,['D04'])

train=values['D04']['trace'][0]
add('one-complete-outer-update','四筆資料、四個參數，完整更新一次',
    table(['樣本','x₀','x₁','x₂','y'],[[i]+x+[inputs['D04']['y'][i]] for i,x in enumerate(inputs['D04']['x'])])+
    p('初始 w=[0.8,−0.4,0.6]、b=0.1。每筆內層都用 ε=0.2、α=0.12，跑兩步 PGD。外層 learning rate=0.3，計算結果如下。')+
    table(['資料／總和','平均BCE','∂/∂w₀','∂/∂w₁','∂/∂w₂','∂/∂b'],[
      ['clean',train['clean']['loss']]+train['clean']['weight_gradient']+[train['clean']['bias_gradient']],
      ['adversarial',train['adversarial']['loss']]+train['adversarial']['weight_gradient']+[train['adversarial']['bias_gradient']],
      ['等權總目標',train['loss']]+train['weight_gradient']+[train['bias_gradient']]])+
    p('逐格做 θ_new=θ−0.3g，得到 w=['+', '.join(fmt(x) for x in train['after_w'])+']、b='+fmt(train['after_b'])+'。再用本輪固定的八筆輸入重算，混合 loss 從 '+fmt(train['loss'])+' 降到 '+fmt(train['after_fixed_batch_loss'])+'。'),3,None,['D04'])

add('regenerate-attacks-after-each-update','每輪先重生攻擊，再看下一次更新',
    table(['外層步','更新前混合loss','更新後固定批次loss','更新後w','更新後b'],[[r['step'],r['loss'],r['after_fixed_batch_loss'],', '.join(fmt(x) for x in r['after_w']),r['after_b']] for r in values['D04']['trace']])+
    p('這個線性小例中，參數符號維持一致，內層的 sign-PGD 會抵達相同方向的邊界，因此相鄰兩列的 loss 可以接在一起。程式仍在每輪重新求梯度與產生攻擊；改參數後，這些輸入也能跟著改變。')+
    p('最後另外用更新完成的模型重生一批攻擊，再列出 fresh adversarial 的全部機率與 loss。詳解保留了三輪、每輪四筆資料的內層步驟，以及全部外層參數梯度。'),[3,4],None,['D04'])

add('the-actual-data-split','結果是在 LA development set 上量測',
    frame(VID,540,'實驗設定頁列 LA partition、SENet/VGG、PGD，以及 spatial smoothing 和 adversarial training。')+
    p('影片說資料沿用 ASVspoof 2019 的分割；論文 p3 進一步說明測試使用 development set，目的是讓訓練與測試資料使用相同種類的 TTS/VC，維持相近分布。官方 evaluation set 則包含不同種類的產生模型。')+
    p('所以後面的高準確率都有一個很具體的條件：LA、這組 development set、這兩個分類器與指定 PGD。作者最後把不同分布的測試資料列為下一步研究方向。'),[1,3,4],540)

add('spectrogram-and-pgd-settings','把原論文的輸入與攻擊設定放在一起',
    table(['項目','原文設定'],[['特徵','raw log power magnitude spectrum'],['視窗','Hamming，size 1724'],['時間步距','0.001秒'],['每句使用範圍','前600個frames'],['額外前處理','未做dereverberation或pre-emphasis'],['PGD ε','5'],['PGD α','0.5'],['PGD K','10']])+
    p('p3 把 Hamming size 寫成1724；p2 的 VGG 表則列頻率維度257。這裡各自保留原頁的數字。小例直接給特徵矩陣，從明確的矩陣開始算攻擊與濾波。'),[2,3],540)

vgg=values['D06']
add('all-vgg-layer-shapes','VGG-like 的每一層尺寸都列出來',
    p('原論文 p2 Table 1 把時間與頻率當成二維輸入。卷積逐步增加 channel，pooling 縮小時間與頻率；最後接三層全連接輸出真假兩類。下面保留原表的全部18列。')+
    table(['層','kernel','輸出尺寸'],[[r['name'],'3×3' if r['kind']=='conv' else ('—' if r['name']=='Avgpool' else '2×2'),'×'.join(str(x) for x in r['output_shape'])] for r in vgg['feature_layers']]+[['Flatten','—',25088],['FC','—',4096],['FC','—',4096],['FC (softmax)','—',2]])+
    p('例如 MaxPool-4 使 75×32 變成37×16，MaxPool-5 再到18×8；原表的 Avgpool 輸出定為512×7×7，因此 flatten 是512×7×7=25088。'),2,None,['D06'])

add('where-the-vgg-parameters-go','大部分參數落在哪裡？把全連接層乘開',
    p('以下成本小例依原表尺寸，並明訂每個 Conv/FC 都有 bias、輸入為單 channel。卷積權重數是3×3×Cin×Cout；全連接權重數是輸入維度×輸出維度。')+
    table(['全連接層','輸入','輸出','權重','bias','參數'],[[r['name'],r['input'],r['output'],r['weights'],r['biases'],r['parameters']] for r in vgg['dense_layers']])+
    table(['加總項目','數量'],[['全部卷積參數',vgg['convolution_parameters']],['全部FC參數',vgg['dense_parameters']],['總參數',vgg['parameters']],['FC占比',vgg['dense_fraction']],['4 bytes/parameter 的MiB',vgg['parameter_mib']]])+
    p('第一層 FC 的輸入是25088，所以光權重就要25088×4096。改參數版保留特徵層，改成512→128→2的FC，另外用2 bytes/parameter計儲存量；兩版逐層表可以直接比較代價。'),2,None,['D06'])

add('two-countermeasure-models','SENet 與 VGG 都接受相同的防禦比較',
    p('另一個模型是 Squeeze-Excitation ResNet（SENet）。論文接續先前 ASVspoof 的模型與攻擊研究，測試這兩種架構加入濾波或對抗訓練後的變化。影片也提醒模型架構沿用前人工作。')+
    p('原表每個模型都有五列：normal、adversarial，以及攻擊輸入加 median、mean、Gaussian 三種濾波；每列又分對抗訓練前與後。先完整讀 SENet，再看 VGG，全部20個原數字都保留。'),[2,3,4],540,['D05'])

def accuracy_table(model):
    return table(['輸入條件','對抗訓練前 accuracy %','對抗訓練後 accuracy %'],[[k]+v for k,v in inputs['D05']['accuracy_percent'][model].items()])

add('the-complete-senet-table','SENet：先把五列、兩欄全部看完',
    frame(VID,600,'SENet完整原表：五種輸入條件，各列對抗訓練前後的testing accuracy。')+
    accuracy_table('SENet')+
    p('原輸入在訓練前有99.97%的準確率，加上攻擊後降到48.32%。這是後面所有防禦比較的起點。整張表的數字是反偽造二分類的 accuracy；先固定列與欄，再比較方法。'),4,594,['D05'])

add('the-spectrogram-and-listening-observation','圖看起來相近，模型的輸出卻改了',
    frame(VID,640,'原片把normal與adversarial spectrogram並列，並報告聆聽者無法分辨兩者的主觀觀察。')+
    p('講者在這裡描述主觀聆聽測試：聆聽者無法分辨原輸入和對抗輸入。投影片也把兩張 spectrogram 並列，接回準確率從99.97%降到48.32%的結果。')+
    p('講者在此報告主觀聆聽觀察；影片與本文未列受試人數或量表。旁邊的分類準確率表則保留了可逐項比較的量化結果。'),[1,4],640)

add('smoothing-before-adversarial-training','先看尚未對抗訓練的那一欄',
    frame(VID,660,'紅框是攻擊後48.32%，橘框是加入三種濾波後的82.00%、82.39%、78.93%。')+
    p('以48.32%為基準，median提高33.68個百分點，mean提高34.07個百分點，Gaussian提高30.61個百分點。三種方法在這一欄都改善，mean最高。')+
    p('把輸出恢復得更平滑，不一定會產生同樣的分類結果。前面的3×3計算已經看到：權重集中在哪裡、是否取排序中位數，都會改變送進模型的特徵。'),4,650,['D02','D05'])

add('what-adversarial-training-changes','沿著同一列比較：48.32% 變成 92.40%',
    frame(VID,680,'原片框出adversarial examples同一列，直接比較對抗訓練前後。')+
    p('對抗訓練讓 SENet 在這批攻擊輸入上的準確率增加44.08個百分點，錯誤率則從51.68%降到7.60%。相對錯誤率下降為44.08/51.68≈85.29%。')+
    p('同時讀 normal 那一列：99.97%變成99.75%，下降0.22個百分點。把兩列並排，便能說清楚訓練在原資料與這批對抗資料上各自帶來的變化。'),4,678,['D04','D05'])

add('why-combining-defenses-needs-the-full-column','訓練後再加濾波，高斯這次往下掉',
    frame(VID,700,'對抗訓練後的基準是92.40%；median與mean略升，Gaussian降到83.72%。')+
    p('同樣都在右欄，median從92.40%提高到93.74%，mean到93.76%；Gaussian卻到83.72%，下降8.68個百分點。於是這組實驗最後選擇偏向mean或median。')+
    p('這個讀法也回答了為什麼要保留整欄：Gaussian比未訓練、未濾波的48.32%高，但若問題是「已對抗訓練後再加它」，比較起點就應是92.40%。'),4,700,['D05'])

add('the-complete-vgg-table','VGG 的完整表：結論相似，數字各自核對',
    frame(VID,732,'732秒的VGG完整原表；原片在結論前短暫呈現這張五列、兩欄結果。',exact=True)+
    accuracy_table('VGG')+
    p('VGG在攻擊下由37.06%起跳；對抗訓練後到98.60%。再加mean是99.24%，median是98.96%，Gaussian是87.22%。Gaussian相對98.60%下降11.38個百分點；mean提高0.64個百分點。兩個模型的方向相似，提升幅度則不同。'),4,732,['D05'])

add('percentage-points-and-error-reduction','同一個變化，百分點和錯誤率比例要用對分母',
    p('把 accuracy 從 a%提高到b%，百分點變化是b−a；相對錯誤率下降是(b−a)/(100−a)。原表的SENet攻擊列用48.32當a，VGG攻擊列用37.06當a，各自有自己的分母。')+
    table(['模型','攻擊列：訓練提升pp','相對錯誤率下降'],[[r['model'],r['training_change_pp'],r['training_relative_error_reduction']] for r in values['D05']['rows'] if r['condition']=='adversarial'])+
    p('若比較基準改成median，改參數版會重新算每列相對median的差。所有原始準確率都維持原表數字，變動的是你想回答的比較問題。'),4,None,['D05'])

add('the-next-experiment-the-authors-propose','把這次結果接到作者的下一步',
    frame(VID,760,'原片以兩種防禦的實驗結果作結，並提出繼續探索更強防禦方法。')+
    p('這篇先把兩個可直接實作的方向跑完：分類器前做空間平滑，以及把當前模型的對抗輸入加回訓練。兩個架構的原表都顯示改善，mean與median在結合對抗訓練時也保留了優勢。')+
    p('論文最後提出 ensemble adversarial training，以及在與訓練資料分布不同的測試資料上評估。這接回前面刻意使用development set的設定：下一輪研究要擴大資料與攻擊來源，再重新量測這些防禦的效果。'),4,742)

save(f'sources/notes/{P}-antispoof-body.json',body)
print(json.dumps({'lesson_id':LID,'sections':len(body),'figures':sum(s['html'].count('<figure>') for s in body)},ensure_ascii=False))
