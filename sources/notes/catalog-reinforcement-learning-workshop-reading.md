# ML2021 HW12：Reinforcement Learning 作業來源閱讀

- 日期：2026-11-10
- 作者：official_catalog
- 講義：reinforcement-learning-workshop
- 官方課程：https://speech.ee.ntu.edu.tw/~hylee/ml/2021-spring.php
- 課表 item：ml2021-spring-t01-r015；HW12 RL；6/04–6/25；王式珩、許湛然、陳建成、蔡翔陞。
- 既有 reinforcement-basics 已全文讀取，為 6 節／3 題的概念篇，來源 ml2021-drl-v5。新篇補齊環境、官方程式、return／loss、MC baseline、評估、動作清單與可重現小實驗。

## 1. 原始助教影片的完整閱讀

- 中文影片：https://www.youtube.com/watch?v=9TksSERlLHA
- sources/video/9TksSERlLHA.mp4，83,577,989 bytes，1920×1080，精確片長 1318.823764 秒。
- sources/audio/9TksSERlLHA.wav，42,202,438 bytes，16 kHz mono。
- 無公開作者／自動字幕；使用 faster-whisper small/int8、CPU 2 threads、unbatched、initial_prompt=null、condition_on_previous_text=false。
- 原 ASR process：1de6bf72f3904775bf477895cc48785d；exit 0，輸出讀到 cursor 1393、has_more=false；309 秒完成。
- sources/transcripts/9TksSERlLHA.asr.json：489 cues，完整轉錄。
- sources/transcripts/9TksSERlLHA.reading.txt：489 行，全部逐段讀完。
- 首段 2.38 秒；末段到 1316.72 秒，對應片長 1318.82375。末段完整讀到提醒模型訓練與測試變動的結語；ASR 個別語氣詞不作引述。
- Policy Gradient、episode、Gym、Actor-Critic 等辨識用詞沿官方 PDF／Notebook 核對。
- 16:33 附近的 reward shaping 口語說法對應程式中的全批均值／std 正規化，正文稱「批次權重標準化」；環境的差分 shaping 另外依實際環境程式寫出。
- 13:50 附近以 train() 口語連結梯度；正文依實跑拆開 eval 模式與 autograd/no_grad。純 Linear–tanh 模型 train/eval logits 差 0，eval 輸出仍 requires_grad=True。

影片主要脈絡：
- 開頭至約 1:20：登月遊戲與任務。
- 1:28：Policy Gradient 與折扣未來 reward。
- 3:05：完整 return 減 learned baseline 的 Actor-Critic／REINFORCE with baseline。
- 4:20：訓練曲線示例。
- 5:18–6:18：歷史計分與動作清單結束位置。
- 7:37–8:07：環境安裝與 seed。
- 9:03–12:09：Agent／Environment、state、action、reset、step、reward 與 random agent。
- 12:46–14:11：8→16→16→4 網路、sample／learn、每批五局與400批。
- 15:07–17:38：log probability、立即 reward／discounted return 提示、批次正規化與 loss。
- 18:30：total reward 與最後一步 reward 的曲線定義。
- 19:03–20:08：固定測試、sample 動作、五局平均 −30.32。
- 20:29–20:58：不等長動作清單、npy 保存、依動作重播。
- 結尾：測試分數與參考資料。

英文影片 EnllW6UjYtI 只取得 metadata（1305 秒），未下載、未全文閱讀；此片保留未完成。英文 Notebook 的閱讀另在下節記錄。

## 2. 官方 PDF 與兩份 Notebook

### PDF

- https://speech.ee.ntu.edu.tw/~hylee/ml/ml2021-course-data/hw/HW12/HW12_EN.pdf
- sources/pdf/ml2021-hw12-en.pdf，819,651 bytes。
- sources/text/ml2021-hw12-en.json，11/11 頁文字全文讀完。
- assets/slides/ml2021-hw12-en/page-001.webp 至 page-011.webp，11 張渲染均原尺寸看完。
- 第 4 頁：折扣 return 與 log policy 更新。
- 第 5 頁：Monte Carlo return 減 baseline、baseline 的 MSE；正文以這個版本實作，TD bootstrap 另標為延伸。
- 第 6 頁：曲線示例；沒有替圖中未標示的左右演算法擅加名稱。
- 第 7–11 頁：歷史交件、五局精確長度、級距、報告加分、規則與日期；正文收進 details。

### 中文 Notebook

- https://colab.research.google.com/github/ga642381/ML2021-Spring/blob/main/HW12/HW12_ZH.ipynb
- raw：https://raw.githubusercontent.com/ga642381/ML2021-Spring/main/HW12/HW12_ZH.ipynb
- sources/code/ml2021-hw12-zh.ipynb，59 cells，255,304 bytes。
- sources/code/ml2021-hw12-zh-source.txt，2,703 行原輸出展開。
- sources/code/ml2021-hw12-zh-reading.txt，1,501 行閱讀版。
- 全部 markdown/code cells 與實質輸出已讀。原訓練400批、每批重複4行相同shape的部分經解析核對後折疊；中文其中234–273批的個別重複shape行未逐行人工抄讀，全部400批shape一致性由解析紀錄保存。模型、迴圈、公式、五局分數、動作序列與輸出流程均全文讀。
- 原始五局：[260.62265430635034, -212.89375915819693, 11.862808485612831, 8.015383611389638, -219.21903722619058]；長度[299,319,241,231,256]，總1346。
- 5 張嵌入圖全部逐張檢視：cells 27/37/39/43/54；random lander、兩張訓練曲線、測試與重播畫面。

### 英文 Notebook

- https://colab.research.google.com/github/ga642381/ML2021-Spring/blob/main/HW12/HW12_EN.ipynb
- raw：https://raw.githubusercontent.com/ga642381/ML2021-Spring/main/HW12/HW12_EN.ipynb
- sources/code/ml2021-hw12-en.ipynb，54 cells，241,874 bytes。
- sources/code/ml2021-hw12-en-source.txt，2,186 行原輸出展開。
- sources/code/ml2021-hw12-en-reading.txt，984 行閱讀版。
- 全部 markdown/code cells、實質輸出、400批折疊後shape記錄與動作列表讀完。
- 保存的測試平均 −147.2620449863271，五局共2191動作；與中文是不同保存執行，正文分別記錄。
- 5 張嵌入圖全部逐張檢視：cells 24/34/36/38/49。
- 兩份 Notebook 的重複訓練輸出解析：sources/notes/catalog-reinforcement-learning-notebook-output-review.json。
- 原安裝指令 gym0.18.3，但保存的安裝／freeze輸出為gym0.17.3；正文版本表完整保留這項差異。
- 原 starter 把立即 reward 直接加入更新權重，註解提示改成discounted return；正文不把提示當成已實作。
- sample回傳live log_prob；learn使用全步sum；批次標準化沿NumPy母體std。
- 原測試先fix(seed543)一次、後續五局reset不重seed，eval後仍sample。
- 原npy為ragged object資料；新版NumPy用明確object外層建立。
- 原server示範遇done即break，完整長度規則由PDF補齊；本篇本機replayer對過短／過長皆報錯。

## 3. 環境與版本來源核對

- sources/code/gym-0.18.3-lunar-lander.py，453行全文。
  https://raw.githubusercontent.com/openai/gym/0.18.3/gym/envs/box2d/lunar_lander.py
- sources/code/gymnasium-1.4.0-lunar-lander.py，882行中第200–699行全文，涵蓋reset、step及render起段。
  https://raw.githubusercontent.com/Farama-Foundation/Gymnasium/v1.4.0/gymnasium/envs/box2d/lunar_lander.py
- https://gymnasium.farama.org/environments/box2d/lunar_lander/：環境、reward、arguments、termination、version history全文。
- https://gymnasium.farama.org/introduction/migration_guide/：reset、step、terminated/truncated、seeding及render相關段落。
- observation第2/3欄為速度，第5欄為角速度；原ZH口語 acceleration 依source修正。
- Φ差分包含兩腳接地變化，主引擎0.3、側引擎0.03；terminal reward -100/+100覆寫當步shaping結果。
- v3reset建立fresh world、seed流程依實際版本；1000步TimeLimit在wrapper造成truncated。
- Python3.12.14／Torch2.15.0+cpu／NumPy2.5.4；Gymnasium1.4.0／Box2D2.3.10／pygame-ce2.5.8。
- 額外套件獨立安裝 .qa/rl-deps，釘版 .qa/rl-deps-requirements.txt。原資料由真實LunarLander互動產生，不下載大型資料集。

## 4. 原幀與新圖逐張視覺檢查

38候選原幀，全部原生1920×1080逐張檢視：
44, 88, 111, 185, 232, 260, 318, 378, 457, 487, 543, 593, 613, 633, 670, 710, 729, 766, 803, 851, 884, 907, 940, 966, 1019, 1058, 1067, 1080, 1098, 1110, 1124, 1143, 1178, 1208, 1229, 1240, 1258, 1270。

採用28張：
44, 88, 185, 260, 318, 378, 457, 487, 543, 593, 613, 633, 670, 710, 729, 766, 851, 907, 966, 1019, 1058, 1110, 1143, 1178, 1208, 1229, 1240, 1258。

- manifest：sources/frames/9TksSERlLHA.json；每張有秒數、原檔、圖說、section與採用狀態。
- 111、232的演算法文字重影，採88、185清楚畫面。
- 803／884／940／1067／1080／1098／1270為重複或較不完整畫面；1124的圖上半已捲出，未採。
- 1058完整顯示sample／learn；1110顯示total reward曲線及final reward定義；1258為原server重播。
- 每張採用圖均有原片時間連結與可開原尺寸的圖片連結。
- 兩張實驗圖均已原尺寸檢視：small-policy-training.png與real-action-list-replay.png。
- 遊戲六格圖來自實際RGB重播，沒有以合成圖替代；第一局第67步以−100結束，全局−71.148943。
- 本篇所有30張採用圖片與圖說由作者逐張對照完成。

## 5. 真實小實驗與數值閱讀

- 程式：experiments/reinforcement_learning_workshop.py，624實際行。
- 執行：.qa/torch-env/Scripts/python.exe experiments/reinforcement_learning_workshop.py
- 原process：3feb836690ab43bc9a4c9047090c35af；exit0；cursor882；has_more=false；33.1744951秒。
- 結果：experiments/output/reinforcement-learning-workshop/checks.json，4055行，115/115 checks通過。
- 完整JSON已解析；全部numerics、source/environment、MC baseline、initial evaluation、checkpoint、action list、兩臂摘要讀完；兩臂80批的摘要與所有115 checks讀完。各批individual episode return陣列保存在完整檔案，未宣稱逐筆人工抄讀。
- 兩臂均40updates×5episodes，立即reward21120steps、折扣return17635steps；SGD.001、原始sum loss、batch母體std。
- 相同初始化、第一批451steps相同；後續因更新不同而互動序列分開。
- 測試五seeds2021–2025、samplingseed909；初始mean−148.045594，立即−189.975282，折扣−109.020367。
- greedy另報，立即−577.148709、折扣−115.994934。
- 全部測試最後一步−100；400局訓練均未TimeLimit截斷。
- MC baseline另跑一批405steps，actor sum/5、critic MSE/405，兩條梯度隔離實測。
- return手算、PG±2、state-only固定baseline期望、populationstd與四種分母、stack梯度皆實跑。
- 終止與時間截斷含toy target及實際max_episode_steps=1例。
- checkpoint在第40update episode boundary保存；next5episodes共403steps，actions相同、rewards差0、一次更新後參數差0。
- 動作清單使用保存的第40update權重，seed543設一次、PyTorchsample543；長度[67,115,69,72,115]共438。
- 438步的state/after/reward逐項重播差0；過短／過長／錯動作／每局重seed四個反例皆觸發預期結果。
- 模型版本為本次從隨機初始化的小訓練，沒有預訓練權重。

主要附檔：
- experiments/output/reinforcement-learning-workshop/discounted-final-boundary.pt
- experiments/output/reinforcement-learning-workshop/Action_List.npy
- experiments/output/reinforcement-learning-workshop/Action_List.metadata.json
- assets/experiments/reinforcement-learning-workshop/small-policy-training.png
- assets/experiments/reinforcement-learning-workshop/real-action-list-replay.png

## 6. 正文、引用與可執行片段

- 28節、12題、28原幀＋2實跑圖；題目正解位置0/1/2/3輪替。
- PG段沿實作定義return加權loss；另列起點折扣J的精確梯度外層γ^t。
- state-only固定baseline的期望恆等式與採樣batch均值/std分別標明條件。
- MC baseline對齊官方PDF第5頁；TD bootstrap為另節延伸。
- 兩臂相同200局與不同21120/17635steps同時列出。
- 原片−30.32為五局total return的平均；avg_final_reward則為最後一步平均，正文依程式說明。
- 原交件規則、日期與級距收進details。
- KaTeX 67式通過，HTML解析前後67式一致；30張圖、28時間碼、41個本機路徑與所有lesson IDs通過。
- 報告：.qa/reinforcement-learning-workshop-katex-check.json。
- 報告：.qa/reinforcement-learning-workshop-reference-html-audit.json。
- 顯示的16個Python區塊語法解析通過，2個shell指令另列。
- 新增完整action_list片段使用既有第40update checkpoint實跑；生成5局438動作與原輸出逐項相同，再依正文replay片段重播成功。
- 片段原process0149f670bf6a4f17a82fe19c2b318a9f，exit0、cursor2043、has_more=false；沒有重跑主訓練。
- 報告：.qa/reinforcement-learning-workshop-snippet-check.json。
- root已完整讀28節12題與最後5節／related差異；624行helper、核心結果各組、全部115 checks與全部80批完整記錄；兩張實跑圖及185／1019秒原幀。全文peer通過。
- root peer：sources/notes/root-reinforcement-learning-workshop-peer-20261110.md。
- 正式稿：content/lessons/reinforcement-learning-workshop.json；相較最後已覆核draft，僅status改為ready。
- Production與整合片段：sources/production/catalog-reinforcement-learning-workshop.json、sources/notes/catalog-reinforcement-learning-workshop-integration.json。共享catalog/index/routes由root合併。
