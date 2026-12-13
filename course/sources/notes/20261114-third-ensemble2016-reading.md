# Ensemble 2016／2017：來源閱讀與版本比對

## 目前讀到哪裡

- 官方 PDF：sources/pdf/ml2017-ensemble-v6.pdf，45 頁全文文字已讀；第 22、24、25、26、27、31 頁另以 1440×1080 原尺寸圖檢視。正文包含 bagging、decision tree、random forest、OOB、AdaBoost 演算法與十點例子、訓練錯誤指數上界、margin、gradient boosting、stacking。
- 帶 pointer 版：sources/transcripts/tH9FH1DH5n0.zh-TW.json，全部 1,296 段 creator 字幕已讀，00:00.32–99:58.64。唯一超過 20 秒的字幕空段為 53:56.12–55:35.10（98.98 秒），待補 ASR。影片 sources/video/tH9FH1DH5n0.mp4：5998.759184 秒，960×720，2017-11-18 上傳。description 寫明再次上傳帶 pointer 版本。
- no-pointer 版：sources/video/QsO2zyED7Lw.mp4：6002.845896 秒，960×720，2017-01-17 上傳；無 creator 或 automatic captions，原 scripts/transcribe_lessons.py 正在產生 medium CUDA float16 全片 ASR。尚未宣稱讀完。
- 兩版不同課堂節奏：帶 pointer 版 decision tree 555 秒、RF 853 秒、AdaBoost 權重例 1771 秒、algorithm 2382 秒；no-pointer 版相應章節 517、804、2014、2563 秒。完整語意比對待 no-pointer ASR。

## 帶 pointer 版內容定位

0–195 秒：ensemble 多模型分工；195–327：bias／variance；327–455：有放回抽樣與平均／投票；455–569：適合高變異的單模型；588–699：二維決策樹切分；703–852：初音二維分類、深度 5／10／15／20；854–924：隨機特徵的 random forest；924–1058：OOB 每筆資料只用沒有訓練過它的樹；1068–1134：100 棵樹的初音結果。

1134–1353：boosting 的順序性與弱學習條件；1353–1534：資料重加權；1534–1771：重加權後使上一輪分類器加權錯誤成為 0.5；1771–1965：四筆資料一錯三對的 sqrt(3) 實例；1965–2382：由錯誤與正確總權重相等推 d；2382–2614：逐輪更新及指數寫法；2615–2776：alpha 加權投票；2776–3117：十筆資料三個 decision stumps，得到全對分類。

3125–3335：下一次課續講與字幕空段；3335–3425：課程規劃；3425–4215：指數損失上界及 Z 的遞迴；4215–4693：訓練錯誤歸零後的 margin／指數目標；4693–4810：深度 5 樹的 AdaBoost 初音結果；4810–5752：函數空間梯度、負梯度方向與 alpha 的線搜尋；5752–5998：stacking、簡單 meta classifier，以及 base-training／meta-training／validation／test 分開使用。

## 來源中的記號與需補清楚之處

- 第 22 頁原圖清楚寫 d=sqrt((1-epsilon)/epsilon)，alpha=ln(sqrt((1-epsilon)/epsilon))。PDF文字抽取遺失根號，正文用等價的 (1/2)ln((1-epsilon)/epsilon)。
- 19:31–20:09 creator字幕把錯誤率寫成「高於 50%」，但課件第15頁及後續27:50–28:15的公式與解釋是 epsilon<0.5。正文按每一輪「當輪權重下的錯誤率」寫精確條件；須補聽這一小段以分辨口誤或字幕錯字。
- 46:34 creator cue 634 夾有一條未解析的原始 timestamp；已完整讀到其後 decision stump 解釋，正文不沿用該格式殘字。
- 第24–27頁十點範例先把 epsilon 每輪取兩位小數再算 d／alpha，課件列 epsilon=.30,.21,.13；alpha=.42,.66,.95。依三棵樹的同一錯誤集合、保留全部精度，應另實算 epsilon=3/10、3/14、3/22；alpha約 .423649、.649641、.922913。正文會明列近似方式，Notebook不在中途取兩位小數。
- 第31頁 Z 下標沿用 t-1→t，與第30頁 u_t 訓練 f_t 記號相差一格。正文統一 S_t=sum(u_t)，S_(t+1)=S_t * 2sqrt(epsilon_t(1-epsilon_t))。
- 帶 pointer 版70:05–70:10口述明確說 upper bound 變小、Error Rate「可能」越來越小；正文只對證明的指數上界作單調性敘述。
- 公式中的 margin y*g 是未正規化分數。若補比較不同輪數的 normalized margin，需清楚定義除以sum(alpha)，並用實算數值說明。
- 84:02–84:09講者自己說 gradient 的notation需要修正；正文用有限訓練資料分數向量及逐座標負梯度，避免把方向寫成一個總和純量。
- Stacking 98:09–99:27明確要求base模型與最後一層用不同training部分；另外保留validation/test。正文沿用這個可直接跟做的分割方式。


## 續讀完成與兩版對照（2026-11-14）

- 無指標版 medium / CUDA / float16 ASR 已完成，202 段全讀（2.51–6000.98 秒），過程 57.8 秒；原始 ASR 保留原樣。
- 指標版 1296 段 creator zh-TW 已全讀；3230–3340 秒另跑既有 range ASR。3238 秒起處理隔壁教室沒有聲音，接回課程公告，字幕缺口沒有新增技術內容。1170–1215 秒 ASR 與 creator 字幕同樣出現錯誤率方向口誤；算法依官方第 15、17、22 頁 epsilon<0.5。
- 無指標版 1075.97–1136.34 秒明講初音圖沒有 train/test split，是函數形狀擬合展示；教材明述圖的問題設定，自己的 forest 實驗另用獨立 train/validation/test。
- 兩版的核心順序同為 bagging、tree、random forest/OOB、AdaBoost、十點三輪、exponential bound/margin、gradient boosting、stacking。課間時間不同，無指標版約 1396–1439 秒談假期，指標版約 3117 秒談功課六、3335–3425 秒談後續課程。
- 時間定位（指標版／無指標版）：AdaBoost algorithm 2382／2567；十點例 2776／3035；誤差界推導重啟 3425／3610；gradient boosting 4810／4829；stacking 5752／5808。差值非固定，所有圖各自保留正確影片與秒數。
- metadata：指標版 upload_date 20171118；無指標版 20170117。指標版 description 說 spring of 2017 的版本沒有 pointer，因此補上這個版本；課程列對應 2016 fall / 2017 fall / 2019 spring。教材標示來源版別與上傳日期，不自行改寫錄影日期。
- 原尺寸視看共 68 幀：指標版 52、無指標版 16；六張 PDF 頁另視看。採用會由草稿需求決定，排除空白標題與無作用重複幀。


## 作者交稿完成

- 草稿 41 節、42 題、48 張原幀（指標版 37／無指標版 11），加五張實算圖。所有採用幀皆列入 native review 且已原尺寸檢視。
- Notebook 14 code cells 共用同一 Python namespace 依序執行，保存真實 stdout 與五張內嵌圖，0 errors。原始碼 experiments/ensemble_2016.py；數值 experiments/output/ensemble-2016/results.json。
- 既有 KaTeX draft checker：106 式、0 errors；53 張圖片尺寸、alt、所有本地檔案與 related/prerequisite 路徑均對上。15 表具 caption、scope 與可聚焦具名捲動區；首圖未 lazy。
- Native 五圖均已查看，Forest 的 validation 平手與 test 排名差異保留實際結果；AdaBoost 正規化 margin 左尾改善與分布交叉按真實圖描述。
- 正式 content/catalog、build、browser、README、PROJECT_NOTES 由 root 處理。交接 sources/notes/20261114-third-ensemble2016-handoff.json。
