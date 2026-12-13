# 2023 Prompting／Finetuning 與 3 月 10 日直播製作紀錄

日期：2026-11-13  
課表：`ml2023-spring-t01-r004`「機器如何生成文句」  
主講講義：`content/lessons/prompting-and-finetuning-2023.json`  
直播 HW3 對照：`content/lessons/image-representation-workshop-2023.json`

## 已完成的閱讀範圍

| 來源 | 已完整讀取範圍 | 本機檔案 |
|---|---|---|
| F58vJcGgjt0 主講 1/3 | 創作者繁中字幕 291 段，0–1338.4 秒；影片 1334 秒，字幕末段略超過片尾 | sources/transcripts/F58vJcGgjt0.zh-TW.json |
| aZ_jXZvxyVg 主講 2/3 | 創作者繁中字幕 348 段，0–1478.1 秒 | sources/transcripts/aZ_jXZvxyVg.zh-TW.json |
| HnzDaEiN_eg 主講 3/3 | 本機 medium ASR 34 段，1.5–932.91 秒；影片 933 秒 | sources/transcripts/HnzDaEiN_eg.asr.json |
| IogvO3VSv7U 直播 | 本機 medium ASR 全 291 段，5.55–8868.63 秒；影片 8869 秒 | sources/transcripts/IogvO3VSv7U.asr.json |
| 課堂 Prompt v3 PDF | 全 54 頁文字完整讀取 | sources/pdf/ml2023-prompt-v3.pdf |
| Min et al. 2202.12837 v2 | 第 1–8 頁完整讀取，涵蓋方法、指標、主要實驗與 MetaICL 討論 | sources/papers/ml2023-prompt-min-icl-2202.12837.pdf |
| Wei et al. 2303.03846 v1 | 第 1–10、26–27 頁完整讀取，含 Appendix C.4 的演算法與 SVM 設定 | sources/papers/ml2023-prompt-wei-icl-2303.03846v1.pdf |
| AACL 2022 PLM tutorial | 官方網站全文；261 頁投影片中的 Part 4，第 133–176 頁完整讀取 | sources/papers/ml2023-prompt-aacl2022-plm.pdf |
| APE 作者網站 | 摘要、方法、Instruction Induction、BIG-Bench、Zero-shot CoT、TruthfulQA、參考資料全文 | https://sites.google.com/view/automatic-prompt-engineer |
| BERTScore | arXiv v3 摘要全文，核對 contextual token embeddings 的比較單位 | https://arxiv.org/abs/1904.09675 |
| 既有 2023 HW3 講義 | 40 節、來源表與練習全文 | content/lessons/image-representation-workshop-2023.json |

ASR 使用既有 `.qa/asr-env`、CUDA float16、batch size 16；HnzDaEiN_eg 約 10.5 秒，直播約 81.9 秒完成。字幕中的 CoT、BERTScore、PaLM、LoRA、least-to-most 等術語，以投影片、論文與原片畫面核對。

APE v1 PDF 已下載為 `sources/papers/ml2023-prompt-ape-2211.01910v1.pdf`（40 頁）；本次尚未閱讀本文，沒有以此檔宣稱全文閱讀。78.7→82.0 的資料集由作者網站核對為 MultiArith；GSM8K 的數字另為 40.7→43.0。

## 原片關鍵幀

三支主講共抽 44 張候選，所有接觸表已看，正式採用 40 張均以原尺寸逐張看過：

- F58vJcGgjt0：15 張候選；採 85、195、248、397、551、637、722、856、960、1032、1075、1205、1248 秒，共 13 張。350、500 秒與鄰近投影片重複。
- aZ_jXZvxyVg：15 張候選；採 285、400、470、575、635、826、900、943、1025、1124、1185、1238、1327、1442 秒，共 14 張。705 秒與 826 秒重複。
- HnzDaEiN_eg：14 張候選；採 75、143、199、259、370、420、490、565、639、720、800、841、886 秒，共 13 張。525 秒與 490 秒重複。
- 直播：抽 4075、4170、4695、4795、5200、5405、5495、5680、6175、6240、6660、7300、7780、7900、8060、8295、8460 秒，共 17 張候選；兩張接觸表完整看過。6240 與 7900 秒另以原尺寸確認。採 7900 秒的 Notebook 取特徵畫面，替換既有 HW3 的同段剪輯畫面。
- 直播問答多停在 YouTube Studio 或 HW3 封面；這些畫面留在候選資料，問答正文使用完整文字與精確時間連結。
- 主講全部圖像以 `figure/figcaption` 配對，1280×720 尺寸明確，點圖可開原尺寸，離屏圖片使用 lazy loading。

主講 40 張位於 `assets/frames/{video_id}/frame-{seconds:06d}.webp`。直播採用 `assets/frames/IogvO3VSv7U/frame-007900.webp`。候選清單與 contact sheets 沿用既有 `scripts/extract_keyframes.py`。

## 直播逐段對照

完整直播由兩篇講義共同覆蓋。前半主講與三支獨立影片相同，直接對應既有段落；現場新增問答補進三個新節。後半 HW3 對照已完成的作業講義，保留實作更正與歷史規則。

| 直播秒數 | 內容 | 講義對應 |
|---|---|---|
| 0–242 | 設備、聲音與開場 | 行政與錄影準備，無新增學習概念 |
| 242–1590 | GPT/BERT、任務改造、翻譯比較、微調與 PEFT | 主講 choose-the-change 至 many-task-storage |
| 1590–1749 | Adapter 仍需訓練、凍結底座 | 主講 adapter-training、many-task-storage |
| 1749–2880 | ICL、隨機標籤、反轉標籤、SUL-ICL、合成數值分類 | 主講 icl-input 至 numeric-classification |
| 2886–3334 | MetaICL、instruction tuning、FLAN 與任務類型切分 | 主講 meta-icl 至 held-out-task-types |
| 3334–3910 | CoT、zero-shot CoT、self-consistency、least-to-most | 主講 worked-example-cot 至 decomposition-demonstrations |
| 3910–4224 | 語意先驗、參數固定而 activation 改變、Adapter 改變表示 | 主講 forward-and-learning、flipped-labels、adapter-training |
| 4224–4552 | Soft prompt、RLPrompt、APE | 主講 soft-prompt 至 ape-math-result |
| 4552–4599 | AACL 教材推薦 | 主講來源表；完整 AACL 教材另保留待製作 |
| 4599–4679 | 數值分類能否套用新輸入 | 主講 numeric-classification |
| 4684–4912 | 數學、翻譯、潤稿、命名與語音的評分 | 新增 live-generation-evaluation |
| 4912–4939 | 拆題示例與拆解錯誤 | 主講 decomposition-demonstrations |
| 4941–5013 | 翻譯評分問題 | 主講 read-translation-results；依原圖保留 BLEU／COMET 等不同指標 |
| 5020–5113 | 提示改字引起輸出變動 | 主講 prompt-iteration、prompt-development-workflow |
| 5113–5176 | 休息與錄影設定 | 行政準備 |
| 5176–5237 | Head 與 Adapter 的關係 | 主講 task-head、adapter-training：輸出介面與內部表示可一起訓練 |
| 5257–5339 | 休息與助教準備 | 行政準備 |
| 5339–5419 | 類別不平衡、重複樣本與加權 loss | 新增 live-class-imbalance，90/10 算例展開等效加權目標 |
| 5419–5646 | Validation 選擇、Kaggle 提升、early stopping | 新增 live-validation-selection；學生口述後半數字不清，正文改用明標的講義假設例 |
| 5646–5793 | RNN memory 類比與 ICL 中間狀態 | 主講 forward-and-learning |
| 5793–5943 | Batch size 問答、課程轉場；部分提問收音不清 | HW3 training-tips、download-and-run，僅保留已清楚呈現的 batch/記憶體建議 |
| 5943–6162 | HW3 Food-11、三個 split、Q1 | HW3 two-reports、food11-splits、report-one、training-views、five-operation-report |
| 6162–6337 | Q2 CNN 中頂層與程式提交 | HW3 report-two、which-layer、slice-replay、code-submission |
| 6348–6543 | Baseline、作業規則 | HW3 historical-baselines、historical-rubric |
| 6543–6662 | Augmentation、torchvision model API | HW3 training-views、architecture-choices；新版 weights=None 保留既有正確說明 |
| 6662–6906 | TTA、ensemble、cross-validation | HW3 tta-views、ensemble、cross-validation |
| 6906–7147 | Label smoothing、dropout、BN、gradient accumulation、資源 | HW3 training-tips、download-and-run |
| 7186–7385 | Batch、GPU 記憶體、背景執行問答 | HW3 download-and-run |
| 7385–7454 | 老師穿插 APE 說明 | 主講 ape-propose-score、ape-math-result；HW3 return-to-video 已附跨篇連結 |
| 7454–7730 | Notebook：資料、模型、training/validation/patience、輸出 CSV | HW3 cnn-classifier、original-training-config、batch-average、checkpoint-log、csv-order |
| 7730–7819 | Q1 五種操作；Resize 與 ToTensor 不計入 | HW3 report-one、five-operation-report |
| 7819–8091 | Q2：eval、validation、CNN 切片、flatten、t-SNE | HW3 slice-replay、extract-features、pca-before-tsne、label-overwrite、squeeze-singleton |
| 8091–8187 | 中／頂層、感受野與可視化解讀 | HW3 which-layer 與中頂層實跑比較 |
| 8187–8447 | Kaggle／Gradescope 操作與加入課程 | HW3 code-submission、historical-rubric |
| 8447–8591 | 討論區加分細節 | HW3 code-submission：每篇獲助教按讚有效貼文加總成績0.1分，上限2分，即20篇 |
| 8591–8869 | 課程收尾、作業行政與背景執行提問 | HW3 code-submission、download-and-run |

課中明說為虛構示意的公司歷史故事不列為史實。直播中對當時聊天產品內部狀態的猜測不列為產品規格。ASR 將 BERTScore、least-to-most、early stopping 等轉錯的地方，依課堂投影片與上下文還原。

## 內容核對與實算

- Min 論文分類資料使用 Macro-F1，多選題使用 accuracy；16 個示例為總數。
- Wei 反轉標籤採每類 16 個示例，二分類共 32；圖中的 accuracy 仍按原始正確標籤。正文用同一組四個輸出分別算原標籤與反轉規則。
- SUL-ICL 的 Foo/Bar 是一致替代標籤。隨機獨立分配示例標籤、反轉既有語意、固定無語意標籤，在正文分開比較。
- 合成數值分類原文比較 polynomial-kernel SVM；PaLM 的 8 維上限來自 context 長度，最大 Codex 可測至 64 維。
- FLAN NLI 示範保留 premise→hypothesis 方向。
- LoRA 4096×4096、rank8 更新量為65536，相對16777216為0.390625%；head 768×3+3=2307。
- 100個任務儲存算例：每份7B fp16共1400GB；共用底座加每任務8M adapter共15.6GB，採十進位GB。
- APE 17.7／78.7／82.0 的課堂表格對應 MultiArith。作者網站另列 GSM8K 40.7→43.0。
- 雞鴨兔示例完整求得雞16、鴨8、兔6。投票結果保留平票處理，對原片出現的錯誤候選逐條代入條件。
- 直播加權 loss 以90筆A、10筆B、B權重9，明確寫分母180；比較的是固定樣本loss的全資料目標，小批次過程會隨抽樣與增強變動。
- `experiments/prompting_finetuning_2023.py` 已執行成功，含 head、LoRA、儲存、反轉標籤、數值分類、雞鴨兔、滑梯與投票算例。
- HTML 前已全文讀取 modern-web-guidance 實際 html/accessibility 指南（1018行；2026_11_09-5bcc021b）。沿用語意 figure、表頭 scope、可聚焦程式區、原尺寸圖連結。
- 主講 status 保持 draft，交 root 做內容審閱與整頁閱讀檢查。

## 本批 HW3 修改

1. `slice-replay` 改用直播7900秒的實際 Notebook 圖；原有實跑 shape 表與切片更正保留。
2. `code-submission` 更正 bonus：「最多兩篇」改為「總成績上限2分，即最多計入20篇」，附直播8447秒來源。
3. `return-to-video` 的 APE 穿插問答接到本次主講。
4. 新增直播來源閱讀範圍。原影片本次正文35張，加直播1張，總36張原片圖。

## 待接續

- 主講與直播兩篇映射已整理，待 root 審閱與整合。
- 課表整列仍為 in_progress。AACL 261頁只完成Part4（133–176）；其餘1–132、177–261尚未製成完整講義。
- Min、Wei論文只以本紀錄列出的已讀範圍作為依據；未把未讀附錄標為已讀。
