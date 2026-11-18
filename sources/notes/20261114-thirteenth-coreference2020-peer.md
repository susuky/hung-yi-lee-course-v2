# Coreference Resolution 完整互審

**狀態：通過，可交正式整合。** 56 節正文、56 題與整份 Notebook 已完成全文校閱；來源、數值和所有採用圖片均已對照。模型權重、訓練結果與 Notebook 原有程式輸出維持作者版本。

## 數值與模型

獨立檢算共 **44,739 項、6,582,179 個數值、336,732 個精確值**，0 失敗。最大浮點差為 8.066843286e-06。NumPy float64 重新實作雙向 GRU gates、span attention、lexical 加權、mention MLP 與 pair MLP；Torch 僅用來讀取保存的 state_dict。

檢算涵蓋三份權重的全部 192 篇測試文件、最終權重的 192 篇驗證文件，以及各種候選預算下的先行詞與群組。群組重建、MUC、B³ 另寫計算；CEAF 採 bitmask 動態規劃做最佳配對。完整重建 1,152 篇語料與組合切分，並核對 2,304 筆測試解碼、192 筆驗證解碼、192 筆 oracle-mention 基準與 768 筆跟做解碼。

最終固定權重的跟做 F1 為 K=8：0.6425076053、K=10：0.7998516614、K=11：1、最大寬度 2／K=18：0.9282331512，與正文一致。零分 null、全部正確 antecedents 的 marginal loss 及梯度、higher-order gate、Entity Equalization、WikiCREM 和兩路 copy 的小算例也已獨立重算。

報告：20261114-thirteenth-coreference2020-peer-numerics.json。獨立程式：.qa/20261114-thirteenth-coreference2020-peer-numerics.py。

## 來源與圖文

完整核讀 113 段 ASR 文字、官方 21 頁 PDF、21 張 PPTX 與 9 份非空講者備註，以及 9 篇論文共 74 頁。逐張原尺寸檢視正文採用的 **34 張 960×720 原幀與 9 張實算圖**；另外打開 7 張關鍵論文頁核對公式與表格。核讀方式是 ASR 文字、原幀、投影片與論文相互對照。

兩處實質圖文錯配已修正：

- **Table 4 的紅色標示。** 原稿說依不同顏色追群組；原論文 PDF 第 8 頁明定，每列粗體括號是模型預測的一個 cluster，紅色深淺代表 head-finding attention 權重。paper-good-cases 的正文、alt、caption，以及 Notebook 的 attention 說明已依此改寫。
- **Charles 例子。** 原稿泛談 she 的女性候選；原圖第 4 列實際把「Charles 與 Camilla」、「their」、「Charles 與 Diana」合在一群。新稿具體說明前兩者同指，第三者更換了一名群體成員。來源定位為 PDF 第 8 頁 Table 4 與第 9 頁錯誤分析；第 44 題也同步改用這個例子。

另外已修正：

- Entity Equalization 的 prefix 明列「截至當前 i，包含 i 本身」，對應 PDF 第 3 頁。
- 1858 秒負例是「舉起他的拳」；1980 秒圖是 ELMo／BERT 預訓練模型；2205 秒只出現兩端與 attention 分數，2250 秒才接上加權和。
- 2925 秒畫的是 Seq2Seq 輸入／輸出；3150 秒覆蓋的是課堂示意句的 he。正文保留 WikiCREM 訓練遮人名、代名詞題推論遮代名詞的流程。
- 圖 02 左側為全部 1,400 步 mention loss，右側為後 1,000 步 antecedent marginal loss；三階段表格的 1,400 步改明示為累計更新數。
- Coarse-to-fine 的原法剪枝排名補齊兩個 mention scores 與 bilinear score；手算明列只觀察 bilinear 項。
- span／attention／marginal 訓練定位改為 2017 PDF 第 4 頁，剪枝規則與超參數分列第 4、5 頁。Higher-order 公式與結果分列第 3、4 頁；其他 B³、CorefQA、WikiCREM、Utterance ReWriter 連結也按實際內容分頁。

完整逐項修正前後內容：20261114-thirteenth-coreference2020-peer-fixes.json。作者 helper、獨立 parts、draft、source-clarifications 與相關 Notebook Markdown／builder 已同步；未執行 assemble。

## 習題與 Notebook

56 題答案及題解已逐題讀完。第 17 題改用實際原幀中的負例；第 44 題改用實際 Charles 群體誤併案例。選項以 seed 20261114 重新排列，55 個既有正確答案文字維持原值，第 44 題依新題意重寫。選項分布為 0：11 題、1：18 題、2：17 題、3：10 題；作者題目 helper 與 draft 完全一致。

Notebook 共 40 格、20 程式格，執行序號 1–20，0 errors、9 張內嵌圖。所有 source 與文字輸出已核讀。此次只更新 Markdown：補 Table 4 標記意義、按候選 token 數放 MASK、coarse 排名說明，並把候選預算跟做改成以 ROOT 組合路徑的 runpy 呼叫。原有程式格與輸出逐格保持相同。

## 格式

獨立檢查結果：

- 18 條 KaTeX 全通過；HTML 解析前後的公式內容相同。
- 43 張圖尺寸、alt 與 loading 屬性通過。
- 93 次本機引用、61 個不同路徑皆存在；39 個 PDF 頁面連結皆在頁數範圍內，引用位置已人工核對。
- 15 張表具 caption 與可鍵盤捲動容器；3 個 pre 可鍵盤聚焦。
- draft、各 part 檔、獨立題目檔與題目 helper 相符。

格式報告：20261114-thirteenth-coreference2020-peer-format.json。閱讀紀錄：20261114-thirteenth-coreference2020-peer-reading.json。

沒有待修內容。桌機與手機實際頁面檢查由主根整合後完成。
