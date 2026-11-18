# VC2（CycleGAN、StarGAN、Blow）獨立互審

- 日期：2026-11-14
- Reviewer：`/root/final_links_images`
- 結論：**通過，可交 root 整合。**
- 草稿：`sources/notes/20261114-seventh-voiceconversion2-2020-lesson.json`

## 實際閱讀範圍

全文讀完 38 節與 40 題；讀完 `experiments/voice_conversion_cyclegan_2020.py` 332 行及 Notebook 全 20 格。Notebook 的 11 個 code cells execution count 為 1–11，沒有 error output。已對照 results、兩組 CycleGAN 權重、20 參數 flow 權重與 flow-examples.npz。

完整閱讀原片 JUWVuF2ucTk 的 52 段 ASR（0.46–1464.55 秒），與 1464.5522 秒原片、官方 Voice Conversion v3 第 26–43 頁交叉對照。涵蓋第二階段 Patcher、判別器與分類器、CycleGAN 雙向循環與 identity、StarGAN 共享 G／條件 D、原圖省略的 classifier、方法組合、Blow 及最後收尾。

論文實際核讀範圍：Chou 2018 第 2–4 頁；原始 CycleGAN 第 3–5 頁；CycleGAN-VC2 第 1–4 頁；StarGAN-VC2 第 1–4 頁；Blow 主文第 1–8 頁。課件與論文的設定有在正文分開交代：例如課堂概念使用的 least-squares loss、Chou 原法的 WGAN-GP、CycleGAN-VC2 的 35 維含第 0 MCEP，以及作業程式另一份 36 維設定。

## 原尺寸圖檢

逐張檢視全部 22 張 960×720 原片幀：105、180、250、285、320、425、500、540、620、660、700、780、820、860、900、980、1100、1180、1220、1260、1408、1438 秒。每張的箭頭、條件標籤、固定模組與圖說均對上。全部 6 張實算圖亦以原尺寸檢視，包含 1971×618 的條件 flow 圖；圖中數字與結果檔相符。

互審後作者完成三項修正，已 fresh-read 驗收：

1. Patcher 圖 03 的 caption 改成每組雙柱比較同一特徵的固定 Decoder 與加入 Patch 後結果，1a、1b 才是第一筆的兩個特徵。
2. 285 秒圖的 alt 對齊實際可見內容，改成 Decoder 的生成輸出接到判別器，判斷 real or generated。
3. ASR metadata 標記 reviewed=true，記錄 52 段全文與原幀／官方 slides／論文的對照；原始 cues 保留，技術詞修正連到 reading record。

## 獨立數值核對

結果：**503 項檢查、10,842 個 scalar values，全部通過。** 記錄存於 `sources/notes/20261114-seventh-voiceconversion2-2020-peer-numerics.json`；獨立檢查程式為 `.qa/20261114-seventh-vc2-peer-numerics.py`。未 import 作者模組，未呼叫作者訓練函式，未覆寫作者輸出。

以解析式與 NumPy 重算：

- 五點正反配對、cycle=0、排序 MSE=0 而配對 MSE=8 的反例；abs identity 反例的 cycle、identity 與配對誤差。
- 兩組 affine CycleGAN 共 82 筆歷史紀錄的所有評估指標，以固定 257 點網格的解析動差重建；兩個 G/F 合計 4 參數、每個 D 321 參數、總數 646。
- 固定 encoder／decoder／critic／classifier 下，10 參數 Patcher 的解析梯度、梯度範數、一步 SGD、loss 1.182083→0.943755 與第一筆修正量。
- 條件混合範例的 pooled MSE=0 與每個來源 MSE=2。
- Flow 的正反函式、Jacobian 解析值與有限差分、logdet 符號與手算密度 0.0348736。
- 保存的 20 參數 flow 對 1,024 組測試資料的 latent、轉換、重建、配對誤差；重新建立文件指定的訓練／驗證隨機樣本，獨立核對 NLL。
- 各條件採用正交座標旋轉時，prior 密度與 absolute determinant 的保持性。正文清楚把此段列為數學推論。
- Feature matrix 的 L1 sum、MAE、squared sum、MSE 與 L2 norm 尺度。

浮點容差依實際精度設定：float32 CycleGAN 約 1e-6，Patcher 約 4e-7；float64 閉式與 flow 約 1e-12。檢查紀錄逐項保留比較值、最大誤差與容差。

## 文字、題解與可閱讀性

40 題答案及解釋全部對上來源、手算或實驗。兩種 CycleGAN 初始化的配對方向差異、訓練資料獨立抽樣與保留配對測試答案、Patcher 更新時保留輸入梯度、StarGAN 回程換回來源條件、正方向 flow 的 logdet 正負號，都能從正文接到程式。

現有 KaTeX helper 檢查 **138 式、0 errors**。28 張圖片的原檔尺寸、HTML width/height、alt 全部符合；首圖 eager。35 個不同的本地路徑全部存在。12 表具 caption、thead、scoped th 與可鍵盤操作的水平捲動區；3 個 pre 具 tabindex=0。這次互審未操作瀏覽器；頁面整合與實際寬度檢視由 root 續接。

沒有待修項目。
