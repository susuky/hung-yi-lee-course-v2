# MultiBERT 獨立互審

**結論：通過。** 作者完成所有來源定位、圖說與題解修正，最後版本已 fresh-read；目前沒有待修項。

## 核讀範圍

完整閱讀 54 節正文、56 題及題解、41 格 Notebook（20 程式格，execution 1–20，0 errors），以及兩份實驗程式共 695 行。原片完整 81 段 ASR、兩段補轉的 50 cues、官方 25 頁 PDF 與 PPTX、依 relationships 對應的 15 份非空 notes 均核讀；7 篇原論文共 71 頁讀完。22 張採用原幀與 9 張實算圖全部以原尺寸逐張檢視。

來源條件已核對：問答採公開 dev 評估、Fake-English 的固定 Unicode 位移、XTREME 的語言聯集、MDS 的來源與目標方向、完整輸入的 token conversion、CR 排除共用詞，以及 NLI 的 target-dev α 選擇。原研究、課堂圖與本篇固定樣本實驗的條件在正文中分別交代。

## 獨立數值

另寫 peer 程式，從原始 mBERT checkpoint 重新編碼全部 **1,292 句**（780 個 UD 句、512 個 Tatoeba 句）。以獨立 NumPy pooling 與 float64 矩陣運算重建 12 個保存分類器、全部語言中心、平移 logits、逐詞 CSV、混淆矩陣與句子排名；以 768 維 primal ridge 核對作者的 128 維 dual 解。沒有呼叫作者的模型或評分 helper，也沒有執行訓練更新。

共 **21,917 項檢查、48,662,308 個數值與 87,551 個文字值通過**。最大絕對差為 7.3702×10⁻⁶。另核對 12 份 128×128 檢索分數與全部候選排名、11,994 筆 CSV、PCA、中心化均勻 softmax 的梯度、課堂 MRR＝15/28、平滑抽樣與 NLI 增益。

固定第 6 層 POS 三語結果、語言 probe 的 73/240 與 225/240、檢索第 8 層的 100/118/98 個首選，以及原始／中心化／ridge 的完整排名皆與保存結果一致。各語言來源、三種平均的權重、calibration/test 去重與 target POS 標籤使用範圍已核對。

## 修正驗收

- 問答來源改為 §2.1／PDF2，起訖頭另連 Appendix A.1／PDF7。
- 245 秒圖說移除不存在的紅框；640 秒 alt 依四類九任務與 Combined Score 描述；795 秒字典表位置改左側。
- NLI 準確率用 %，增益用百分點；混淆圖對角線改為「預測正確的詞」。
- 檢索錯句的詞彙對應改為 whatever／tells。
- 第 16 題直接寫各數值對應的指標，避免選項打散後順序歧義。
- 第 43 題精確寫每詞 NUM logit 的固定減量，並列其他類別也各有偏置。

這些修正只涉及來源與描述，保存模型、數值和 Notebook 運算維持原版。

## 格式與跟做

42 條 KaTeX 全數解析成功，31 張圖尺寸與 alt、59 個唯一本機路徑、17 張可鍵盤捲動表格及 1 個可鍵盤捲動程式區塊通過。Notebook 重載模組、固定特徵重用與重新編碼的開關可直接對照程式；第 11、16、18 個程式格分別重算 logits、ridge 與完整候選排名，正文格號相符。

詳細紀錄位於相同前綴的 -peer-numerics.json、-peer-reading.json、-peer-format.json。

Reviewer：/root/fifth_kd_resume
