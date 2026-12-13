# 微調與遺忘：全文、來源與數值覆核

日期：2026-11-10  
校閱：root  
結論：全文與數值通過，可在最後渲染檢查後轉為 ready。

## 實際閱讀範圍

完整讀完初稿的32節與16題，再逐項比較最新稿 .qa/finetuning-forgetting-draft.json（SHA 56372bb7e09964e52caf26baf31be284b55a866f4dd65a6b7d21713175dcd46e）。最新差異只有4節的來源定位／實驗設定及1筆LAMOL來源閱讀說明；全數讀完。原8個anchors、forgetting互動與相關章節銜接均保留。

完整閱讀原336行 experiments/finetuning_forgetting_examples.py，再檢查到337行最新版的逐行差異。原執行 SHA ffef20667e67410e8ee3b326585bf8909452cdab95765f7f32a31b539e344d80；現版 SHA 5df9e2f96fb1338fd694d85f82bcf8121f482935bb0866b760431e414a26b506。差異為docstring與舊任務圖的y軸範圍，數值核心一致。

結果 SHA ed4f7e84119bada078c926da86b2c1d34a1ad9a886328ebc437083cdfbd278e8。全部語義群組與27 checks已讀；六組訓練各8×8增量、8個奇異值、21筆checkpoint全部逐組查看。未重跑原訓練。

作者完成1834 cues與61頁投影片全文、41張候選原幀檢視，正文採32幀。Root另實看652、1446、1680、2378、4120、4408秒六張原幀，以及weighted-objective、replay-rank-training、token-mask-gradients三張新版實算PNG。圖說方向、數值、原表欄位與顯示均吻合。

## 核對重點

- 人工構造的4筆輸出清楚標示來源；內容／格式／共同成功率各自按同一筆判斷，格式驗證與情緒答案的規格一致。
- 一維最優解4/(1+lambda)、w=1更新的.345增量、w=0的一階零與.08曲率代價正確。
- LoRA的A/B形狀、sBA、4096×4096的1/128參數比及B零初始化的兩步梯度吻合。
- 六組均400×64次樣本曝光。Replay為19200新＋6400舊；new-only為25600新。固定最後checkpoint，rank-2共同解存在，rank-1母體.5與有限高斯樣本約.483分開標明。
- 全矩陣new-only舊loss的母體.625與實測.628448865一致；replay的舊損失前期上升後下降，圖說和完整軌跡一致。
- 固定初始reference的PPL選mask；retained-token mean是本篇明定的reduction，空mask跳過更新。被遮target的直接logit梯度為零，保留的前文embedding仍經下一步收到梯度。
- SDFT3.6到8.0重算+4.4pp；SSR的-31%/-5.8%按44.7相乘；DeSTA2 caption-only56.78與後續任務內微調74.45各自標示。
- 16題的正解位置、推導與數值逐題核對，無待修內容。

## 原論文實際核對

- 2405.09673v2：官方PDF方法與§§4.1–4.3；rank16/64/256、alpha=2r、程式與數學的matched-learning比較。
- 1909.03329v2：pp3–6全文與p2章節標題；§3.1格式、§3.2共同QA/LM目標、§3.3任務生成符號；Table2 SQuAD72.3與Other75.5；Table4五任務task-specific gamma.2=74.3、真實資料gamma.05=74.5、multitask76.6。
- 2402.13669v1：pp3–5；用gold協助改寫、驗證失敗回原答案、Table1與LoRA設定。
- 2409.04787v1：pp3–6；可接受自答／gold選擇及Table6的相對百分比。
- 2402.11192v4：pp5–9；教師答案、篩選子集、最小修訂、Table5與模型分組。
- 2401.05605v1：pp2–7；起點argmax target的cross-entropy、WikiText103、rsLoRA設定。ARC對照為6400筆／200更新；主曲線為260步並排除前50暖身。
- 2409.20007v1：pp2–4；Whisper語音特徵與轉錄文字、指令三種student輸入，凍結Whisper／LLM、22.3M adapter、154.95小時、48任務及兩種訓練版本。
- 2501.14315v1：pp3–9；Eq1負對數排版、固定初始reference、Table2、Table3與Figure3標籤差異。

## 已完成修正

1. 將Scaling的ARC200步對照與260步主曲線拆開。
2. LAMOL五任務表改為Table4，74.3明指任務專屬生成符號。
3. LAMOL方法章節改為§§3.1–3.3，top-k設定另指§4。

另讀完 math-cross-finetuning-forgetting-20261110.md（SHA 39dd189bfe62486a55645e0953079e9e005a84d2713fb2f4abe09376263cd58f）：82項獨立代數／矩陣核對通過，評估使用保存權重。原始訓練與重算範圍分開記錄。

正文與來源覆核無剩餘修正。後續由root整合正式來源紀錄、strict build，以及桌面／手機實際圖文與互動驗收。
