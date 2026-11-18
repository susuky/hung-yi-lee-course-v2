# HW13 網路壓縮講義：整合者全文覆核
日期：2026-11-10
結果：通過，可將已覆核草稿正式標為 ready。

## 核對版本
- 草稿：.qa/network-compression-workshop-draft.json
- SHA-256：1f59a213eea3870c6f1b131d5374b132fce44d5e5378d7d54a6f9bde830d727b
- 完整閱讀29節正文、12題及解析、所有來源說明；前18節與前次已讀版本逐項相同。
- helper：experiments/network_compression_workshop.py，9aff1c6efc23d93156316f50c0612ccefa7181ec22a2fd7758617a7f2244cbc9；688行全文已讀，最後一處改動為圖表y上限33→35。
- 結果：experiments/output/network-compression-workshop/checks.json，e2cc40e53febd3595a371aa39ca62c51640d67f5a671f423cdf68f5e4a359af8；全部語意群、54項檢查、三組各四輪、原80輪160列、106層成本紀錄均已讀。
- 片段驗證：.qa/network-compression-workshop-snippet-check.json，b0483e5ca6d0ae00ab6331dc5388da3b5bed211d4cb17ea0c0b82f0366e98c84；162行全讀，16段parse、13節實接執行，額外只更新新學生一次，主實驗權重與紀錄保持原版本。

## 來源與圖像
整合者逐張實際檢視六張原片：00350、01069、01439、01649、01838、01967；對照DW/PW、groups連線、87,907參數、soft loss TODO、偽標籤順序與49,907示例。三張實算圖 mini-training、model-costs、official-saved-history 皆實際檢視。作者完整閱讀及全部採用原幀的逐張紀錄另存各source note。

原文核對範圍：Hinton et al. 1503.02531 §1–2.1（同溫度、T²、去平均logit高溫近似）；MobileNets 1704.04861 §3.1–3.4（DW/PW、BN/ReLU、MAC與width／resolution）；PyTorch 2.15 KLDivLoss與Conv2d的輸入方向、分母、groups、shape。正文表達與來源及數值一致。

公開封存老師的驗證紀錄 sources/notes/catalog-network-compression-teacher-validation.json（45285df6f4926b842f3023261df0ec86b82e33e0e6417e7d68db213f58bb2601）已完整讀取，包含實際來源、受限載入、完整架構、122組state schema與新建模型strict載入後固定輸入差異0。正文標明封存來源與未知訓練歷程，33/33只對應本次固定驗證切片。

## 數值與教學決策
- 87,907參數原學生、62,219參數CompactStudent、11,182,155參數老師與實際shape一致。
- 原soft_loss=0使總loss為半份hard CE，正文沒有將Adam更新誤寫成固定減半。
- KL方向正確；batchmean與mean相差類別數，T²補償與中心化logit極限均已對上結果。
- 三組24次更新皆由最低validation CE選epoch1，3/33如實呈現；老師agreement與soft占位零未用來比較。
- BN參數、autograd與train/eval分別解釋；augmentation讓師生看同一個images tensor，固定裁切cache條件寫明。
- 未標註member與標籤配對、逐張驗證平均、原80輪的69／76／80三種選擇與checkpoint深拷貝正確。
- 參數、MAC、實測延遲分欄；CompactStudent的收益明列同時含提早降採樣與DW/PW。
- 保存與讀回核對實際為logits差異0；恢復訓練的額外state需求寫在可操作步驟中。
- 11張測試的原Id保存且預測全為4；後續完整資料與公平比較流程可接續使用。
- 12題的正解與解析全部覆核，沒有發現待修正內容。

正式版本與草稿只應差status。共享來源整合、路線及桌機／手機頁面驗收由整合者接續。
