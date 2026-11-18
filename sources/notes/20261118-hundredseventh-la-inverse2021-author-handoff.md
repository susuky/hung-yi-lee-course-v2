# 第107批：逆矩陣原片交接

候選保留原有77節、60題與可改值Notebook，追加30張原片幀，合計96圖。28個段落追加包含27個推導段與四片影片入口，沒有新增重複題目。

## 內容與來源

四支影片全長共4054.715秒，142段ASR、681張候選幀與23張接觸表已讀。28頁PDF、28張PPT與7則備註已全讀，30張採用原幀均逐張原尺寸核對。三年課表共39列，39個PDF原頁碼完整保留，其中12個為第1頁。

基本矩陣PDF第6頁把E₂中央顯示為+4；標題、前頁與影片的操作是乘−4。正文接上546秒原幀，明寫逆操作乘−1/4。物料目標使用780秒原幀，已出現完整的(170,240,150)。多因子逆的圖說區分公式排列與對向量的實際作用順序。

## 檔案

- sources/notes/20261118-hundredseventh-la-inverse2021-additions.json：root沿section id合併的delta。
- sources/notes/20261118-hundredseventh-la-inverse2021-full-candidate.json：完整可讀候選。
- sources/notes/20261118-hundredseventh-la-inverse2021-content-draft.json：28個append與15張來源卡。
- sources/notes/20261118-hundredseventh-la-inverse2021-source-reading.json、sources/notes/20261118-hundredseventh-la-inverse2021-source-comparison.json：閱讀範圍、15組來源與既有內容對照。
- sources/notes/20261118-hundredseventh-la-inverse2021-author-qa.json：98條公式與30張圖的格式檢查，舊內容保留通過。
- sources/notes/20261118-hundredseventh-la-inverse2021-author-pageanchors-review.json：39筆PDF頁碼及原始課表列。
- sources/notes/20261118-hundredseventh-la-inverse2021-peer-review.json：獨立peer canonical。
- .qa/20261118-hundredseventh-root-integrate.py、-root-finalize.py：由root接手準備與執行。

## 整合順序

先合併107，再讓108從最新同章合併自己的append。正式講義、catalog、outline、app與README尚由root整合。作者candidate實跑71c83f39bad442408555014108ec506c與格式QA4621e192f1af476a8b03026826e7a76a均exit0。四片影音/抽幀/ASR原pipeline也已完整exit0。

來源入口與最後全頁檢閱由root收尾，peer正在封存最終保留與頁碼比對。
