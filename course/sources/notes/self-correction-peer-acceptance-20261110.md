# 對比解碼／自我修正交叉覆核接受紀錄

日期：2026-11-10  
結果：PASS

## root

root 完整讀 contrastive-decoding 22 節／10 題與 self-correction 28 節／14 題，並再次讀正式檔的全部變動。正式 SHA：

- contrastive-decoding：fef6fae57a2c431e40a2b0af7d7fa976f070329dd6cdce58f9a65c3d20dcb588
- self-correction：be5b90aaf9ace31125a582c2fbf6c5feb0be59edb8a4ae7cfcc7e5d854ef4161

實際範圍還包括兩份主 helper、主要數值群組、兩個 playground 全部程式與完整輸出、兩份 math peer 紀錄。root 獨立核對全序列 power target、uniform proposal 的 4×4 MH 矩陣與詳細平衡；另讀 MTI v1 方法段及 Power Sampling §3–4 原文。

root 原尺寸看過 guidance-strength、revision-rounds、pass-at-k 三張實算圖，並核原幀 3190（CL/CS 表）、3535（GenRM 成本圖）、2220（ω／負提示消融）。最終回覆為全部 PASS。

已納入的修訂：ACG／LayerCD 名稱與位置、MTI 不沿用前例候選mask、228前綴／237含suffix、可改參數的playground、RLVR x/y 抽樣記號、GenRM輸出token計費、ReVISE訓練目的、2220圖說與來源PDF對應。第2題的HTML entity修正後已通過KaTeX。

## math_lessons

- sources/notes/math-cross-contrastive-decoding-numerics-20261110.md  
  SHA af37cb6bf70615a7c74b8a103d060b96ad1b81200f543dd174fc4006ad8ed427  
  全讀253行程式、397行結果、24 checks；獨立重算機率／JSD與另建的兩層精確cache例子。
- sources/notes/math-cross-self-correction-numerics-20261110.md  
  SHA b52328c26ecbb2103fee1a42538b7342ad93b22a3ffcc6ddef4a7db28e837a78  
  全讀313行主程式、790行結果、83行playground與162行輸出；29+4 checks；獨立重算所有群組與MH矩陣。

兩份完整peer紀錄已由作者讀完，均無待修事項。原片48候選／42採用幀與65頁PDF的作者範圍另列來源閱讀與逐圖紀錄。root的網站build／UI紀錄由整合流程保存。
