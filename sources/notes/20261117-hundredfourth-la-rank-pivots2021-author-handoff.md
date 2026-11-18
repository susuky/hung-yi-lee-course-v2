# 第104批交接：主元欄、Rank 與可解性

五支影片、217段完整ASR、45頁PDF、45張PPT與20則備註已讀完。每6秒抽幀加片尾，共1,052張候選幀；36張接觸表全讀，31張入選原幀逐張原尺寸核對。

## 成品

- linear-independence-solutions-2016：65節、85圖、60題；以第102批正式合併後80圖為基底，追加5張原幀。
- rref-structure-2016：70節、80圖、60題；追加26張原幀。
- 合計29個既有段落追加圖文，0新章節、0新題、0新Notebook。

完整候選：sources/notes/20261117-hundredfourth-la-rank-pivots2021-full-candidate.json。追加段：sources/notes/20261117-hundredfourth-la-rank-pivots2021-separate-existing-patches.json。圖與來源路徑見JSON交接檔的 files。

## 讀者會多看到什麼

欄對應定理的兩種證明、主元欄的讀法、方形與長方形矩陣的RREF，以及「指定b有解」到「每個b都有解」的原片畫面，接在原有完整推導旁。原有兩篇120題與可改參數Notebook沿用。

原片的第一列第五項印成5，右側RREF卻對應1。圖說指出兩個版本各自的rank、nullity和解；既有推導完整保留。nullity的零列說法在原片有紅叉，講義照原意說明n-r與m-r。PDF缺字的三張矩陣改用原影片可見的完整畫面。

## 執行

精確運算28項、16組矩陣：f86936ddcf1f47f08cad812aa05894ff，exit 0。
候選建置：d1910d20a9004f119f6d51e8ad0f2a76，exit 0。
KaTeX strict：1,482條公式通過，5cef7f524c864c968b84eca101fa798b，exit 0。
圖文HTML：31圖的檔案、尺寸、alt與圖說齊全，9d6785ef420f432f871ca9f28495ef87，exit 0。

## 正式整合

獨立peer由96代理接手。根代理可沿 .qa/20261117-hundredfourth-root-integrate.py 與 .qa/20261117-hundredfourth-root-finalize.py 整合及收尾；兩支都尚未執行。整合程式會fresh讀兩篇正式稿後追加，並回填60列課表中缺少的PDF頁碼錨點。正式UI紀錄填入 .qa/20261117-hundredfourth-la-rank-pivots2021-ui-final-payload.json。
