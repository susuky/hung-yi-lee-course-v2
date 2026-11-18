# Regression 2017 完整互審

狀態：passed。審閱者：/root/resume_transfer_peer_rl18。

## 閱讀與圖面

完整閱讀179段原片逐字稿、72節正文、24題互動題、48題演練與解答，以及41格Notebook的全部程式和文字輸出。官方39頁PDF、39張PPT與12則實質notes；同年秋季HW1相關36頁PDF、35張PPT與3則notes；Bishop §1.1印刷頁4–11（PDF24–31）全8頁；OpenIntro75筆相關8欄與27欄定義，均已讀完。HW1共用閱讀紀錄保留在導論作者reading-progress。

60張正文圖、17張Notebook輸出和16個額外原頁全部逐張原尺寸檢視。四處原幀圖說已修正：885秒沒有箭頭；480秒右側為輸出；1245秒標示加總、模型預測與平方誤差；1335秒明列藍紫／紅黃色對應。現有PDF20、21頁含1/10，錄影公式未印；老師口頭補充與正文相符。四次式測試誤差28.8／28.2的兩份原圖讀值保留。現有PDF34頁是Caterpie的w3，錄影誤寫w4。

## 獨立數值

以獨立NumPy、QR最小平方法、解析梯度與逐步更新核算124組擬合及4,679次GD更新；5,348組、389,739個數值全部通過，最大scaled誤差4.109147590093522e−11。核對所有分割預測／指標、選模、基底與懲罰轉換、截距平移、秩不足、2/L邊界與標準化。三seed的導數RMS局部上升、特徵放大後發散、九次外插的大幅振盪均維持實算結果。

## 修訂與同步

類別模型改寫為把共同x欄換成四個交互項，因此5欄變8欄；正文、互動題解析和Notebook markdown同步。演練28改正為「各類別原本獨立係數被誤寫成同編號」。六份parts、draft、題庫與selected-assets同步；Notebook數值及圖像輸出保留。

217條公式KaTeX零錯零warning；正文73個本地href連結存在，60張圖片尺寸與alt完整。六份parts與整稿一致，24題互動題一致，開放題計數48。Notebook41格／20程式格均已執行、17PNG、零error。

詳細報告：20261115-twentyfourth-regression2017-peer-review.json、-peer-reading-progress.json、-peer-native-review.json、-peer-numerical.json、-peer-qa.json、-peer-fixes.json。
