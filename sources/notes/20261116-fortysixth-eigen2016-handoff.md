# 特徵值與特徵向量：作者交接

正文共68節，包含62節教學與6組詳解；24題選擇題、36題開放題。採用29張原片與24張計算圖，43格Notebook已實際執行，21格程式輸出18張PNG。作者已逐張讀完53張正文圖及18張Notebook圖。

- 正式草稿：sources/notes/20261116-fortysixth-eigen2016-lesson.json
- 來源閱讀：sources/notes/20261116-fortysixth-eigen2016-reading.json
- 原尺寸檢查：sources/notes/20261116-fortysixth-eigen2016-native-review.json
- 內容與公式：sources/notes/20261116-fortysixth-eigen2016-author-qa.json、sources/notes/20261116-fortysixth-eigen2016-author-math-qa.json
- Notebook：notebooks/20261116-eigen2016.ipynb
- 獨立數值：sources/notes/20261116-fortysixth-eigen2016-peer-numerical.json
- 實算圖與Notebook：sources/notes/20261116-fortysixth-eigen2016-peer-computed-notebook-review.json
- 原始來源互審：sources/notes/20261116-fortysixth-eigen2016-peer-source-preparation.json

主seed46、Notebook seed73與自訂練習共1645陣列、52687個保存值；獨立核算7219組、108799個值及844次列操作全部通過。原計算輸出保持固定。598式KaTeX零錯誤、零warning，59個本地路徑均存在。

原課從矩陣與幾何方向走到(A−λI)v=0，並完整求解兩個二階特徵空間、三階的重根平面及其基底。講義另接反覆相乘、剪切成長、複數旋轉、精確候選值與float64門檻。q50兩種實際殘差的運算順序已在Notebook中交代。

1488秒圖說已用λIv；1824秒保留原題的3與−2；440秒alt與T(v)=λv一致。rotation條件採180度整數倍，先修課直接具名〈線性函數換座標〉。請以最新草稿及分稿整合，正式畫面由root續收。
