# 正交投影：計算與 Notebook 獨立互審

結果：passed。27 張主文計算圖、Notebook 的 19 張圖與完整 43 格內容已讀完，顯示修訂也已逐張複看。

## 精確與浮點數值

主資料、seed73 與自訂資料共 7,685 個陣列、380,260 個保存值。獨立核對 62,119 組比較、741,843 個值及 1,719 個列運算，全部通過。所有 JSON 精確式和 NPZ 浮點陣列均已覆蓋。

重算從輸入矩陣開始，以獨立 SymPy 消去求基底、正交補和投影；最短係數另解 C 與零空間轉置合併的方程。近平行案例逐一核對解析奇異值、浮點 Gram、QR、lstsq 的秩及實際重建誤差。

## Notebook 操作

Notebook 為 43 格、21 格已執行程式、19 張圖，沒有錯誤。76 組實際改參數執行通過 21,726 組比較、119,558 個值、787 個列運算。圖示修訂後另執行 8 組，通過 2,836 組比較、6,987 個值、81 個列運算。合計實際執行 84 次可調格。

設定涵蓋零方向、零向量、零欄基底、相依欄、奇異換基底、觀測筆數變更、重複 x、多項式至七次、Q=100、全部十二個新矩陣與距離分解。兩批共 16 張控制案例圖皆已原尺寸讀取。

## 圖形修訂

主圖 12 的座標改放外側圖例，主圖 19 的負值改放柱內。Notebook 的 v、w 使用不同標籤位置；奇異換基底顯示為改後欄空間；距離圖用灰色表示候選總量，藍橘表示最短距離與位移平方。三葉蟲欄位名稱及可改資料筆數的說明也已對照來源。

## 來源閱讀

讀完 31 頁 PDF 文字、31 張 PPT 與 8 則實質備註、161 段 ASR，另讀 MacLeod（2005）印刷第 44–53 頁全文與原始資料表。原課六頁重點公式及論文第 46、47、52 頁已用原尺寸圖核對。

## 報告

- 20261116-fiftyfirst-orthogonal-projection2016-peer-numerical.json/.md
- 20261116-fiftyfirst-orthogonal-projection2016-peer-main-native.json/.md
- 20261116-fiftyfirst-orthogonal-projection2016-peer-notebook-controls.json/.md
- 20261116-fiftyfirst-orthogonal-projection2016-peer-notebook-display-controls.json/.md

未通過項目：無。
