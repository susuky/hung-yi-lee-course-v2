# 深層究竟省下多少？作者交接

狀態：author_complete_pending_peer。課程 deep-vs-shallow-2018，公開影片 qpuLxXrHQB4，2018-03-09 公開；影片沒有標示錄影日期。官方列 mlds2018-spring-t01-r004。

## 成品

- 完整稿：sources/notes/20261114-twentieth-deep-vs-shallow2018-lesson.json，56 節、56 題選擇題，另有 2 個完整手算示範。
- 45 張採用圖：28 張原片、14 張實算、3 張 HW1-1。49 張原片候選都已逐張 native 檢視，所有採用圖亦已檢視。
- Notebook：notebooks/20261115-deep-vs-shallow2018.ipynb，31 格、19 程式格，全執行、0 error；9 張 PNG 全部 native 檢視。
- 433 個 KaTeX 公式全部解析成功，沒有遺失本機連結。
- 七份 part 與最終稿同步；正式 app 與 catalog 交由 root 整合。

## 核心推導與教材決定

從單段最佳直線 q=(2a+ℓ)x−a²−aℓ−ℓ²/6 出發，中心化後殘差 t²−ℓ²/12，逐步積分出 ℓ⁵/180。Hölder 給出 n 段平方積分 1/(180n⁴)，開根號後為 1/(√180 n²)。等距插值整體下移 1/(6n²) 是連續可達構造。

正文分別計算端點插值、最佳 L2 與 minimax 三種目標；給出淺層 ReLU 係數及可實際 forward 的深層網路。深層的每個密集層形狀、參數欄位、非零係數各自列清楚。n=2^m 時淺層 3n+1、此深層構造 17m+7 個密集參數欄位。

後半逐篇解讀 Eldan、Telgarsky、Safran、Yarotsky、Liang、Mhaskar。各自的誤差範數、函數類、輸入分布、層數計法、啟用函數與權重選擇條件都保留。Yarotsky 2017 v3 第 9 頁印刷 M²/8 係數會得到 xy/16，正文用 2M² 並附精確平方代入。相關第二講連至 deep-network-expressivity-2018。

## 實驗與 Notebook

experiments/deep_vs_shallow2018.py；結果 experiments/results/deep_vs_shallow2018/。

18 組可移動節點訓練：x²、x⁴ × 4、8、16 段 × 11、29、47 種子，每組 1,600 更新。給定節點時透過全域連續分段線性質量矩陣求最佳節點高度；Adam 更新 softmax 長度。另有固定八段直接訓練高度 1,800 更新。主實驗共 30,600 更新。

Notebook 從零新增六段 x²、x⁴ 各 600 更新與六段高度 600 更新，共 1,800；合計保存 32,400 個 optimizer steps。所有初末值、梯度、Adam 超參數與完整軌跡保存 NPZ，無須重訓。

主要數字：
- 八段 x² 最佳平方積分 1.3563368056e-6。
- 八段 x⁴ 由等距 9.9060664569e-6 降為 2.7610432609e-6，ratio .278722464958。
- 十六段 x⁴ ratio 約 .27245；曲率密度漸近預測 .2646107470。
- 十六段 seed29 的微小收斂差與晚期 Adam 波動保留。
- Notebook 獨立 NumPy 重算 18 組 final，平方積分最大差 3.117e-19，節點高度 7.772e-16；六個 logit 差分最大差 1.525e-9。

固定分段的自由度 n+1；可移動節點為 2n，正文以相同段數作比較。HW 原指定的同參數架構比較連至前兩講。

## 完整來源閱讀

537 段創作者字幕；DeepStructure v9 PDF 55 頁、PPT 54 張與 5 則 notes；HW1-1 32 頁。八份論文文件共 150 頁（含附錄與參考文獻）全文閱讀：
Mhaskar 7、Eldan 34、Telgarsky 23、Safran main 9、Safran supplement 14、Yarotsky 2017 v3 31、Yarotsky 2018 v1 15、Liang v2 17。

完整路徑在同名 handoff.json 的 source_fullscope；reading-progress、native-review、selected-assets、notebook-native-review、author-qa 各自保留逐項記錄。23 張關鍵原頁另經 native 檢視。

## 待辦

Sequence 代理完成獨立 full peer；root 接入正式網站並檢查手機、桌機。
