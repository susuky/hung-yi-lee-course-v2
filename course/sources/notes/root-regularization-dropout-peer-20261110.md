# Regularization / Dropout：root 交叉審閱

- 日期：2026-11-10。
- 正式稿 content/lessons/regularization-dropout.json，SHA-256：b244786b21cf29c4fd6795042c3c69c1aaa14d26f9fe9fe49c65d2933871f203。
- root 完整讀取 29 節與 18 題。最終稿相對已讀原稿只有最優值符號 ^\* → ^\ast 及 ready 狀態；逐項差異核對通過。
- 原有 preference、l2、l1-adamw、dropout、scale、stop 六個錨點保留。
- experiments/math_regularization_examples.py：388 行全文已讀，SHA-256 d75cb8c104560521729d65a47b519fa83a4dfe957a7a42ffd13bc5e227bd9599。
- experiments/output/regularization-dropout/results.json：2106 行、20 組結果、95 項核對全文已讀，SHA-256 941c815c988e56a711cd31c77c50c557b29a8469b7e5ddc717001fd7ae5a5ffc。
- 已逐步核對 ridge 的資料 loss .41／懲罰 .89、特徵尺度與 ReLU 重參數化、L1 soft threshold 與固定步長振盪、SGD 衰減等式、動量的 1.43／1.52、逐座標縮放、Adam/AdamW 三步 m/v 與偏差修正、grad=None、參數群組及衰減乘積。
- 已核對 Dropout 的平均與變異數、同次前向反向遮罩、跨樣本／特徵共享、四遮罩 ReLU 平均 1.5、softmax 算術平均 .620503 與正規化幾何平均 .731059。
- 16 種遮罩的機率、loss、梯度與 100 步更新結果全部已讀。期望 loss=4/3、梯度=(11/6,-13/6)、最優權重=(.45,.15)、最小期望 loss=.125；Early Stopping 的兩方向收縮與有效係數也已核對。
- root 實看三張實算圖 l1-l2-shrinkage.png、four-mask-averages.png、dropout-regression-objective.png，以及原片 frame-003970.webp、frame-005039.webp。原圖 L1 左式的 1/2 與右式係數差已在相鄰圖說直接交代；四遮罩線性平均圖與本文算式相符。
- 作者完整讀取 xki61j7z-30 的 1807 段字幕與 52 頁課程 PDF，並逐張檢視候選原幀。
- root 另讀 Dropout 原論文 §5.1、§9.1（https://jmlr.org/papers/volume15/srivastava14a/srivastava14a.pdf），確認逐樣本抽樣與線性回歸的精確期望；AdamW v3 §2/Appendix A（https://arxiv.org/html/1711.05101v3）及 PyTorch2.15 AdamW 演算法確認縮放約定。Maxout 模型平均段落已在 activation 交叉審閱中讀取。
- 作者 render 紀錄 sources/notes/author-math-regularization-dropout-render-check.json 已完整讀取：397 個 KaTeX 公式、76 個本機引用、兩段實跑 snippet 與 HTML 保留檢查通過，無 issues。
- 內容交叉審閱：通過。瀏覽器驗收另記。


## 純文字練習欄位修訂

練習第8題的題幹／解析及第18題解析移除 code 標籤，保留 grad=None、grad is not None、no_grad 文字與全部數學。root 逐欄比對正式稿，只有這三個字串改動；正文、選項、正解與數值不變。
