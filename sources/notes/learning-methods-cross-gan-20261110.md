# GAN 全文與共用數值交叉校閱

日期：2026-11-10。校閱者：learning_methods。結論：本次讀取範圍通過；沒有待修數學或數值。

## 完整讀取範圍

- 原稿：.qa/math-gan-draft.json，SHA256 aa0cab57ed66d408e20ffa44cb20ec1c381cf6df6cc922e6753396c7d7df6ae3；全部 26 節、18 題與解析已逐節閱讀。
- 原實跑程式：experiments/math_gan_examples.py，SHA256 16e838fdddf1dd89890fcf087b3c4920131a784e3733ce3c8d1785f60e362911；實際 245 行全讀。
- 原結果：experiments/output/gan/results.json，SHA256 bc6d148089a16414e4a46e33a0658116fbcc482446f910dfe5c91dfa15d69bc6；1247 行、20 群與 61 項檢查全部閱讀，兩個訓練例子各 13 個 checkpoint 均逐筆核對。
- 另以獨立 JavaScript 解析式、有限差分、CDF 面積與運輸邊際完成 309 項核對。證據：.qa/learning-methods-gan-independent-review-20261110.json，SHA256 08adcdae57c97b83780f97749787d3a0f70294787e64ee2436a21d1d8f5341b4。全部通過，最大絕對差 3.084998922986415e-11。
- 本次沒有重跑兩組 3000 步訓練；保存的權重與分布用來獨立重算各 checkpoint 的 loss。另從初值手算各模型第一輪 3 次 D、1 次 G 更新。

## 數學與實作

1. 固定條件下兩個 target 為 (1,0)、(0,1)，平方範數誤差的最佳輸出為 (.5,.5)，期望 SSE=.5、逐座標 MSE=.25；獨立平衡隨機輸出的期望 SSE=1。正文有寫出 noise 與 target 在條件下獨立。
2. D loss 是真、假兩個 mean 相加；若實作再除以 2，整體 D 梯度減半。單輪手算得到 a=1.0238405844044236、b=-.03807970779778824，G 梯度 -.521666002143368，更新後 theta=.052166600214336806。
3. D 步的假圖 detach；G 步的 D 參數固定但輸入梯度保留。PyTorch 片段的 theta.grad=None 與後續 G 梯度和手算一致。train/eval 與參數梯度控制的解釋正確。
4. minimax 與 non-saturating 對 discriminator logit 的導數分別為 -p、p-1；p=.01 時大小比 99。這兩個局部導數再乘 G 的鏈鎖律，正文沒有省掉輸入路徑。
5. 最佳 D、類別先驗 .8、V*=-log4+2JS、弱 D 下界均核算。JS 另以 entropy H((p+q)/2)-(H(p)+H(q))/2 重算；envelope 梯度另用有限差分驗算。
6. 三類有限分布實驗的 13 筆 q、D、JS、D/G loss 均從保存數值重算。shift 模型的 13 筆 a、b、theta 以 65 個固定 z 重算；theta 在第 200 步超過目標到 2.7512413985，第 3000 步到 2.000008228，W1=|theta-2|。
7. 非線性 latent 中點 G(.5,.5)=(.5,.5,.25)，兩端輸出平均第三座標為 0；獨立標準常態端點的線性中點變異數為 1/2。
8. 雙線性博弈 simultaneous 的平方範數倍率 1+eta²，extragradient 為 1-eta²+eta⁴；正文更新順序與結果一致。
9. point mass 的 JS plateau 與 W1=|theta| 正確。五個運輸矩陣的邊際皆為 (.5,.5)，成本 2-2a；最小 1 與 f(x)=-x 的 dual gap、CDF 面積一致。非等權例的 primal/dual/CDF 皆為 1.75。
10. critic 加常數不改 gap，任意放大斜率會放大 gap；20×20 的每項 .1 矩陣 operator norm=2、兩層=4，entry clipping 的例子正確。
11. 線性 GP 例子的最優 w=-1.1、raw gap=2.2、penalty=.1、regularized objective=2.1；固定 critic 時 G 梯度1.1，theta2→1.89。w=-.3 時 penalty 對 w 梯度14，合資料項2後為16；create_graph 對這條路徑的作用與程式吻合。
12. SN diag(3,4) 除最大奇異值4後 norm=1；順序兩層仍1、I+W residual 為2。條件寫在完整 linear operator、1-Lipschitz activation 與 ordinary sequential composition 上。
13. 離散 Bernoulli p=.25、reward=(0,2)，期望 .5、score-function 梯度 .375；硬 argmax 在該點的局部導數0。獨立公式與有限差分相符。

18 題的正解與解析全部核對。答案索引為 [1,2,0,2,1,0,1,2,2,0,1,0,2,1,0,1,2,0]。

## 原論文核對

完整閱讀 Generative Adversarial Nets, 1406.2661v1 的 PDF 第 1–5 頁（https://arxiv.org/pdf/1406.2661v1）。
本機 PDF：sources/papers/gan-1406.2661v1.pdf，SHA256 ff5819e3a7b713c3bd3107b7de3d51fe0a347aa5d8444f0efdcf2345ef0a8b63。
文字：sources/papers/gan-1406.2661v1-text.json，SHA256 a35b4a497f21392a04a453bd3da5f5824985d41de312172365ea0dc4dd101dd1。

- PDF 3：minimax 目標與 non-saturating 動機。
- PDF 4：Algorithm 1 的 k 次 D、1 次 G；D 的兩個平均與上升方向；最佳 D 推導。
- PDF 5：V* 與 JS 的等價、分布空間最佳點及每輪最佳 D 的收斂條件。
- 影片全字幕、課程 PDF 全文及所有採用幀的作者閱讀範圍由 math_lessons 的 source ledger 記載；本 peer 另核下列代表原幀。

## 實際開圖

四張 PNG 全部原尺寸開啟；基本篇內嵌 SVG 與程式同一 figure 的 PNG 對照檢視。

| 圖 | SHA256 | 核對內容 |
| --- | --- | --- |
| assets/diagrams/gan/logit-gradients.png | 6d41b1038aa98ff4326f3d6f7353663f8c1d3e846cf65c392ef676cca0f0efda | -p 與 p-1 曲線、.01 的兩點、軸與圖例。 |
| assets/diagrams/gan/shift-training.png | 50bab6485acc43eba0d2714f4dbff1db7f9d13e8ac860f1f396ed2f47d8a5f77 | 13 筆 theta 的先越過再收斂、相同九個 z 的前後輸出。 |
| assets/diagrams/gan/distance-and-penalty.png | 61c9f613996ccbb7fc4f9ffd3ca9559b7c42764cf6a48039c946a34623512657 | point mass 的 JS/W1、GP 最優幅度1.1和目標2.1。 |
| assets/diagrams/gan/transport-plans.png | 570b5de5471a2bc299c6ee9794c97f378ad65d403778ba4ac37fe7391eb9e588 | 最短配對成本1與交叉配對成本2、兩側各點質量.5。 |

- assets/frames/4OWp0wDu6Xw/frame-001560.webp；SHA256 de5f1b2d623d6da5d8a330638c805c1e859eddbd369d3f8c7f8d159d43c14d99。真圖 1、假圖 0；G 固定、D 更新。
- assets/frames/4OWp0wDu6Xw/frame-001775.webp；SHA256 5de77da9a7037963cad98b97ab66588469ea4d8d279e54e349c7728ce6be124a。橘框包含 G、圖片中間表示與固定 D，梯度沿圖片傳回 G。
- assets/frames/4OWp0wDu6Xw/frame-001906.webp；SHA256 2fc89e576ea9a27dbce41108696cd0e082be718d89a31e250b6332f112f80923。上框更新 D，下框更新 G；紅箭頭是交替後使用的新網路。
- assets/frames/DQNNMiAP5lw/frame-002096.webp；SHA256 369a83da90df9cc45ed0320e1a43705190b94da992f4d709eb9f74bf1b4a7224。D 與 non-saturating G 使用梯度上升；取負號後對上正文兩個 loss。
- assets/frames/4OWp0wDu6Xw/frame-001953.webp；SHA256 74f77c5b73292fedff8683062eacbf73071d47d8f1e485a05a7dc0af0c424eea。左下確為 100 updates，圖格仍多雜色與模糊框。
- assets/frames/4OWp0wDu6Xw/frame-002015.webp；SHA256 2f451ca9ffba9544fb468c69f2d663bc5e6439a87c2948fd690e9b682b5e5466。左下確為 50,000 updates，五官與不同髮色已形成。
- assets/frames/4OWp0wDu6Xw/frame-002243.webp；SHA256 7e4a6a5e6c9b168b3b2a56e881670bd6ad09c1c3e5a20adff4de2d79f7259d52。五列人臉插值，底部同一 G 沿向量路徑生成，與圖說對上。

## 現行檔差異覆核

寫入 peer 前只讀確認現行稿 SHA256 72c28b54a07189f0f154dcdf647938d30b47633e31b900e007c4cee4d598a060。與上述 aa0 原稿的變動已逐項讀取：title/summary、6 節的文字與圖說、source metadata、status=ready、updated 日期。18 題和主數值未變。noise-and-shape 的 928 秒圖說另實際開圖確認：常態分布抽出一個 z，經 G 對應到一張人臉；更新後圖說正確。source PDF 範圍由作者核對完整閱讀紀錄後在最終稿修正；本文核心推導通過。

現行 helper SHA256 b94f6020c2095eb60a52b6ae1cc0d30aba82786f8acd1f6a8525d2bb5ba5a001 的 245 行已補完整閱讀。現行 results SHA256 fc5038532271a3c1ca38930e2dd10acbbae8737cb4369053e998c34d58afe97c 只移除頂層 script_sha256；20 群數值、checks、summary、dtype、seed、torch_version 與 bc6 原結果逐欄相同。309 項獨立證據保留原實跑 SHA，以上差異另列，不將已保存結果誤記成重新訓練。

已向作者提出兩項小型呈現建議：gradient-route 最後三個長小數拆成各自的 a、b、theta 行內式；Algorithm 1 的精確連結可單列 PDF 第4頁。這兩項不改數學。


## 最終修訂確認

最終 .qa/math-gan-draft.json SHA256 61d04b1aa37a17109964269f10c4597643f28425e95dab4358ff109e2132b5f9 已取回並逐項讀完相對 72c 的差異：

- gradient-route 的三個長小數各自標 a、b、theta，全部值和次序不變。
- loss 的兩種目標連 PDF 第3頁，Algorithm 1 另連第4頁。
- sources.read 依作者實際完整閱讀紀錄明列 95 頁已讀，本篇 1–30 頁、下一篇 31–47 頁。
- status 回到 draft 供作者執行最後 gate；updated 保留 2026-11-11。18 題與所有數值未變。

另加開 assets/frames/4OWp0wDu6Xw/frame-000928.webp，SHA256 3fa4ea37f61c434bc73b9eec47e03873304218ab4dd0724c6ef1a7e8fa16c60a；新增圖說與原圖吻合。本 peer 累計實看 8 原幀、4 計算圖。

最終結論：全文、題解、指定來源、數值、實作與本次抽查圖像全部通過，無待修項目。數值證據仍綁定原實跑 16e/bc6，現行 metadata 差異與最後正文修訂已分別列明。
