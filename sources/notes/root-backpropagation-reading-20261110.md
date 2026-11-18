# Backpropagation — 完整來源閱讀與數值校對

更新：2026-11-10
作者：root
講義：content/lessons/backpropagation.json
原片：https://www.youtube.com/watch?v=ibJpTrp5mcE
影片：ML Lecture 7: Backpropagation；上傳 2016-10-29，1886 秒，原始 960×720。
官方原課程投影片：https://speech.ee.ntu.edu.tw/~tlkagk/courses/ML_2016/Lecture/BP.pdf

## 已讀範圍

- 作者繁體中文字幕 sources/transcripts/ibJpTrp5mcE.zh-TW.json，570/570 段，0.000–1885.640 秒，全部逐段讀完。
- 讀取分段為 0–199、200–399、400–569；沒有以搜尋片段取代全文。
- sources/pdf/ml2020-bp.pdf，共 19 頁；sources/text/ml2020-bp.json 全部文字已讀。Symbol 字型解析不完整的公式，由原片畫面重查。
- 課綱重用同一影片時保留各年 occurrence；影片來源年份採原上傳／原課程 2016。
- 1882–1885.64 秒是作者片尾，核心講解於 1874 秒完成，之後為結尾提問。

## 全片機制索引

| 秒數 | 內容 | 對應講義 |
|---|---|---|
| 0–180 | 大量參數的梯度與梯度下降 | purpose |
| 181–341 | 單鏈相乘與多路相加 | chain |
| 342–480 | 各筆損失的總和 | loss-samples |
| 481–602 | 局部神經元的兩因子拆解 | neuron |
| 603–825 | 前向局部導數與六神經元數值圖 | forward-example |
| 825–946 | activation 的局部斜率 | local-derivative |
| 949–1146 | 下一層多路貢獻與反向遞推 | reverse |
| 1149–1276 | 前向固定值下的局部倍率 | local-derivative |
| 1295–1408 | 輸出層依損失開始反傳 | output-start |
| 1410–1614 | 中間層遞迴推回 | reverse-order |
| 1617–1823 | 六個節點的反向順序與重用 | reverse-order |
| 1823–1874 | 前向輸入乘反向導數得到權重梯度 | worked |

## 關鍵幀

- 已抽 26 張候選，逐張看過三張 contact sheet；最終 16 張各自以原尺寸開啟核對。
- 最終秒數：180、330、420、560、640、710、810、945、1070、1140、1250、1390、1540、1700、1820、1870。
- 所有正式圖皆為 sources/video/ibJpTrp5mcE.mp4 由 ffmpeg 抽取，assets/frames/ibJpTrp5mcE/frame-*.webp。
- manifest：sources/frames/ibJpTrp5mcE.json。
- 原影片是 4:3、960×720；通用抽幀程式輸出 1280×960。未補畫、重製或生成原圖。
- 1250 秒畫面將 σ′(z) 稱為 constant，正文明確對應「本次前向的固定位置」，下一次前向重算。
- 原圖預測與答案的 y/ŷ 記法，正文開頭提供與本篇統一符號的映射。
- 710 秒原圖逐線確認矩陣：W1=[[1,-2],[-1,1]], b1=[1,0]；W2=[[2,-1],[-2,-1]], b2=[0,0]；W3=[[3,-1],[-1,4]], b3=[-2,2]。
- 810 秒的 0.98/0.12/0.86/0.11 由完整精度重算吻合。

## 自建數值例與執行

程式：experiments/backpropagation_examples.py
結果：experiments/output/backpropagation/results.json

實際命令：
.qa\torch-env\Scripts\python.exe experiments/backpropagation_examples.py --torch

process：1f3896dbd2274a01ae78b4cc3f744f9d，exit 0。
PyTorch 2.15.0+cpu，float64，2 執行緒。

- 兩層 ReLU：四參數梯度 [-1.5,-0.75,-3,-1.5]；學習率 .1 同時更新，損失 1.125→0.10125。
- 中央差分 eps=1e-6：四參數與反傳最大絕對差 1.3577761137639754e-10。
- 原片六神經元：原權重與偏差保持原值，延伸例另設 target=[1,0]、half-MSE sum。預測 [0.6177047777553412,0.8291239841574399]、損失 0.4167981090280999。
- 六神經元全部 12 權重與 6 偏差梯度：手動矩陣遞推、小型 scalar engine、PyTorch 逐項一致。
- 共享 w*x+w*w：w=2,x=3,target=8，三路貢獻6+4+4=14，dx=4。重複 backward 檢查教學引擎的清零規則。
- 批次矩陣：dW=[[2,8,16],[-4,-2,3]], db=[6,2], dX=[[2,-1,-4.5],[8,3,-.5]]，PyTorch 對照通過。
- 2+1 microbatch：mean-of-means=5.75；按樣本數加權與整批均為14/3。PyTorch 兩次 backward 實際累加吻合。
- 輸出層：sigmoid-halfMSE、BCEWithLogits、softmax-CE 三種梯度與 PyTorch 相同。
- ReLU z=0：PyTorch 回傳0，中央差分為0.5；正文以平滑區間作數值驗算。

## 讀者頁面檢查

- scripts/build_site.py --strict：70 ready，warnings=[]，process abc003c0bc9343e8a382e7e65dcbe286 exit0。
- 真實 Chrome reader：17 正文節＋練習節，16 figures，218 KaTeX，0 KaTeX error，已載入圖片0破圖。
- 桌面 1745 CSS viewport；手機400 CSS／client386／scroll386，矩陣段沒有頁面橫向溢出。
- math_lessons 已完成全文、12題、全部程式與輸出、19頁PDF文字及16張原幀的獨立校閱，無修改項；紀錄 sources/notes/math-cross-backpropagation-20261110.md。
- sources/production/root-backpropagation-20261110.json 已將原片列為 complete；本批彙整建置與讀者檢查接入 phase 5 QA。
