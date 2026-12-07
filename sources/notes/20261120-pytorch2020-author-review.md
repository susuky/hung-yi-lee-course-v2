# PyTorch 2020 作者檢查

## 成品
- 獨立講義：.qa/20261120-pytorch2020-lesson-draft.json
- 完整閱讀紀錄：sources/notes/20261120-pytorch2020-reading.json
- 本地檢查：.qa/20261120-pytorch2020-local-checks.json
- 機器可讀作者檢查：.qa/20261120-pytorch2020-author-review.json

講義50節、42題、38張原片關鍵幀、7張實際運算圖、12個對照表。每張圖有實際寬高，第一張優先載入，其餘延後載入；表格可水平捲動。全部本地連結存在，題目答案索引有效，數學定界符成對。

## 原始內容閱讀

影片 kQeezFrNoOg 全長3158.842630秒。原片沒有可用字幕；使用EchoScript環境的OpenAI Audio API，模型gpt-transcribe，取得9段完整文字，全部閱讀。片段相接處重疊5秒；合併後覆蓋0至3158.842630秒，沒有缺口。每段只有精確音訊clip邊界，不宣稱逐字時間戳。

官方HTML投影片58個cell、原課Notebook73個cell、課堂補充55個cell、加長補充123個cell與完整cheatsheet均已閱讀。三份Notebook共251個cell、127個code cell；原始碼與文字輸出已全讀。8個嵌入圖像輸出與7個外連圖像也已檢視。

視覺部分先看70張掃描圖的8張接觸表，再逐張檢視60張原尺寸候選幀。正文選38張，涵蓋程式、輸出、計算圖、曲線與資料流程。片尾Dataset Q&A、collate_fn、Apex均保留。

## 實際執行

experiments/ml2020-pytorch-follow-along.ipynb 為37格，其中21個程式格從頭執行成功，0個error output。對應Python版通過語法解析。PyTorch版本2.15.0+cpu。

- RSS手算與autograd最大差約2.38e-7。
- 相同資料與初值的手動GD與Module＋SGD，權重最大差0。
- 原片兩個 activation 都改為 ReLU；依交叉審閱的原幀重新核對，跟做已改 ReLU→ReLU 並完整重跑。
- Tanh→Tanh 6000步MSE約0.077010；ReLU→ReLU 6000步約0.181511；Tanh加momentum0.9、1500步約0.003120。
- Gaussian使用原課784個像素與bias=False；原圖28×28、輸出26×26。初版圖誤用255色階，已改為原像素範圍、完整重跑Notebook、檢視修正版。
- 四組Conv空間尺寸94、31、100、51；三組MaxPool尺寸16、11、34。
- 人臉原圖215×324，縮為256×385，裁切224×224；68點中65點在裁切後可見。
- LSTM／GRU所有輸出與狀態shape已實測。
- 完整訓練實際使用800／200分開資料；20輪最佳驗證MSE約0.015307。
- state_dict存檔重載後，同一批預測最大差0；CSV1000筆。
- TensorBoard event已重讀，確認Loss/train與Loss/val兩個tag。
- AMP實測為CPU bfloat16，output bfloat16、loss/parameters float32。CUDA FP16＋GradScaler提供對應程式分支。

## 已處理的原材料問題

1. 向量導數的第二分量為2π−1；原文字少了係數2，原程式與輸出正確。
2. 計算圖的leaf說明改為輸入／參數。
3. 梯度核對後保留的.grad會影響下一格第一步；每輪開始清掉。
4. 手動更新改用no_grad。
5. view示範C=3與實際MNIST C=1分別說明。
6. Gaussian Conv2d關閉bias。
7. CrossEntropy實際target=[1,1,0]；四組logits逐一算數值。
8. class-index CE與多標籤BCE分別給輸入／target形狀。
9. 加長版cell88的validation/test誤接training tsrX/tsrY，已列正確接線。
10. epoch mean loss先乘實際batch筆數再平均。
11. eval搭配no_grad，說明各自作用。
12. 純兩層Linear仍是仿射模型，跟做SmallNet加入ReLU。
13. RandomCrop整數上界包含最後合法位置。
14. 舊API拼字與Gensim參數更新至正文寫法。
15. 原片兩個隱藏層都使用 ReLU；原初稿的讀圖錯誤已修正。
16. Apex O1按op選型別，保留FP32權重；依官方文件說明loss scaling。

## 閱讀邊界與後續

主影片、三份Notebook本體、HTML投影片、cheatsheet已全讀。加長版PBS為外部參考錄影，未讀錄影內容，正文保留參考性質；一般官方教學／論文連結依本文需要閱讀所列段落。

Word2Vec原範例已讀；跟做Notebook的六詞向量使用固定亂數表格示範查表形狀，並在文字明確說明。CUDA分支未在CPU環境執行。

尚待父代理交叉審閱與整合後的strict build、UI驗收。本代理未修改canonical lesson、全站catalog、課程列映射或production。

## 交叉審閱後更新

原片2500秒的兩行皆為 nn.ReLU()。21個程式格完整重跑，0 error；ReLU→ReLU 6000步MSE為0.18151149153709412。兩張新非線性圖已逐張目視，ZIP已同步更新。補回8個API的六列表格，且同步原始分段、metadata overrides、練習題來源與reading ledger。
