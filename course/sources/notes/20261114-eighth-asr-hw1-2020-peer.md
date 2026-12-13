# DLHLP 2020 HW1 獨立互審

**結論：通過，可整合。** 作者稿 end-to-end-asr-workshop-2020，共43節、44題；最後三處文字修正與新增四節實跑結果均已核對。

## 來源與圖文

已完整讀原片 VWSihdQTTmg 的36段ASR（17:38.551）、官方41頁PDF、PPTX及relationship對應notes、官方五題報告範本，以及第37頁所連的五頁Dropbox教學。原片與更新投影片的資料下載連結、beam 50列表、重現參數差異均有來源對應。

原HW1 repo的README、下載、格式與評分主線，以及End-to-end-ASR-Pytorch的前端、tokenizer、ASR、LM、訓練、CTC／beam與設定主線已讀。原始來源保持原版；教學beam副本的功能修改是逐節點topk(min(B,V))。

42張候選原幀已逐張原尺寸看過，正式採用的30張全部包含在其中；8張實算圖亦全數原尺寸檢視。圖中的數字、軸、caption與alt相符。兩段原WAV可從正文與Notebook播放。

## 獨立數值

四份明細合計 **6,628個比較項、7,534,984個比較值，全部通過**。陣列按元素計數，文字或整段token序列的精確比對各計一項。總表：sources/notes/20261114-eighth-asr-hw1-2020-peer-numerics.json。

| 階段 | 比較項 | 比較值 | 範圍 |
|---|---:|---:|---|
| initial | 958 | 7,327,588 | 128段原WAV的獨立NumPy前端、Delta／CMVN、文字與字表、初始模型、CTC log-DP與梯度 |
| final-core | 990 | 121,294 | 保存attention800／joint800／LM600；四條路徑共96列dev |
| final-extra | 1,646 | 1,646 | 五種beam與LM權重補充共56列；逐句與corpus指標 |
| trace-export | 3,034 | 84,456 | teacher／自生前綴attention、CTC posterior、補零狀態、1000列CSV／音框、8段test獨立forward |

驗算使用明寫的LSTM gates、location convolution、attention與batched beam，沒有optimizer更新。參數量為attention 196,418、joint 202,223、LM 39,085；終點為800、800、600。

NumPy float64前端與TorchAudio float32在低能量頻帶的最大正規化特徵差為0.00030772656，各錄音RMS差小於1e-5；同片使用明確float64 TorchAudio後最大差約7.78e-6。保存模型最大log-prob差為1.48e-5，新增解碼分數最大差1.03e-6，完整trace最大差4.08e-6。全部保存token與文字精確相同。精度隔離在-peer-frontend-dtype.json。

## 跟做會用到的核對

- 完整資料為8000／1000／1000。text-data.txt的9000行逐字等於train接dev；LM更新只使用train的8000行。全部10000段WAV標頭及分割時長另有獨立記錄。
- 前端為T×F，delta沿時間軸；原Delta零補齊與TorchAudio邊界複製已實算。CMVN使用單段錄音沿時間的樣本標準差。
- 切片[:,::2]留下ceil(T/2)位置，有效長度回傳floor(T/2)。原雙向LSTM的pack/pad已註解。joint800下，008695單獨跑與補到008131長度後，有效狀態最大差0.808147；本例CTC文字相同，正文同時保留兩項結果。
- 45類字表下，每節點最多展開45類，全域仍保留50前綴。五種beam各8段均獨立重建，beam50的8段皆實際達到50條live prefixes。
- 原README呼叫eval_wer.py的順序使分母變成prediction。最小例子與24段dev實跑均已核對。正文保留split()與原split(' ')兩套SER，並分開逐句平均與corpus CER。
- 1000列CSV的ID、數值排序、原WAV音框、有效長度與原formatter行為相符。29筆句尾空格因整行strip被移除，正文已補明，JSON保留原hyp。

## 結果解讀與題解

固定24段dev的四種Mean CER為120.29%、128.38%、36.06%、132.87%；CTC Mean SER為84.55%。新增段落列出008001參考與錯字、重複前綴、EOS及長度上限。teacher前綴與自生前綴的attention都停在少數位置，圖說準確表達了這項觀察。

同樣8段dev的五種beam使用固定ASR／LM與權重0.3；Notebook最後另實跑0.6。模型分數、搜尋時間與文字錯誤的比較條件一致。K80 2–4小時的文字對應本作業原投影片，與ASR7另一段口述訓練時間分開。

44題題幹、選項、答案及解釋均已讀；手算、參數量、CTC重複字與blank順序、評分分母、beam寬度、checkpoint續訓步數全部對上來源與實算。

## 最後修訂與可用性

已fresh-read驗收前端檔案位置、LM位移輸入、CER權重與MeanEdit單位、CTC greedy不使用beam，以及29筆test CSV句尾空格的敘述。

Notebook 40格／20格程式，execution_count 1–20、0 errors；保存執行實際接續attention 600→800、joint 400→800。全部程式格與用途已讀。

最終21條KaTeX、0 errors；38張採用圖片尺寸與alt正確，72個本文本機引用無缺檔。14個pre具有鍵盤焦點，12張表均有caption與可鍵盤捲動區，2段音訊有controls，首圖eager。結構明細在-peer-format.json。

桌機與手機整合由主流程接續。本次只寫獨立peer記錄與helper，未改正式講義、catalog、共享資料或瀏覽器。
