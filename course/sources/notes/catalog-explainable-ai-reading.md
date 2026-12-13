# ML2021 HW9 Explainable AI：來源閱讀與實跑紀錄
日期：2026-11-10
負責：official_catalog
講義：explainable-ai-workshop
狀態：ready；26節／12題、30張影片原幀、8張Notebook保存圖、5張本次實跑圖。最終整合與UI由root接續。

## 官方課程與範圍
- 課程：https://speech.ee.ntu.edu.tw/~hylee/ml/2021-spring.php
- 官網課表 item：ml2021-spring-t01-r012；HW9 Explainable AI，2021/5/7–5/28。
- 主影片：https://www.youtube.com/watch?v=cq-5wZT_Ibw，42:20.936。
- 官方PDF：https://speech.ee.ntu.edu.tw/~hylee/ml/ml2021-course-data/hw/HW09/HW09.pdf
- 官方Notebook：https://colab.research.google.com/github/ga642381/ML2021-Spring/blob/main/HW09/HW09.ipynb
- 英文說明9j6PnN6hB84、4VSWgKO6MdQ僅沿目錄辨識，未列入本次完整閱讀數。
- 對照既有interpretability全部18節與10題；新稿聚焦實際作業程式、方法設定、可重算數值與BERT座標。

## 完整閱讀的官方資料
- sources/pdf/ml2021-hw09.pdf：20頁；sources/text/ml2021-hw09.json全文。
- sources/code/ml2021-hw09.ipynb：63cells，全部markdown、程式、文字輸出；sources/code/ml2021-hw09-source.txt共1179行。
- Notebook保存的20張PNG逐張原尺寸查看：CNN 7張、PCA 12層12張、蘋果距離1張。
- sources/transcripts/cq-5wZT_Ibw.asr.json：728 cues全部讀完，從0到2540.72秒；影片2540.936秒。
- ASR使用faster-whisper small、int8、CPU2、beam5、VAD、非batch、無initial prompt、condition_on_previous_text=False。
- 原ASR process 3dbde47b363b47428fb24422e521a22f，exit0，497.7秒，輸出drained。
- ASR對「BERT」「baseline」「gradient saturation」「大象鼻子」等詞的辨識，以原code/PDF及畫面核對；逐字稿保持原貌。
- 影片內容依序涵蓋十張來源食物圖、LIME、saliency、SmoothGrad、filter hook/ascent、IG、exBERT、三模型QA hidden states、十句蘋果向量與歷年計分。

## 原幀
- sources/frames/cq-5wZT_Ibw.json記錄42個候選；assets/frames/cq-5wZT_Ibw/frame-SSSSSS.webp，原尺寸1280×720。
- 全部42張候選均已原尺寸逐張查看：19、75、115、212、262、311、349、397、430、518、603、652、737、843、971、1001、1020、1075、1218、1310、1357、1395、1544、1600、1669、1749、1781、1812、1882、1930、1955、1982、2078、2125、2211、2244、2289、2328、2394、2423、2450、2500秒。
- 正文採30張：19、75、212、262、311、349、397、603、652、737、971、1001、1075、1218、1310、1395、1544、1669、1812、1930、1955、1982、2078、2125、2211、2244、2289、2328、2394、2423秒；每張圖具原圖放大連結、來源時間碼與可對回圖面的圖說。
- 1749/1781的filter結果另有更清楚的Notebook保存圖，正文用保存圖；1812/1882同一IG投影片採1812；片尾2500為歷年聯絡資訊，留來源記錄。
- 2078/2125畫面句子為「The students visited the professor and asked her to teach them machine learning.」；圖說按實際畫面更正ASR省略的詞。
- 2289/2328原片畫的是學校處罰問答；Notebook保存12層圖畫動物問答。正文把兩組輸入明確標出。
- 2328顯示兩個detention均藍色，與原cell53按字串上色相符；新例改用offset選定第一個貓。

## 來源取得與資料版本
- 主取得紀錄：sources/notes/catalog-explainable-ai-acquisition.json。
- 影片：sources/video/cq-5wZT_Ibw.mp4；音訊：sources/audio/cq-5wZT_Ibw.wav。
- 原始food.zip Drive ID 1cYBWwYab3djiaYuOU6CxkYHQyUYws4Ce回404。
- 原始hw9_bert.zip Drive ID 17AZ2KAUFpYHJOC0DHet3cQWYE5sX2yxo回404。
- 官方checkpoint ID 1CShZHsO8oAZwxQkMe7jRtEgSNb2w_OZu取得170,002,879bytes，放sources/data/ml2021-hw09/checkpoint.pth；epoch208。
- checkpoint以torch.load(weights_only=True,map_location="cpu")讀取；原cell14架構strict載入81個model state tensors，14,162,827個可訓練參數。
- 原檔Notebook與保存輸出保留不改；新例使用HW3官方驗證集不同圖片，正文明列檔名與標籤。
- HW3官方ZIP 962,849,330bytes；HTTP Range與中央目錄讀取1,623,606bytes，取得01/1_0.jpg、06/6_0.jpg、08/8_0.jpg，沒有下載完整資料集。
- 三圖本地路徑：sources/data/ml2021-hw09/hw3-validation/01-1_0.jpg、06-6_0.jpg、08-8_0.jpg。
- 取得方法與精確bytes：sources/notes/catalog-explainable-ai-extra-images.json。
- Google原BERT-base-chinese：sources/code/ml2021-hw09-bert-base-chinese/。
- Hugging Face官方config、tokenizer_config、tokenizer.json、vocab與model.safetensors共5檔，safetensors411,553,788bytes。
- BERT取得紀錄：sources/notes/catalog-explainable-ai-bert-acquisition.json。
- 新BERT例使用固定base模型，輸出13組hidden states及注意力；沒有對新問答輸入做QA head預測。

## 第一手方法補讀
- LIME 0.1.1.37官方PyPI發行包：lime_image.py 271行、lime_base.py 208行全文。
- SmoothGrad arXiv1706.03825v1，第1–4頁，含§2.2方法、§3.1顯示與§3.2尺度。
- Integrated Gradients arXiv1703.01365v2，第1–4頁，§3 Eq1、Completeness與Proposition1、路徑定義。
- exBERT arXiv1910.05276v1，§2與§3.1–3.2；query出線/key入線、head選取、token表示與語料鄰近搜尋。
- Google bert-base-chinese模型卡與config。
- PyTorch2.15 Tensor.normal_的mean/std定義。
- scikit-image0.26 SLIC的start_label、n_segments與分區定義。
- scikit-learn1.9 PCA置中、SVD、components、explained_variance_ratio。
- 原始參考資料保存在sources/code/ml2021-hw09-reference/，取得清單catalog-explainable-ai-reference-acquisition.json。

## 原碼與現有套件對照
1. 原Notebook環境scikit-image0.16.2；新版SLIC的分區標號需和舊LIME的0…K−1遮罩欄對齊。實際兩區反例確認1/2標號時最後一區永遠沒有關閉。
2. LIME預設top_labels5會略過不在前五的指定類別；labels=(target,),top_labels=None可明確擬合目標。
3. 原LIME predict回raw logits；新實驗明確回softmax機率，圖說按各自尺度標示。
4. 原saliency選CE，不是直接類別logit；原CE mean會帶batch分母。
5. 原SmoothGrad先除以影像值域，再把sigma**2傳入normal_的std引數。range1/.5/.2實際std .16/.64/4；使用0.4*range則.4/.2/.08。
6. 原SmoothGrad先對每次梯度取絕對值再平均；與平均有號梯度後取絕對值的結果不同。
7. 原cell31從傳入食物圖片起跑；投影片寫從白雜訊起跑。正文分別說明這兩個初始條件。
8. cnn[6]是第3Conv、cnn[23]第8Conv；hook在BN/ReLU前，負activation合理。
9. 原cell35只回傳黑圖路徑的平均梯度，缺最後(x−baseline)乘法；另外使用不含右端點的左Riemann樣本。
10. 原cell51現在MODEL1/QUESTION1，12張保存PCA圖的文字則是動物問答問題2。圖說依實圖標記，不推定未知模型編號。
11. 原PCA每層分別fit；新實驗同時保存逐層與共用基底投影。
12. 原答案顏色依decoded_word字串比對；重複答案字與子詞用sequence_ids＋offset明確對齊。
13. 原十句蘋果選的是「蘋」第一個token，另做整個「蘋果」平均時明列pooling條件。
14. 原word index在十句中文前綴能對上字元索引；「今天 bought 蘋果」反例顯示char index10應用char_to_token，回token6，word_to_tokens(10)為None。
15. 原蘋果cosine函式return0是TODO；正文補公式、零向量處理、矩陣對角與色階方向。

## 主實驗
- 程式experiments/explainable_ai_workshop.py，568行；70fd9523d2a10b308c1c51b408870f2d3d31d4c6e953d7aeda4799d8951812bf。
- requirements-explainable-ai.txt保存使用套件。
- process 4db00af836dc4077ba8c85d9260973ae，exit0；CPU2；109.2165秒；輸出drained至cursor21953。
- checks.json：experiments/output/explainable-ai-workshop/checks.json，2232行；e2fb81f680a73d7ef565b1e0adec0690d3cbc2821dca172db18363598cb1d3cc。
- 全568行code與2232行checks已讀完；五階段attribution_arithmetic、lime_arithmetic、pca_arithmetic、cnn、bert皆完成。
- CNN三圖預測5/6/8；第一張真標籤1、預測5，p5=.5990592，p1=.0016938。新圖所有類別歸因target5。
- LIME128擾動、8特徵，SLIC目標25/實際11；原機率.5990592、局部預測.2102571、加權training R²=.2595521。
- SmoothGrad24次、std .1458824、同組noise兩種abs順序最大元素差.1155124。
- Filter cnn[6]/channel0，平均活化−1.5729845→3.3573668，16步Adam .03、每步clamp[0,1]；原輸入未變、參數gradient0、剩餘hook0。
- IG16/32/64殘差1.4535277/1.3749835/.3320217，共同logit差.7572038；針對這個具體離散誤差啟動獨立512等分細化。
- BERT原十句字串保留，包括第5句「發振」；輸入(10,21)，選定表示(13,10,768)。
- 層12 L2(0,7)=14.2864439、L2(0,2)=16.9457481，與原保存圖14.29/16.95吻合。
- 層0/6/12水果組內cosine .9563404/.8945388/.7875953；公司組內.9759472/.8907106/.7185330；跨組.9593491/.8071068/.6247248。
- 中文QA輸入29tokens，13組(1,29,768)；指定答案char[11,12)對token21，字串比對則21/23。
- PCA兩主軸變異layer1/6/12：26.6622%/27.0458%/32.4132%；共用三層投影33.5515%。
- 注意力layer index2/head index2/query1：29×29，最大列加總誤差1.788e−7。
- 新圖cnn-attributions.png、filter-ascent.png、bert-apple-matrices.png、bert-pca-layers.png均已原尺寸逐張查看；圖名、色階、類別、標號與正文數值對齊。原始陣列CNN/BERT各一份npz，供圖與數值追溯。
- CNN比較圖的CE明列target5，與原Notebook依資料標籤的CE分開標記；新IG圖紅正藍負，PCA圖藍色僅token21，token23保持文章綠色。

## IG增量
- experiments/explainable_ai_ig_refinement.py，a9b4e0821640db97825dc409ed1a83a71007e5c578ca19439ae6ecc84cbb786e。
- 原process 82159aab548a4acc938dbf0e68b4c8dd：exit0，222.6526秒；read_process已drained至cursor1589，has_more=false。
- 固定同權重、同圖、target5 logit、eval、黑圖baseline，只細化積分；512等分513點，子網格128/256/512。
- forward/gradient float32，quadrature accumulator float64；原主實驗保留不覆寫。
- 已保存experiments/output/explainable-ai-workshop/ig-refinement.json（59行，2447b0e2f123a8db3fcdb83e1f0879f6466b09d5fd8480255bc88a76aa091bc6）、ig-refinement.npz，以及assets/experiments/explainable-ai-workshop/ig-refinement.png；JSON全文與原尺寸圖已讀。
- 黑圖logit−3.364746809，原圖−2.607542992，差0.757203817；固定target5與eval，參數gradient數0。
- 128/256/512等分歸因加總：0.6838446804／0.6807291249／0.7900906825；絕對殘差0.0733591370／0.0764746925／0.0328868652。
- 正文並列16至512的六列實算，說明128→256的非單調變化；64/512圖共用色階、左側呈現同一路徑的分數曲線。主實跑與增量結果分開保存。

## 交叉審閱
- root已離線閱讀26節與12題的全文內容，核對參數數、CE三種梯度、SG、IG手算、PCA272/274與答案offset，內容初審通過。
- root要求新圖CE明列target5、執行命令統一現有.qa/torch-env/Scripts/python.exe，已納入草稿。
- root已完整覆讀最終43圖圖說與HTML、IG與CNN更新正文、5張實算圖、原幀1395/1930/2078/2328，以及增量79行code／59行result，全部PASS。
- 正式content/lessons/explainable-ai-workshop.json，8ea7ca4a2d9722da45dd6495da83b16f2c6c6097b9a65a08590c6c0117afc5c9；與已測draft d485a544…僅status改為ready。兩份結構比較已實跑相等（忽略status）。
- sources/transcripts/cq-5wZT_Ibw.asr.json已標記reviewed，cues保持728段，附本閱讀紀錄路徑。
- learning_methods指定6組數值／資料peer通過，無待修；完整讀568行主碼、79行IG碼／59行結果，checks依報告列出的群組和子欄位核對；原Notebook cells22/28/35/58/60/62、正式稿12相關節與12題。獨立JS梯度最大差1.11e−16，IG6殘差與PCA手算均吻合，沒有重跑模型。
- peer紀錄：sources/notes/learning-methods-cross-hw9-20261110.md，58b0622b46ddd40307437a92f5b9100d92dd827ffbc190135c97973c734d3852；獨立算術.qa/learning-methods-independent-hw9-20261110.json，08ba3320f90d5c365037f34af95420d323c243706d1fb17758483dc45ae38756。
- KaTeX實際渲染83式通過，無控制字元或U+FFFD；紀錄.qa/explainable-ai-katex-check.json。
- HTMLParser檢查83式前後保留、43張圖與alt、HTML配對、站內related/prerequisites/連結、58個本地引用與來源路徑，全部通過；12題正解索引0–3各3題。紀錄.qa/explainable-ai-reference-html-audit.json。
