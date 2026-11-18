# Diffusion 系列閱讀與製作紀錄
日期：2026-11-10
作者：learning_methods

## 來源與目前完整性
官方課表：https://speech.ee.ntu.edu.tw/~hylee/ml/2023-spring.php 。入門與共同套路對應 ml2023-spring-t01-r006，原理四段對應 ml2023-spring-t01-r008。
- azBugJzmz-o：creator 繁中字幕 263 段全文，0–838.766 秒；媒體實長 833.35 秒。最後字幕延伸到影片結束後，已檢視 832 秒末幀，內容仍為完整 Algorithm 1/2。完整內容已寫入 diffusion-basics，root 完整覆核通過。
- ifCDXFdeaaM（1/4）：無公開字幕；本機 unbatched ASR 309 段，0.08–835.68 秒，全片 835.72 秒。全文已讀，PDF 相應內容及 8 張候選幀逐張檢視，採用 4 張。完整內容已寫入 diffusion-basics，root 完整覆核通過。
- JbfcAaBT66U：creator 繁中字幕 465 段全文，0–1186.5 秒，全片 1187.2 秒。18 頁 PDF 全文已讀；19 張候選原幀已逐張原尺寸檢視。完整內容已寫入 generation-control，root 全文覆核通過。
- 73qwu77ZsTM（2/4）：ASR 609 段，0.56–1627.2 秒，全片 1627.25 秒，全文已讀；11 張候選原幀逐張原尺寸檢視，採用 8 張。完整內容寫入 diffusion-objective，root 全文與數值覆核通過。
- m6QchXTx6wA（3/4）：ASR 581 段，0–1497.47 秒，全片 1499.05 秒，全文已讀；12 張候選原幀逐張原尺寸檢視，採用 8 張。完整內容寫入 diffusion-posterior，root 全文與數值覆核通過。
- 67_M2qP5ssY（4/4）：ASR 482 段，0.56–1065.4 秒，全片 1067 秒，全文已讀；17 張候選原幀逐張原尺寸檢視，採用 14 張。完整內容寫入 diffusion-sampling，root 全文與數值覆核通過。

PDF：sources/pdf/ml2023-diffusionmodel-v2.pdf（14 頁）、ml2023-stablediffusion-v2.pdf（18 頁）、ml2023-ddpm-v7.pdf（51 頁）；共 83 頁全文已讀。PDF 完整閱讀與個別影片成稿狀態分別列出。

## 取得與轉錄
取得器 .qa/acquire-diffusion.py 沿用 .qa/acquire-compression.py 的 yt_dlp／deno／ffmpeg 流程，保留既有 creator 字幕。四段原理影片重新查詢 subtitles 與 automatic_captions 均為空，才取得音訊。
轉錄器 .qa/transcribe-diffusion-unbatched.py 直接呼叫 WhisperModel.transcribe：small、CPU int8、每個程序 2 threads、language=zh、VAD、beam_size=5、initial_prompt=None、condition_on_previous_text=False；每 40 段保存 checkpoint。
已取得 root 同意，兩個獨立程序各依序處理兩支影片：
- group1：process 23a9415e933d4f44968a0d3149d3ecad，最終 cursor 2544，exit 0；part1 247.0 秒運算、part2 444.2 秒。
- group2：process 75b26d05a9ca4eb5b284f77fe9c75f87，最終 cursor 2920，exit 0；part3 429.9 秒、part4 310.1 秒。
詳細媒體路徑、尺寸、實長：
- sources/notes/diffusion-acquisition-creators-20261110.json
- sources/notes/diffusion-acquisition-group1-20261110.json
- sources/notes/diffusion-acquisition-group2-20261110.json

## 入門與 1/4：內容選擇與公式核對
完整閱讀主題包括反向生成、同一個去噪模型與時間條件、自己加噪取得訓練對、訓練資料規模、文字條件、VAE 與固定前向鏈的關係，以及 Algorithm 1/2。
講義將一階加噪、累積係數與一次直接取樣分開推導，並明確指出訓練 target 是累積、標準化的 epsilon。入門原圖有「最後加的雜訊」口語簡化，搭配 part1 574 秒正確的「想像中／實際上」圖與兩步算例補清楚。
part1 475 秒投影片有動畫失誤，噪聲圖片顯示成 alpha-bar 文字，講者亦有說明；不採用該幀。
part1 817 秒下方流程箭頭只寫 z，圖說直接標示實際加進去的是 sigma_t z，並與上方 Algorithm 2 的完整式子對照。
Gaussian 最小 MSE = alpha-bar 的推導限於 x0、epsilon 獨立標準常態；講義完整列出假設及 20 萬筆擬合例。
已知 x0 的前向後驗 q(x_{t-1}|x_t,x0) 使用 tilde-beta；mean/sample 例子先積分掉隨機 x0，在 stationary N(0,1) 鏈中 q(x_{t-1}|x_t) 的真反向變異數為 beta。root 指出應把兩種條件明寫，最終正文已補。
沒有採用雕像隱喻，也沒有將 LAION 全資料量寫成任何特定商用模型的訓練量。

入門候選原幀 110,150,298,369,456,510,558,661,758,802,824,832 秒全部原尺寸檢視。
採用 110,298,369,510,661,758,802,824；150 雕像隱喻省略，456 重複 target，558 由 part1 的完整對照圖接替，832 用來確認影片末尾。
part1 候選 112,185,250,379,475,574,710,817 秒全部原尺寸檢視。
採用 112,379,574,817；185/250/710 為較早動畫，475 有投影片顯示失誤。
兩張實算圖 assets/experiments/diffusion-generation/ddpm-signal-noise.png 與 reverse-mean-or-sample.png 已原尺寸檢視。

## 2/4：全文閱讀重點
0–190 秒：簡單分布經生成器形成資料分布，以及條件生成。
191–738 秒：likelihood product、log likelihood、期望與 KL(Pdata||Ptheta)。正文區分有限樣本平均與母體期望，並保留模型分布的適用條件。
740–958 秒：VAE 的邊際積分與 Gaussian conditional；連續變數使用密度說法，講課的 0/1 輸出圖只用作固定生成器的直覺。
958–1177 秒：log p = ELBO + posterior KL；講者把 minimize 口誤改回 maximize。
1177–1494 秒：DDPM 的整條反向 joint 與 Gaussian transition。講者修正缺少負號的 Gaussian 指數；正文以 PDF／原論文的正確負號為準。
1509–1627 秒：以 z=x1:T 代回 ELBO，再選定 Markov forward q。ASR 把 q(x1|x0) 說反之處，以原式核對。
本段對固定與可學變異數的口語比較只當課堂設定；正文標明採 fixed variance 的推導條件。

## 共同套路：全文閱讀重點
影片依序涵蓋文字編碼器／中間產物／解碼器、Stable Diffusion、DALL-E 系列、Imagen、T5 尺度實驗、FID、CLIP、超解析度訓練、autoencoder、latent 訓練與生成。
採用框架時直接標示各系統使用的表示空間。DALL-E 圖中的 AR 與 Diffusion 是 DALL-E 2 prior 的兩種候選，另以 DALL-E 1 原論文說明離散 image tokens。
Imagen 的 64→256→1024 三級模型皆接文字；unCLIP 論文的兩級 upsampler 則未使用 caption。是否需要圖文對，依所訓練的元件與條件決定。
CLIP paired cosine 與 FID bag-of-images 使用不同輸入；實算保留同一組圖片但交換 caption，讓讀者直接看到分數改變。
生成中間預覽以「解碼目前 latent 或 clean-latent 估計」說明；不推測未公開的商用系統實作。
原幀候選 110,155,205,214,255,375,426,558,675,762,778,850,893,968,1028,1034,1085,1140,1178 秒均已逐張原尺寸檢視。完整動畫替換為 214、778、893、1034 秒。

## 第一手論文閱讀範圍
- DDPM：https://arxiv.org/html/2006.11239v2 ，§2 Eq.1–4、§3.2 Eq.8–12／Algorithm 1–2、§3.3–3.4 Eq.13–14、§4 原始 schedule。
- DDIM：https://arxiv.org/html/2010.02502v4 ，摘要與導論、§2–3.2、§4.1、§4.2 的子序列採樣、Appendix D.2–D.3；核對任意 s<t 的 cumulative alpha 索引、eta=0/1、固定起點與真正更新式。
- LDM：https://arxiv.org/html/2112.10752v2 ，§3.1–3.3、Eq.1–2、cross attention。
- Imagen：https://arxiv.org/html/2205.11487v1 ，導論、§2.1–2.4、Eq.1–2、dynamic thresholding 與架構條件。
- unCLIP：https://arxiv.org/html/2204.06125v1 ，導論、Figure 2、§2、§2.1 decoder、§2.2 prior。特別核對 diffusion prior 直接預測乾淨 CLIP image embedding、decoder 的可選 caption 與兩級 upsampler。
- DALL-E 1：https://arxiv.org/html/2102.12092v2 ，摘要、導論、§2 兩階段與 §2.1 codebook。
- CFG：https://arxiv.org/html/2207.12598v1 ，§3.1 末式、§3.2 Algorithm 1–2、§4.1 與表1/2、§4.3 模型評估次數、§5 開頭。
- CLIP：https://arxiv.org/html/2103.00020v1 ，摘要、§2.2–2.3、§2.5、§3.1.2。
- FID：https://papers.neurips.cc/paper_files/paper/2017/file/8a1d694707eb0fefe65871369074926d-Paper.pdf ，第 6–7 頁 FID 定義、mean/covariance、Inception-v3 pooling features。
- LAION：https://laion.ai/blog/laion-5b/ ，原發布文章摘要、Introduction 與 dataset 欄位；5.85B 是該次資料集發布範圍。

## 已實跑與覆核
experiments/diffusion_generation_examples.py，seed=20261110，NumPy/Matplotlib，不下載預訓練模型。12 組例子、21 個檢查全部通過，輸出 experiments/output/diffusion-generation/verified-examples.json。
涵蓋兩步合併雜訊、原 DDPM schedule、Gaussian posterior precision、MSE→KL 係數、Gaussian 最佳 MSE、均值與取樣的變異數、CFG 符號、cross attention、CLIP 配對、FID moments、latent 48 倍值數、dynamic threshold 2.05。
root 已完整讀 240 行程式、輸出及 diffusion-basics 14 節／8 題，數值與條件通過。最終公開講義 SHA 8b2c68eed7c93773aa96ba5be0bbbac10d41f86aa55865dc879c5fa404720e54。
.qa/diffusion-basics-render-check-20261110.json：174 個公式實際 KaTeX render、HTML 公式保留、50 個本機引用皆通過。14 圖包括 12 原幀與 2 數值圖。


## 3/4：全文閱讀完成
581 段依 1–200、201–400、401–581 三批完整讀取，無截斷。前向 Gaussian、合併獨立雜訊、一步抽出 xt、樣本關聯與相同分布的問答、ELBO 三項、Bayes 後驗、Gaussian KL、固定反向變異數、均值配對、epsilon 參數化與 schedule 全部覆蓋。
講者對 maximize/minimize 的口誤有自我修正；正文統一寫最大化 ELBO 或最小化其負值。
課堂把 posterior mean 稱 interpolation；正文寫成帶係數的線性組合，係數和依實際 schedule 計算，不預設為 1。
原片提到 learned variance 與 schedule 的結果，正文採本篇 fixed variance 的數學設定；不把單篇實驗結果推成所有模型的限制。
12 張候選：85,326,557,735,833,913,968,1139,1230,1336,1396,1490 秒。

## 4/4：全文閱讀完成
482 段依 1–170、171–330、331–482 全文讀取。第一次末批讀取命令有字串錯誤且未輸出字幕，修正後已成功完整讀取 331–482，exit 0。
0–117 秒：取均值與取樣的問題。117–240 秒：Neural Text Degeneration 的文字例子。240–376 秒：推論時 dropout 的語音示例。376–472 秒：整段迭代與原 DDPM 去掉噪聲的課堂實驗。472–522 秒：WaveGrad。522–672 秒：Diffusion-LM、DiffuSeq、DiffusER/D3PM。672–1065 秒：Mask-Predict 的「演員／老師」相依、Masked Visual Token Modeling、token generator 與 image decoder、逐 token 與整段迭代的比較。
原 PDF 第38頁引用 https://arxiv.org/abs/1712.05884 ，屬 Tacotron 2 論文；正文依原文標明 pre-net 的 inference dropout。
課堂把隨機性連到 AR/NAR 的討論作為解讀。正文用可算的 Gaussian 變異數與正確 DDIM 更新式建立適用條件；文字 greedy 的單步最大值與整句最大值各有可重跑算例。
「演員／老師」以兩個合法聯合答案各0.5的微型分布，計算獨立填字造成的混合與條件重填的改善。課堂圖片方法對應 MaskGIT／Muse 的離散 visual tokens，和 LDM 的連續 latent 分別說明。

## 第二段原幀核對
候選 90,164,393,602,682,880,940,1135,1303,1476,1606 秒全部原尺寸檢視。
90/164 顯示無條件／條件生成分布；393/682 顯示 MLE 與 KL；940 顯示以 Gaussian 表示 decoder；1135 是完整 ELBO 分解；1476 是反向鏈 joint；1606 是以整條路徑作 latent 的 ELBO。
602 為 KL 推導較早動畫，880 為 Gaussian 出現前的指示函數示意，1303 與1476重複。
940 秒圖的 Gaussian 指數漏平方與尺度；1303/1476 秒還漏了負號。圖說指出這些原圖省略，正文寫完整常態密度 exp(−||x−mu||²/(2sigma²)) 與正規化常數。固定連續輸出的 0/1 圖只作示意，文字正式使用密度和邊際積分。

## 共同套路完稿
content/lessons/generation-control.json，SHA e2ba1e18793fe58d02d90cf2478b5406562c45bfcb04b4deb0c18a06cb9b4de0。
17節、11原幀＋2既有MaskGIT PDF圖、8題；原6 anchors全部保留。Root全文覆核通過；當次加噪 epsilon、unCLIP diffusion prior、D(z0/sz)已補清。
.qa/generation-control-render-check-20261110.json：133式實際KaTeX、HTML保留、55本機引用、13圖片皆通過。
六片來源（intro、原理1–4、共同套路）均已完整閱讀、成稿並完成 peer，於 sources/production/author-diffusion-20261110.json 標 complete。共同套路第一張表由 root 加入可捲動容器；最新報告對應上列 e2ba1e18… 版本。

## 三篇推導正式稿與來源覆核

- content/lessons/diffusion-objective.json：14 節、8 題、8 原幀與 1 張 ELBO 數值圖，SHA 52545e74b652c0f84c170f32e7e3c4623dbb9e9b500c34f067b5b6438f55683d。完整推導最大概似、邊際化、ELBO 與 posterior KL、DDPM 路徑分布；有限樣本平均、連續密度與支持條件均明寫。末節直接接 diffusion-posterior。
- content/lessons/diffusion-posterior.json：15 節、8 題、8 原幀與 1 張 Gaussian 後驗數值圖，SHA f98e1f70486935376ade08ecff48272fa3930141a97ce66a1c3684e0b292e05d。由 Bayes 將路徑目標拆為三項，完成平方得到 posterior，再推固定變異數 KL 與加權 epsilon-MSE。t=1 的 reconstruction decoder 單獨處理；tilde-beta_1=0 沒有代入 Gaussian KL。末節接 diffusion-sampling。
- content/lessons/diffusion-sampling.json：21 節、8 題、14 原幀，SHA 09cba74d78c93333320cc588420af96a63783a79ed3f92d5d05598386d529bde。完整涵蓋 DDIM 相鄰與跳步、文字及語音取樣、連續 embedding、離散 MASK transition、條件重填與 Mask-Predict／MaskGIT／Muse。末節接 generation-control 與 flow-matching。
- Root 完整閱讀三篇全部 50 節、24 題及數值輸出；ELBO、Gaussian 後驗、t=1 邊界、DDIM 索引、categorical Bayes 與 joint 條件重填均通過。Root 另檢視 ELBO 圖、後驗圖及 posterior 1139/1336/1396 秒原幀。作者完成所有字幕、PDF、候選原幀與採用圖說核對。
- 後驗圖原 legend 位於圖內；已移到座標外右側並縮短標籤，重新輸出與原尺寸檢視後三個峰值完整露出。最新圖片 SHA f0b93c10ef645af67b16aa1e503954de78af4d5eb61b824b17a01d127275773b。
- posterior 五欄加權損失表、sampling DDIM 相鄰／跳步與條件重填表均包 table-scroll、tabindex=0、role=region 與簡短 aria-label，保留可讀的最小寬度。

## 第三、四段原幀逐張核對

第三段 12 張候選 85,326,557,735,833,913,968,1139,1230,1336,1396,1490 秒均原尺寸檢視；採用 326,557,833,913,968,1139,1336,1396。
85 秒圖的 xt 與 xprev 標示對調，捨棄；735 是 ELBO 的較早動畫；1230 是 epsilon 換元前一步；1490 與1396內容重複。
採用的 968 秒圖給出完整 posterior，1139 是 Gaussian KL，1336 完成 epsilon 換元，1396 對上最後訓練目標。

第四段 17 張候選 47,142,217,338,441,470,516,605,622,665,778,814,885,936,960,1004,1053 秒均原尺寸檢視；採用 47,142,217,338,441,516,605,622,665,778,814,885,936,1004。
470 與441同一組實驗、960與936同一段 visual-token 迭代、1053與1004同一張平行生成比較，採完整且清楚的對應幀。
字幕中的模型名稱均對原投影片／論文核對：Tacotron 2 的推論 dropout 限 pre-net；WaveGrad 以 mel spectrogram 為條件；Diffusion-LM 的 learned-softmax rounding 與最近 embedding 的 clamping 分別說明；DiffuSeq 對 target 部分加噪；DiffusER 的 edit transition 與 D3PM 的 categorical transition 分開介紹。
Mask-Predict 原法的平行 argmax、低信心重遮罩與長度預測，已與課堂示意 END 分別對照。MaskGIT 的 image-token predictor 與固定 image decoder 各自說清楚。

## 新增第一手論文閱讀範圍

- Luo, Understanding Diffusion Models：https://arxiv.org/html/2208.11970v1 ，§2 ELBO，§3 Eq.46–56 Bayes telescope。講義使用自行逐項驗證的 Bayes 分解。
- The Curious Case of Neural Text Degeneration：https://arxiv.org/html/1904.09751v2 ，摘要、導論、§2–3.1、Figure 1–2；正文限定論文的 GPT-2 開放式文字生成實驗。
- Tacotron 2：https://arxiv.org/pdf/1712.05884 ，摘要、架構與 §2.2，核對推論 pre-net dropout=0.5。
- WaveGrad：https://arxiv.org/pdf/2009.00713 ，摘要、導論、Figure 1、§4.1–4.4 的條件與資料設定。
- Diffusion-LM：https://arxiv.org/pdf/2205.14217 ，摘要、§4.1–4.2、§5.1，含 embedding、rounding、clamping 與 continuous control。
- DiffuSeq：https://arxiv.org/pdf/2210.08933 ，摘要、§2–3 至 Eq.2，核對串接 source 與 target、只對 target 加噪。
- DiffusER：https://arxiv.org/pdf/2210.16886 ，摘要、導論、Figure 1、§2、§3.1 的 edit transition。
- D3PM：https://arxiv.org/html/2107.03006v3 ，摘要、§2、§3.1–3.4，核對 row-stochastic transition、absorbing MASK 與 posterior。
- Mask-Predict：https://aclanthology.org/D19-1633.pdf ，摘要、§2.1–2.3、§3.1、Figure 1，核對 masked loss、長度預測、平行 argmax 與重遮罩。
- MaskGIT：https://arxiv.org/abs/2202.04200 。原 PDF 保存 .qa/primary-papers/maskgit-2202.04200.pdf（23 頁、27,178,546 bytes）；以 fitz 擷取前6頁至 .qa/maskgit-method-text.txt，實際讀取第1–515行，涵蓋摘要、導論、related work、§3.1–3.3 與 §4.1 開頭。核對兩階段 VQ tokenizer 與 masked-token training／iterative generation。
- Muse：https://arxiv.org/html/2301.00704v1 ，摘要、導論、§2.3–2.8，核對 frozen T5、base 256 tokens 的24輪與 super-resolution 4096 tokens 的8輪設定。

## 新增數值實驗與最終檢查

experiments/diffusion_objective_examples.py，最終 SHA 68173cdd01930e3477dd91d104f350bc47035543759f29ab7b577a6d9aafb7c9。12 組例子、39 個檢查通過，輸出 experiments/output/diffusion-objective/verified-examples.json。
例子涵蓋 3A1B 最大概似、2-state latent ELBO、連續常態密度、四條 binary paths 的 ELBO 與三項拆解、Gaussian precision posterior、兩種反向變異數的 weighted MSE、共享參數造成的加權最優值、DDIM 相鄰與500→100跳步、absorbing MASK posterior、合法字詞 joint、greedy／整句 MAP、embedding rounding。
條件重填直接由 joint_answers 計算兩個 marginal、第二字給定第一字與第一字給定第二字的 conditional table，重新組成答案分布並加總有效答案機率。把 joint 機率改掉仍會重新運算，沒有把成功率寫死。
實跑 process 5296cbbc77ca412f8752ff4b6de453b4，exit 0，final cursor 14061；Root 已讀完整643行 JSON 輸出。之後僅修改 posterior plot 的 legend 版面；繪圖 process 8503c243cc104db998fa25f200585553，exit 0，數值未變。
最終 scoped render：
- diffusion-basics：174式、14圖、50本機引用，SHA 8b2c68ee…。
- generation-control：133式、13圖、55本機引用，SHA e2ba1e18…。
- diffusion-objective：156式、9圖、33本機引用，SHA 52545e74…。
- diffusion-posterior：177式、9圖、34本機引用，SHA f98e1f70…。
- diffusion-sampling：95式、14圖、62本機引用，SHA 09cba74d…。
每份 .qa/<lesson-id>-render-check-20261110.json 均保存實際 lesson_path、完整 SHA256、獨立 formula_path／formula_sha256、抽取與 render 計數相等、HTML公式保留、引用檢查與 issues=[]。
舊 validator 的 Node 呼叫誤讀 compression 公式檔，曾產生錯誤的199式計數；已改以每篇公式檔參數載入，加入抽取／渲染數量相等斷言，以上五份報告全部重跑覆蓋。Root 已另外在實際頁面確認 basics 與 generation-control 公式。
最後三支 ASR 僅新增 reviewed=true、日期與 review_scope，cues 原內容保持不變；.qa/diffusion-asr-review-update-20261110.json 保存修改前後檔案 SHA 與 cue_payload_unchanged=true。寫入 process b84919b622c24aea8e3b137ad6d6ec57，exit 0，cursor 797。
六片完整狀態存 sources/production/author-diffusion-20261110.json；取得 metadata 存 sources/notes/diffusion-generation-acquisition-20261110.json。共享 catalog、index、routes 由 root 整合。
