# GAN Photo Editing（2018）來源閱讀

成品：`content/lessons/gan-photo-editing-2018.json`  
影片：`Lhs_Kphd0jg`，https://www.youtube.com/watch?v=Lhs_Kphd0jg  
官方課表： https://speech.ee.ntu.edu.tw/~hylee/mlds/2018-spring.php  
課表項目：`mlds2018-spring-t05-r009`  
製作日期：2026-11-18

## 已讀原音與投影片

OpenAI Audio Transcriptions API 使用 `gpt-transcribe`，沿現有 `scripts/transcribe_openai_clip.py` 執行。三個回應全文已讀：

- `sources/transcripts/Lhs_Kphd0jg.openai-000000-000480.json`：請求 0–480 秒，文字 3,252 字元。
- `sources/transcripts/Lhs_Kphd0jg.openai-000478-000960.json`：請求 478–960 秒，文字 1,617 字元。
- `sources/transcripts/Lhs_Kphd0jg.openai-000958-001367.json`：請求 958–1367 秒，文字 3,059 字元。

相鄰片段重疊 2 秒。原始 API 回應保存模型、請求起訖與完整文字，沒有逐字時間戳。下載媒體 `sources/video/Lhs_Kphd0jg.mp4` 是 640×480，ffprobe 實際時長 1365.694 秒；全片音訊覆蓋到此 EOF。第三段保留原請求 end=1367，音訊裁切到媒體結尾；原始回應未改。

官方 PDF： https://speech.ee.ntu.edu.tw/~tlkagk/courses/MLDS_2018/Lecture/PhotoEditing.pdf  
官方 PPTX： https://speech.ee.ntu.edu.tw/~tlkagk/courses/MLDS_2018/Lecture/PhotoEditing.pptx

PDF 共 14 頁，全文與各頁圖像全讀。PPTX 14 張投影片文字與兩段非空備註全讀，示範畫面對照原課所播放內容。來源檔：

- `sources/pdf/gan-photo-editing-2018.pdf`
- `sources/pptx/gan-photo-editing-2018.pptx`
- `sources/text/gan-photo-editing-2018.txt`
- `assets/slides/gan-photo-editing-2018/page-001.webp` 至 `page-014.webp`，每張 1296×972。

## 概念與原片對照

下列時間是依畫面整理的概念區段；正文圖片的秒數是實際擷取時間。

| 原片約略範圍 | 已讀內容與正文處理 |
| --- | --- |
| 00:00–01:20 | 人臉屬性滑桿，Bald、Black/Blond Hair、Eyeglasses、Male、Mustache、Smiling、Young、Attractive、Pale Skin、Big Nose |
| 01:20–05:30 | 修改 code 控制圖像；影像／屬性標籤需要連到 code；固定 G、訓練 E 的重建路徑與 discriminator 初始化 |
| 05:30–07:45 | 長髮／非長髮平均 code 相減，將屬性方向加回原 code；對應開場滑桿 |
| 07:45–11:59 | iGAN 包包改形、鞋子改色、草圖生成山景與新鞋款，包含無口述的操作序列 |
| 12:00–12:49 | Neural Photo Editor 染髮、去鬍子、加鬍子，逐個前後畫面比對 |
| 12:50–14:59 | code 空間中的附近搜尋，黑 T 恤改紅的例子 |
| 15:00–17:15 | 直接最佳化 z、encoder、encoder 初始化再最佳化；pixel loss、VGG feature loss與初始化影響 |
| 17:15–19:15 | 編修 U、code 距離平方、負的 discriminator 分數；固定 G/D，對 z 更新 |
| 19:15–21:15 | 超解析配對資料；bicubic、SRResNet、SRGAN、原圖；衣領與頭飾清晰但花紋改變 |
| 21:15–21:45 | 補圖配對資料與圖中的 global/local 判別分支 |
| 21:45–22:45.694 | 舊法缺柱與錯眼睛、新法補圖、移人影、移墨鏡與改髮型；最後關於頭髮的提問 |

## 圖像已讀與採用範圍

`sources/frames/Lhs_Kphd0jg.json` 收錄 108 張候選原幀。先看全片接觸表，再對 demo 加密抽幀；正文採用的每張原幀均以 native image 工具逐張看過。來源投影片 14 頁也逐頁看過。

正文 32 張圖：23 張原片關鍵幀與 9 張清晰官方投影片。

採用原幀秒數：40, 45, 490, 500, 510, 600, 605, 650, 670, 680, 700, 735, 745, 750, 755, 760, 765, 1325, 1329, 1333, 1334, 1340, 1345。

- 40、45：屬性滑桿帶動一整組臉孔。
- 490、500、510：原包包 → 形狀筆畫 → 縮短包身。
- 600、605：藍色筆畫、GAN embedding 與整體鞋面變色。
- 650、670：山峰輪廓 → 藍天、綠地與白色山頂。
- 680、700：鞋款輪廓候選 → 紅鞋面與淺色鞋底。
- 735、745：金髮 → 深色髮型。
- 750、755：減少鬍子。
- 760、765：增加鬍子。
- 1325：新舊方法的柱子與眼部結果。
- 1329、1333、1334：人影 → 遮罩 → 接回窗格和背景。
- 1340、1345：補出雙眼，再調整髮型。

採用 PDF 頁：2, 4, 5, 7, 8, 9, 12, 13, 14。原幀 640×480、投影片 1296×972，正文保留對應 width/height、獨立 alt 與解讀圖說、放大原圖連結、原片秒數。

## 術語與書目核對

- ASR 的「z lone」依 PDF 第 5 頁整理為原式 z_long；正文用 d_long 表示屬性方向，與個別圖像 code 區分。
- ASR 的 ST/XT 指向目標圖，依 PDF 第 8 頁寫為 x_target。
- ASR 超解析段「E0」對照圖片與上下文整理為衣領，與頭飾一起對照原圖。
- Encoder 訓練沿原音與第 4 頁的 fixed G；參數可由 discriminator 相容部分初始化，輸出層依 code 維度安排。
- 第 9 頁 D 越高越好；編修目標中的負號保留。G、D 固定，更新 z。
- SRGAN 正式會議為 CVPR 2017。原課第 12 頁列 CVPR 2016；正文引用與來源欄採 CVF 正式書目。原圖不改。
- IAN arXiv 首版 2016-09-22、修訂版 2017-02-06，正文只用摘要核對 VAE/GAN 結合與編修定位。
- Completion 原 Waseda 專案入口已遷至作者筑波大學頁，正文使用新入口。

補充主來源已讀範圍：

1. https://www.cs.cmu.edu/~junyanz/projects/gvm/ ：摘要、操作模式、出版資訊。包包／鞋子／山景細節另直接讀原片 demo。
2. https://arxiv.org/abs/1609.07093 ：摘要與版本歷史。
3. https://openaccess.thecvf.com/content_cvpr_2017/html/Ledig_Photo-Realistic_Single_Image_CVPR_2017_paper.html ：CVF 書目、摘要；Figure 2 圖說與數字對照官方第 12 頁。
4. https://iizuka.cs.tsukuba.ac.jp/projects/completion/ ：作者專案頁摘要、架構、出版資訊；global/local 分支作用與僅在訓練使用。

## 教學手算與實跑

這些小數字是把課中公式縮成可操作的例子，正文直接稱為手算；人物、效果與演算法來源仍依原片／投影片。

- 屬性平均差：long mean=(3,2)、not-long mean=(0,1)、方向=(3,1)；z0=(1,-2)、alpha=0.5 得 (2.5,-1.5)。
- 固定 G(z)=2z，L=(2z−1)^2。從 z=0、步長 0.1 更新，得到 z=0.4、G(z)=0.8、loss=0.04。
- 三項目標：lambda1=1 時，A=-0.01、B=0.66；lambda1=0.1 時，A=-0.019、B=-0.069。
- 以上兩段正文 Python 與兩組 loss 數值已用專案 Python 實跑，輸出與正文一致。
- 具體顏色 U、編修目標鏈式梯度、洞外保留／洞內更新的合成式，是從課中操作整理的教學式子。
- 9 題小測答案覆蓋平均差方向、固定 G、初始化、D 符號、code 距離、對 z 微分、SR 紋理、補圖配對與 global/local 作用。

共用 catalog、routes、README、production、app/build 未由本子代理改寫。正式整合與頁面互審交由 root。

## 互審補充：補圖判別分支
已讀 Iizuka 等人論文 §3.3（PDF 第 4–5 頁）：global/local 各輸出 1024 維特徵，拼成 2048 維後交給共同真假分類器。正文補上兩支特徵最後合併的說明。來源：https://esslab.jp/publications/IizukaSIGGRAPH2017.pdf
