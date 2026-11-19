# 生成式 AI 怎麼接出答案：從下一個 token 到可重跑的聊天模型

## 先看這一小步：模型收到問題，先選哪個 token？


<p>輸入「臺灣最高的山是哪座？」後，畫面上出現「玉山」。我們平常會把這件事看成一次回答；這堂課把它拆開：先選「玉」，把「玉」接回輸入，再選「山」，最後選擇結束。整段回答就是這樣長出來的。</p>
<p><strong>token 是模型處理序列時使用的單位。</strong>文字 token 可能是一個字、一個詞、含空白的詞片段，甚至是尚未湊成完整字元的位元組片段。這裡先沿用課堂的「玉／山」示意，後面會實際印出 tokenizer 把文字切成哪些 ID。</p>
<figure><a href="assets/frames/morning-genaiprinciples2026/frame-000175.webp"><img src="assets/frames/morning-genaiprinciples2026/frame-000175.webp" alt="問題進入語言模型，第一個輸出是玉" width="1280" height="720" loading="eager"></a><figcaption>看箭頭的右端：這一次計算先產生「玉」。答案還在生成中，後面兩個狀態要用新的輸入再算。 <a href="https://www.youtube.com/watch?v=TigfpYPJk1s&amp;t=175s">原片 2:55</a>。</figcaption></figure>
<p>把機器看到的輸入記成 \(x\)，目前已產生的 token 記成 \(y_1,\ldots,y_{t-1}\)。第 \(t\) 步要計算的是：</p>
<p>\[P(y_t\mid x,y_1,\ldots,y_{t-1})\]</p>
<p>右邊的直線讀成「在這些內容已知時」。例如第二步已知問題和「玉」，它要估計接「山」、接其他字，或直接結束，各有多少機率。</p>

## 把剛選到的內容接回去，下一步的問題就變了


<p>先沿著原課的三個畫面走一次。每一列都是一次模型計算；較下面的列，比上一列多看見剛生成的內容。</p>
<figure><a href="assets/frames/morning-genaiprinciples2026/frame-000235.webp"><img src="assets/frames/morning-genaiprinciples2026/frame-000235.webp" alt="第一步輸出玉，第二步輸入已包含玉" width="1280" height="720" loading="lazy"></a><figcaption>第一步的「玉」已接在原問題後面。第二次送進模型的內容因此變長，模型要接的是「……哪座？玉」後面的單位。 <a href="https://www.youtube.com/watch?v=TigfpYPJk1s&amp;t=235s">原片 3:55</a>。</figcaption></figure>
<figure><a href="assets/frames/morning-genaiprinciples2026/frame-000258.webp"><img src="assets/frames/morning-genaiprinciples2026/frame-000258.webp" alt="第二步輸出山，第三步輸入已包含玉山" width="1280" height="720" loading="lazy"></a><figcaption>第二次選到「山」，輸入累積成「……哪座？玉山」。第三步根據這份完整前文，決定回答是否還要繼續。 <a href="https://www.youtube.com/watch?v=TigfpYPJk1s&amp;t=258s">原片 4:18</a>。</figcaption></figure>
<figure><a href="assets/frames/morning-genaiprinciples2026/frame-000274.webp"><img src="assets/frames/morning-genaiprinciples2026/frame-000274.webp" alt="第三步輸出END，回答完成" width="1280" height="720" loading="lazy"></a><figcaption>第三次選到 END，這條生成路徑停下來。實際模型使用哪一個結束 token，要查看它的 tokenizer 與 generation 設定。 <a href="https://www.youtube.com/watch?v=TigfpYPJk1s&amp;t=274s">原片 4:34</a>。</figcaption></figure>
<p>這種「用已知前文預測下一個單位，再把結果加回前文」的生成方式，稱為<strong>自迴歸生成（autoregressive generation）</strong>。過程中模型參數維持固定；改變的是每一步收到的序列。</p>
<pre><code>目前序列 = 原始輸入
重複：
    機率 = 模型(目前序列) 最後一個位置的預測
    下一個 ID = 依生成規則選擇(機率)
    目前序列 = 目前序列 + [下一個 ID]
    若選到結束 ID，或已達新 token 上限：停止</code></pre>
<p>這段流程後面會真的跑。先記住兩個停止原因：模型選到結束符號，以及程式用長度上限把生成截住。它們會留下不同的輸出。</p>

## 模型先給一張機率表，程式再選要走的分支


<p>原課在「人工」後面列出「呼」「智」和其他候選。這張表描述的是<strong>下一步的條件機率</strong>；生成程式可以選最高機率，也可以按某個機率分布抽樣。</p>
<figure><a href="assets/frames/morning-genaiprinciples2026/frame-000425.webp"><img src="assets/frames/morning-genaiprinciples2026/frame-000425.webp" alt="人工後面的候選包含呼與智，各有不同機率" width="1280" height="720" loading="lazy"></a><figcaption>課堂示意中，「智」的機率為 0.5，「呼」為 0.2。選出其中一個後，下一次的分布會依新的前文重新計算。 <a href="https://www.youtube.com/watch?v=TigfpYPJk1s&amp;t=425s">原片 7:05</a>。</figcaption></figure>
<p>因此，同一個問題可能走出「玉山」「是玉山」或「答案是玉山」等路徑。開頭不同，後面要接的內容也會不同；我們逐步選的是 token，而一個意思可以由多條文字路徑表達。</p>
<figure><a href="assets/frames/morning-genaiprinciples2026/frame-000570.webp"><img src="assets/frames/morning-genaiprinciples2026/frame-000570.webp" alt="臺灣最高的山問題分出玉山、是玉山、答案是玉山與冰淇淋等路徑" width="1280" height="720" loading="lazy"></a><figcaption>原片同時畫出幾條合理回答與「冰淇淋」分支。文字接得下去時，也可能沿著內容錯誤的路徑繼續。 <a href="https://www.youtube.com/watch?v=TigfpYPJk1s&amp;t=570s">原片 9:30</a>。</figcaption></figure>
<p>要算一條完整路徑的機率，就把每一步在該前文下的條件機率相乘。假設我們另設一個手算例子：接「玉」為 0.5，在「玉」後接「山」為 0.8，在「玉山」後結束為 0.9，這條含結束符號的路徑機率就是 \(0.5\times0.8\times0.9=0.36\)。這三個數是本篇選的算例；真正模型的每一步數字會在後面的執行紀錄中列出。</p>

## 只多一句條件，下一步該偏向的答案就變了


<p>「黃色的」後面常接名詞，靠的是語言使用的規律；「水的沸點是攝氏」後面要接多少，還牽涉世界知識。當前文再加上「在 0.5 大氣壓下」，原本熟悉的 100 就不再是合適答案。</p>
<figure><a href="assets/frames/morning-genaiprinciples2026/frame-000737.webp"><img src="assets/frames/morning-genaiprinciples2026/frame-000737.webp" alt="語言知識與世界知識的對照，沸點題加入0.5大氣壓條件" width="1280" height="720" loading="lazy"></a><figcaption>看最下面那一列：新增的壓力條件改變了問題。模型要把這句條件放進下一個 token 的計算，而不是只延續最常出現的句型。 <a href="https://www.youtube.com/watch?v=TigfpYPJk1s&amp;t=737s">原片 12:17</a>。</figcaption></figure>
<p>這也說明了提示詞為什麼會影響回答：提示詞是模型這一次計算的條件。條件可以是問題、背景資料、前一輪對話、你要求的輸出格式，也可以是工具剛查到的內容。</p>
<p>後面會遇到一個很直觀的對照：原課模型對「1+1=」偏向輸出 2；加上「在二進位中」後，偏向輸出 10。本篇的 SmolLM2-135M-Instruct 對同一個中文二進位前綴，實測仍偏向 2，我們會把兩份實際結果分開看，追到機率表和 token 切法。</p>

## 保留指令，換一篇新聞再試一次

<p>2024 年導論從一個小需求開始：把新聞分成政治、社會、財經、生活、影視娛樂、體育。講者在聊天框裡先列出這六類，再要求「只給我類別就好」，最後才貼文章。這樣一來，讀輸出時有兩個具體項目可看：選到了哪一類，以及有沒有多寫其他文字。</p>
<figure><a href="assets/frames/genai-introduction2024/AVIKFXLCPY8/t180000.webp"><img src="assets/frames/genai-introduction2024/AVIKFXLCPY8/t180000.webp" width="1278" height="720" loading="lazy" alt="新聞分類提示先列六個類別，要求只回類別，新聞內容欄仍空白"></a><figcaption>先決定三件事：要做新聞分類、答案從六類選一個、回覆只留下類別。此時還沒貼入新聞。 <a href="https://www.youtube.com/watch?v=AVIKFXLCPY8&amp;t=180s">原片 3:00</a></figcaption></figure>
<p>把這個提示拆成三行，就能拿去處理自己的資料：</p>
<div class="table-scroll" tabindex="0" role="region" aria-label="新聞分類提示的三個部分"><table><thead><tr><th scope="col">放進輸入的部分</th><th scope="col">本例內容</th></tr></thead><tbody><tr><th scope="row">任務與選項</th><td>將新聞分成政治、社會、財經、生活、影視娛樂、體育</td></tr><tr><th scope="row">回答格式</th><td>只回一個類別名稱</td></tr><tr><th scope="row">這次要處理的資料</th><td>新聞全文</td></tr></tbody></table></div>
<figure><a href="assets/frames/genai-introduction2024/AVIKFXLCPY8/t212000.webp"><img src="assets/frames/genai-introduction2024/AVIKFXLCPY8/t212000.webp" width="1278" height="720" loading="lazy" alt="元宵滿月新聞貼入相同分類提示，模型回覆生活"></a><figcaption>第一篇談元宵滿月，原示範回覆「生活」。指令與新聞放在同一則輸入中，畫面留下了完整配對。 <a href="https://www.youtube.com/watch?v=AVIKFXLCPY8&amp;t=212s">原片 3:32</a></figcaption></figure>
<figure><a href="assets/frames/genai-introduction2024/AVIKFXLCPY8/t234000.webp"><img src="assets/frames/genai-introduction2024/AVIKFXLCPY8/t234000.webp" width="1278" height="720" loading="lazy" alt="原訊息切到編輯後的第二版本，保留六類指令、換成藝人新聞，回覆影視娛樂"></a><figcaption>保留分類與格式指令，將新聞換成藝人訪談；原示範回覆「影視娛樂」。訊息下方的 2/2 顯示這是編輯後的版本。 <a href="https://www.youtube.com/watch?v=AVIKFXLCPY8&amp;t=234s">原片 3:54</a></figcaption></figure>
<p>第二次操作把原訊息裡的新聞內容換掉，前面的分類與格式要求都留下來。你可以照這個順序比較自己的兩篇文章：固定任務、換輸入，再記下完整輸出。若模型選了允許的類別卻判錯內容，就回頭檢查分類定義與文章線索；若答案多出一段解釋，就調整輸出格式要求。</p>
<p>這個需求的答案有六種；語言模型則透過生成「生活」或「影視娛樂」這串文字來交出類別。想把同一段提示做成按鈕，可接 <a href="#/lesson/genai2024-hw3-api-apps?section=an-app-starts-with-a-job">2024 HW3：把固定指令與使用者輸入接成應用</a>。</p>

## 想做什麼工作，就從圖上找到它的位置

<p>同一個模型可以幫新聞分類，也可以續寫文章。要描述它在做什麼，先看輸入交給它哪個任務；要描述它怎麼做，再往模型與資料裡看。2024 年導論用這張交疊圖，把這兩個方向放在一起。</p>
<figure><a href="assets/frames/genai-introduction2024/JGtqpQXfJis/t870000.webp"><img src="assets/frames/genai-introduction2024/JGtqpQXfJis/t870000.webp" width="1278" height="720" loading="lazy" alt="人工智慧與生成式人工智慧表示目標，機器學習及深度學習的方法區域和它們交疊"></a><figcaption>沿圖上的標籤讀：人工智慧與生成式人工智慧描述想完成的工作；機器學習與深度學習描述採用的方法。分類和生成，都可以落在機器學習方法的範圍裡。 <a href="https://www.youtube.com/watch?v=JGtqpQXfJis&amp;t=870s">原片 14:30</a></figcaption></figure>
<div class="table-scroll" tabindex="0" role="region" aria-label="人工智慧的目標與方法"><table><thead><tr><th scope="col">名稱</th><th scope="col">沿著哪個方向理解</th><th scope="col">本篇的例子</th></tr></thead><tbody><tr><th scope="row">人工智慧</th><td>讓機器完成需要智慧的工作</td><td>讀文章、回答問題、判斷類別</td></tr><tr><th scope="row">生成式人工智慧</th><td>產生有結構的內容</td><td>將 token 接成回答，或產生圖片與聲音</td></tr><tr><th scope="row">機器學習</th><td>由資料決定函數中的參數</td><td>用輸入與答案配對，找出函數如何計算</td></tr><tr><th scope="row">深度學習</th><td>用多層神經網路來做機器學習</td><td>後面要拆開的語言模型</td></tr></tbody></table></div>
<p>例如，貓狗分類的工作是選出類別，學習方法可以是神經網路；寫一篇文章的工作是生成文字，學習方法也可以是神經網路。圖上的交疊就在表達這種組合。原教材第 11 頁接著改用層層包住的畫法，聚焦在課程主要討論的深度學習生成模型。<a href="sources/pdf/genai2024-0223-intro-gai.pdf#page=10">對照原教材第 10–11 頁</a>。</p>

## 訓練改參數；生成時用參數算下一步


<p>可以先把語言模型想成一個有很多可調參數的函數。簡單的 \(f(x)=ax+b\) 有兩個參數 \(a,b\)；語言模型的函數大得多，輸入是 token 序列，輸出是下一個 token 的分數。這些已學到的參數統稱為 \(\theta\)。</p>
<figure><a href="assets/frames/morning-genaiprinciples2026/frame-000870.webp"><img src="assets/frames/morning-genaiprinciples2026/frame-000870.webp" alt="用函數及參數理解大型語言模型" width="1280" height="720" loading="lazy"></a><figcaption>講者先用帶參數的函數建立直覺。先知道資料如何影響參數，就能理解為什麼同一個輸入交給不同模型會得到不同機率。 <a href="https://www.youtube.com/watch?v=TigfpYPJk1s&amp;t=870s">原片 14:30</a>。</figcaption></figure>
<p>原課把資料來源整理成三條線：</p>
<div class="table-scroll"><table><thead><tr><th>資料從哪裡來</th><th>學習時希望模型改變什麼</th></tr></thead><tbody><tr><td>大量現成文章</td><td>給一段前文，讓後續原文成為訓練目標，學到語言與內容規律。</td></tr><tr><td>人寫的問題與回答示範</td><td>讓模型在提問、指令與指定格式後，傾向接出合適的回答。</td></tr><tr><td>人對回答的偏好或回饋</td><td>依回答的評價調整模型，增加較受偏好的生成行為。</td></tr></tbody></table></div>
<figure><a href="assets/frames/morning-genaiprinciples2026/frame-001006.webp"><img src="assets/frames/morning-genaiprinciples2026/frame-001006.webp" alt="網路文章、人類示範與人類回饋三種學習資料" width="1280" height="720" loading="lazy"></a><figcaption>三條線的資料形態不同。先從文章學會接續，再用回答示範與偏好資料調整行為，是理解預訓練與對齊的起點。 <a href="https://www.youtube.com/watch?v=TigfpYPJk1s&amp;t=1006s">原片 16:46</a>。</figcaption></figure>
<p>你打入一段新提示時，這篇的生成程式會把它放進輸入，使用同一組權重重新計算；程式沒有執行參數更新。若你正在訓練，流程才會另外計算損失、梯度並更新參數。想往後看三條線各怎麼做，可以接 <a href="#/lesson/pretrain-alignment">預訓練、示範與偏好對齊</a>。</p>
<h3>用兩筆資料，把訓練與推論算完</h3>
<p>2024 年導論先把函數形式定成 \(f(x)=ax+b\)。資料說 \(x=4\) 時輸出 5，\(x=2\) 時輸出 −1。把兩個條件寫在一起：</p>
<figure><a href="assets/frames/genai-introduction2024/JGtqpQXfJis/t510000.webp"><img src="assets/frames/genai-introduction2024/JGtqpQXfJis/t510000.webp" width="1278" height="720" loading="lazy" alt="線性函數以四對應五、二對應負一求得a等於三、b等於負七，接著問x等於一的輸出"></a><figcaption>先假設函數長成 ax+b，再用兩筆資料解出 a=3、b=−7。畫面把 x=1 的輸出留成問號；代入後得到 −4，計算寫在下方。 <a href="https://www.youtube.com/watch?v=JGtqpQXfJis&amp;t=510s">原片 8:30</a></figcaption></figure>
<p>\[\begin{aligned}4a+b&=5\\2a+b&=-1\end{aligned}\]</p>
<p>上式減下式得到 \(2a=6\)，所以 \(a=3\)；再代回 \(2a+b=-1\)，得到 \(b=-7\)。這一步用資料決定參數。接著固定 \(a,b\)，把新輸入 \(x=1\) 放進去：</p>
<p>\[f(1)=3\times1-7=-4.\]</p>
<p>這一步就是推論。回頭代入原本的 4 與 2，也確實分別得到 5 與 −1。這個小例子只用兩個參數，直接解方程就完成訓練；下面的貓狗示意把參數換成很多個，仍沿著「資料決定參數，再拿新輸入計算」這條路走。</p>
<figure><a href="assets/frames/genai-introduction2024/JGtqpQXfJis/t756000.webp"><img src="assets/frames/genai-introduction2024/JGtqpQXfJis/t756000.webp" width="1278" height="720" loading="lazy" alt="下方四筆貓狗配對用來訓練，上方將新圖片交給固定參數的模型做推論"></a><figcaption>下方配對提供訓練用的輸入與答案；上方把一張新圖片送進已定下參數的函數。a=1.3、b=−7.2、c=0.4 是講者示意模型內含許多參數的數字。 <a href="https://www.youtube.com/watch?v=JGtqpQXfJis&amp;t=756s">原片 12:36</a></figcaption></figure>
<p>畫面紅框中的四筆配對是訓練資料，上方的新圖片則用來觀察推論結果。想追模型怎麼一點一點調整參數，可接下一節的 <a href="#/lesson/genai-principles-2025?section=one-loss-step">損失、梯度與一次更新</a>。</p>

## 親手推一次：把正確 token 的機率往上拉


<p>先把大模型縮成四個候選，直接把四個分數當作可調參數。這是本篇自設的數值算例，輸入分數為 \(z=[2,1,0,-1]\)，訓練目標是第 1 個候選。分數還不是機率；用 softmax 把它們轉成總和為 1 的分布：</p>
<p>\[p_i=\frac{e^{z_i}}{\sum_j e^{z_j}}\]</p>
<div class="table-scroll"><table><thead><tr><th>候選</th><th>分數 z</th><th>更新前機率 p</th><th>梯度 p − 目標</th></tr></thead><tbody><tr><td>第 1 個，正確目標</td><td>2</td><td>0.643914</td><td>−0.356086</td></tr><tr><td>第 2 個</td><td>1</td><td>0.236883</td><td>0.236883</td></tr><tr><td>第 3 個</td><td>0</td><td>0.087144</td><td>0.087144</td></tr><tr><td>第 4 個</td><td>−1</td><td>0.032059</td><td>0.032059</td></tr></tbody></table></div>
<p>用負對數機率作為損失，\(L=-\log p_1=0.440190\)。正確目標機率越低，損失越大。這個損失對各分數的梯度為 \(\partial L/\partial z_i=p_i-\mathbf{1}[i=1]\)：正確候選的梯度為負，其他候選為正。</p>
<p>學習率取 0.5，做一次 \(z\leftarrow z-0.5\nabla_zL\)：</p>
<p>\[\begin{aligned}z'&=[2.178043,\;0.881559,\\&\qquad-0.043572,\;-1.016029].\end{aligned}\]</p>
<p>再次 softmax 後，正確候選的機率從 <strong>0.643914 升到 0.702775</strong>。正確分數往上、其餘往下，這就是這一步訓練的方向。</p>
<p>在真正的神經網路裡，分數由參數 \(\theta\) 計算而來；反向傳播會把上述梯度再傳回各層參數。這裡為了讓每個數字都能手算，直接更新四個分數。程式的 <code>toy_mechanics()</code> 已用實際張量運算保存損失、梯度與更新前後分布，見 <a href="experiments/output/morning-genaiprinciples2026/mechanics.json">mechanics.json</a>。</p><figure><a href="assets/diagrams/morning-genaiprinciples2026/loss-step.png"><img src="assets/diagrams/morning-genaiprinciples2026/loss-step.png" alt="四候選做一次梯度更新，正確候選機率從0.6439增加至0.7028" width="1760" height="992" loading="lazy"></a><figcaption>從已保存的 PyTorch 算例繪圖。A 是本篇指定的正確目標；其餘三個分數也一起更新，因此四個機率仍加總為 1。</figcaption></figure>

## 看到問句，模型也可能把問句繼續寫下去


<p>假如模型的工作是接續文字，那「臺灣最高的山是哪座？」後面接「誰來告訴我呀？」也很自然。這種接法延續了發問者的語氣；我們想要的卻是另一個角色開始回答。</p>
<figure><a href="assets/frames/morning-genaiprinciples2026/frame-001048.webp"><img src="assets/frames/morning-genaiprinciples2026/frame-001048.webp" alt="同一個問題後面可以接誰來告訴我呀，也可以接玉山" width="1280" height="720" loading="lazy"></a><figcaption>這兩條分支都能形成文字。要讓模型接下來以回答者身分說話，需要把對話格式放進輸入。 <a href="https://www.youtube.com/watch?v=TigfpYPJk1s&amp;t=1048s">原片 17:28</a>。</figcaption></figure>
<p>原課先用白話格式示範：在問題前加「使用者問：」，後面加「AI 答：」。此時模型續寫的位置落在回答欄位，前文也告訴它上一段屬於誰。</p>
<figure><a href="assets/frames/morning-genaiprinciples2026/frame-001149.webp"><img src="assets/frames/morning-genaiprinciples2026/frame-001149.webp" alt="使用者看到的單句問題，展開成使用者問與AI答的聊天模板" width="1280" height="720" loading="lazy"></a><figcaption>上面是使用者輸入的問題，下面是實際送入模型的文字結構。Chat template 就是把一串角色與訊息，轉成模型訓練時熟悉的格式。 <a href="https://www.youtube.com/watch?v=TigfpYPJk1s&amp;t=1149s">原片 19:09</a>。</figcaption></figure>
<p><strong>聊天模板（chat template）</strong>會處理角色名稱、訊息邊界、回合結束與下一個回答的開頭。實際模型往往使用專用 token；後面會把 SmolLM2 的完整模板印出來，再對照裸問句、自訂格式與官方格式各自生成了什麼。</p>

## 第二輪的「第二高的呢？」靠哪段前文接上話？


<p>先問「臺灣最高的山是哪座？」，模型答「玉山」。接著只問「第二高的呢？」。這句話省略了地點與比較對象；下一次輸入若帶著前一輪問答，模型就能沿著「臺灣的山」這個主題續接。</p>
<figure><a href="assets/frames/morning-genaiprinciples2026/frame-001271.webp"><img src="assets/frames/morning-genaiprinciples2026/frame-001271.webp" alt="兩輪對話被串接成同一份模型輸入，第二輪回答雪山" width="1280" height="720" loading="lazy"></a><figcaption>下方紅框包含第一個問題、先前回答，以及「第二高的呢？」。模型第二次收到的是這一整串對話。 <a href="https://www.youtube.com/watch?v=TigfpYPJk1s&amp;t=1271s">原片 21:11</a>。</figcaption></figure>
<p>在程式裡，通常先保存角色與內容：</p>
<pre tabindex="0" role="region" aria-label="第二輪的「第二高的呢？」靠哪段前文接上話？"><code>messages = [
    {"role": "user", "content": "臺灣最高的山是哪座？"},
    {"role": "assistant", "content": "玉山。"},
    {"role": "user", "content": "第二高的呢？"},
]</code></pre>
<p>再由聊天模板把這個列表轉成一條 token 序列。對話紀錄越長，這次輸入通常也越長；如果程式只傳最後一句，模型就只會看到最後一句及模板自動補入的內容。</p>
<p>本篇的實驗用訂單編號 731 做對照，會列出有、無這段歷史時的完整輸入與實際答案。關於長對話要保留哪幾段，可以接著讀 <a href="#/lesson/context-selection">上下文選擇</a>。</p>

## 今天幾號，要從這次輸入的哪裡知道？


<p>「今天」會隨執行時間改變。若應用程式希望回答能用到當天日期，可以在每次請求時取得日期，放進模型會讀到的訊息裡。原課把這段內容放在 <strong>system prompt（系統訊息）</strong>：它和使用者問題一起成為模型的輸入。</p>
<figure><a href="assets/frames/morning-genaiprinciples2026/frame-001640.webp"><img src="assets/frames/morning-genaiprinciples2026/frame-001640.webp" alt="系統訊息提供2025年9月12日與模型名字，使用者詢問日期" width="1280" height="720" loading="lazy"></a><figcaption>原片這一頁的日期是 2025 年 9 月 12 日。下載版 PDF 第 20 頁使用 9 月 6 日；兩者都在示範由輸入提供當日資訊。 <a href="https://www.youtube.com/watch?v=TigfpYPJk1s&amp;t=1640s">原片 27:20</a>。</figcaption></figure>
<p>例如這次請求可以包含 <code>system: 今天是 2030-05-17。</code>，以及 <code>user: 今天幾號？</code>。後面本機實驗就是使用這個刻意指定的測試日期，再檢查輸出是否引用它。</p>
<p>系統訊息也常放角色與格式要求。讀一份聊天結果時，可以把輸入分成三個來源：應用程式加的系統內容、使用者這次輸入的內容，以及程式保留的先前對話。這樣就能追到一個日期、名字或訂單編號是哪一段提供的。</p>
<h3>2023 年的課程助教：先放入兩份作業文件</h3>
<p>2023 年 11 月 10 日的講座示範把 GPTs 設成線代助教。老師先問作業內容，再展示設定頁：Knowledge 區放著 <code>LA_2023_HW1.pdf</code> 與 <code>LA_2023_HW2.pdf</code>。這個例子把上面的「提供當次需要的資訊」變得很具體：要回答課程自己的繳交時間，先把那份作業資料放進問答流程。</p>
<figure><a href="assets/frames/llm-overview2023/wG8-IUtqu-s/t600000.png"><img src="assets/frames/llm-overview2023/wG8-IUtqu-s/t600000.png" width="1200" height="720" alt="2023 年 GPTs 設定畫面的 Knowledge 區列出 LA_2023_HW1.pdf 與 LA_2023_HW2.pdf，右側是線代助教預覽。" loading="lazy" decoding="async"></a><figcaption>先看資訊從哪裡進來：Knowledge 區已放入當年的 HW1、HW2 文件。接著的問答就在這份課程資料上進行。 <a href="https://www.youtube.com/watch?v=wG8-IUtqu-s&amp;t=600s">2023 原片 10:00</a>。</figcaption></figure>
<p>接著問「作業二甚麼時候要繳交」，預覽回覆列出 2023 年 11 月 3 日晚上 11:59（GMT+8）。畫面中的問句沒有帶日期，左側已上傳的作業文件提供了這次問答可使用的課程資料。對自己的課程做同類整理時，可以把文件版本、作業名稱與回答中的日期放在一起對讀。</p>
<figure><a href="assets/frames/llm-overview2023/wG8-IUtqu-s/t636000.png"><img src="assets/frames/llm-overview2023/wG8-IUtqu-s/t636000.png" width="1200" height="720" alt="預覽對話詢問作業二的繳交時間，回覆顯示 2023 年 11 月 3 日晚上 11:59（GMT+8）。" loading="lazy" decoding="async"></a><figcaption>同一個助教接著回答作業二的截止時間。這張保存的是 2023 年課堂示範；11 月 3 日屬於畫面中的那份作業。 <a href="https://www.youtube.com/watch?v=wG8-IUtqu-s&amp;t=636s">2023 原片 10:36</a>。</figcaption></figure>
<p>若想追資料怎麼接到後續生成，可接<a href="#/lesson/tool-use-webgpt-toolformer-2023?section=inference-handoff">工具結果回到文字中的交接點</a>。這裡保留的是當年課堂的實際介面與問答，作業日期也屬於 2023 年那份文件。</p>

## 同一句話，網頁版與 API 為什麼答得不同？


<p>直播有人問：直接在聊天網站上提問，和自己寫程式呼叫 API，為什麼可能得到不同回答？老師指出一個很容易漏看的輸入：<strong>應用程式加上的 system prompt</strong>。畫面上那句問題，是整份請求的一部分；平台還可能放入角色、格式要求、日期，以及它保存的對話。</p>
<figure><a href="assets/frames/intro-course2025-KdWbpl9-66k/frame-009250.webp"><img src="assets/frames/intro-course2025-KdWbpl9-66k/frame-009250.webp" alt="第一講直播討論區提問：在聊天平台上使用與透過 API 使用，為何會產生差異" width="1280" height="720" loading="lazy"></a><figcaption>老師在等待程式生成時，回答平台與 API 的差別；回答重點是兩邊送入模型的 system prompt 可能不同。<a href="https://www.youtube.com/watch?v=KdWbpl9-66k&amp;t=9250s">直播 2:34:10</a>。</figcaption></figure>
<p>自己呼叫 API 時，可以明確指定自己傳入的 system 訊息。例如把同一個使用者問題「請介紹你自己」，分別接在「你是協助初學者的程式助教」與「你是只用一句話回答的旅遊助手」之後，模型接下去的內容就有理由改變。若要比較兩次生成，把模型版本、system、user、對話歷史與抽樣設定一起記下來，才找得到是哪個條件造成差異。</p>
<p>這也連到休息時間的另一個問題：「聊得越久，模型好像越懂我？」老師的回答沿著同一條因果往回找：<strong>這次輸入是否帶入了之前談過的資訊？</strong>本篇的訂單編號實驗就是可直接觀察的例子：先把 731 放進歷史，再問編號，模型就能從新增的上下文接出答案。這段推論過程維持同一份模型參數；若要讓訓練資料改變參數，則會進入前面介紹的損失與梯度更新流程。<a href="https://www.youtube.com/watch?v=KdWbpl9-66k&amp;t=5364s">直播 1:29:24</a>。</p>

## 一個像網址的字串，是怎麼被接出來的？


<p>原課曾在關閉搜尋的 ChatGPT 4o 示範中，詢問「臺灣大專院校人工智慧學程聯盟」114 學年度上學期的課程與官網。模型接出 <code>https://ai-college.org/</code>，講者在當時的畫面直接標示這個網址不存在。</p>
<figure><a href="assets/frames/morning-genaiprinciples2026/frame-001315.webp"><img src="assets/frames/morning-genaiprinciples2026/frame-001315.webp" alt="課堂範例產生ai-college.org網址，投影片標示當時該網址不存在" width="1280" height="720" loading="lazy"></a><figcaption>這是課堂保存的 2025 年示範。問題要求一個官網，生成結果在語句與網址外形上都很完整，講者核對後指出網址有誤。 <a href="https://www.youtube.com/watch?v=TigfpYPJk1s&amp;t=1315s">原片 21:55</a>。</figcaption></figure>
<p>依照前面的流程，模型是在目前文字後面繼續選 token；當要求「官網網址」時，接出帶有 <code>https://</code> 的字串很符合格式。要讓回答能指向可查證的頁面，程式可以先搜尋、讀取候選官方頁，再把找到的網址與原文放進輸入；評估時檢查頁面是否存在、是否屬於題目指定的機構，以及頁面是否真的有這項資訊。</p>
<p>這個例子也給了後面實驗一個觀察角度：模型自稱某個名字、補出職業背景或回答日期時，逐項找出輸入裡有沒有提供對應資訊。遇到新添的敘述，就回到它的來源核對。</p>

## 把文字換成像素或聲音，也能沿著序列繼續生成


<p>文字可以排成一列，影像可以按固定順序掃過像素，聲音則原本就沿時間排列。當資料有了順序，下一步要產生的單位也就明確了：下一個 token、下一個像素，或下一個波形取樣值。</p>
<figure><a href="assets/frames/morning-genaiprinciples2026/frame-001742.webp"><img src="assets/frames/morning-genaiprinciples2026/frame-001742.webp" alt="文字序列之外，影像逐像素展開，聲音沿波形時間展開" width="1280" height="720" loading="lazy"></a><figcaption>看圖像中的像素掃描方向與聲音下方的取樣點。兩者都把整份輸出拆成有先後順序的小單位。 <a href="https://www.youtube.com/watch?v=TigfpYPJk1s&amp;t=1742s">原片 29:02</a>。</figcaption></figure>
<p>原課接著展示影像補完：給上半部或局部像素，模型繼續補後面的內容；也展示 WaveNet 沿波形產生聲音的示意。模型每一步的輸出範圍隨資料表示而變：文字看詞表，量化的像素或波形則看可選的數值。</p>
<figure><a href="assets/frames/morning-genaiprinciples2026/frame-001778.webp"><img src="assets/frames/morning-genaiprinciples2026/frame-001778.webp" alt="2016課程的寶可夢補圖範例，以及Image GPT影像範例" width="1280" height="720" loading="lazy"></a><figcaption>左邊分別保留不同程度的像素作條件，再生成其餘部分；右邊是原課引用的 Image GPT 圖例。先固定已知內容與生成順序，就能把「補完」寫成逐步條件生成。 <a href="https://www.youtube.com/watch?v=TigfpYPJk1s&amp;t=1778s">原片 29:38</a>。</figcaption></figure>
<p>這個想法的第一個成本是步數。下面沿用課堂「每個像素一步、每個波形取樣一步」的計數，先看序列會有多長。</p>

## 從一百多萬個步驟，換成幾千個較大的單位


<div class="table-scroll"><table><thead><tr><th>資料與計數條件</th><th>逐個原始單位生成</th><th>改用課堂示意的壓縮單位</th></tr></thead><tbody><tr><td>1024 × 1024 圖，每像素一步</td><td>1024 × 1024 = 1,048,576 步</td><td>每 16 × 16 像素對應一個單位：64 × 64 = 4,096 個</td></tr><tr><td>60 秒聲音，每秒 22,000 個取樣</td><td>60 × 22,000 = 1,320,000 步</td><td>每 0.02 秒一個單位：60 ÷ 0.02 = 3,000 個</td></tr></tbody></table></div>
<figure><a href="assets/frames/morning-genaiprinciples2026/frame-001888.webp"><img src="assets/frames/morning-genaiprinciples2026/frame-001888.webp" alt="逐像素與逐取樣生成的序列很長" width="1280" height="720" loading="lazy"></a><figcaption>先數輸出單位：圖像有一百多萬像素，一分鐘聲音也有一百多萬取樣點。生成順序相同時，單位越細，接續步數越多。 <a href="https://www.youtube.com/watch?v=TigfpYPJk1s&amp;t=1888s">原片 31:28</a>。</figcaption></figure>
<p>課堂接著在原始資料和生成模型之間加入一組 <strong>encoder／decoder</strong>。Encoder 把圖或聲音轉成較短的表示；生成模型接續這些表示；decoder 再把生成結果還原成圖或聲音。</p>
<figure><a href="assets/frames/morning-genaiprinciples2026/frame-001970.webp"><img src="assets/frames/morning-genaiprinciples2026/frame-001970.webp" alt="圖像與聲音先經encoder變成較短的單位，再經decoder還原" width="1280" height="720" loading="lazy"></a><figcaption>這張完整流程圖已包含兩側的 encoder 與 decoder。16×16 像素和 0.02 秒是課堂用來說明單位大小的例子；圖中的草地、眼睛與聲音符號是示意。 <a href="https://www.youtube.com/watch?v=TigfpYPJk1s&amp;t=1970s">原片 32:50</a>。</figcaption></figure>
<p>上表的 3,000 是聲音的<strong>時間格數</strong>，並採每格一個單位來計數。若一個實際 codec 每個時間格輸出 8 個碼，總碼數就是 \(3,000\times8=24,000\)。影像的 4,096 個單位也要再看表示法：它們可能是離散碼本索引，或連續向量。</p>
<p>接下來若要自己把圖像壓成 token、學碼本並還原影像，可以讀 <a href="#/lesson/visual-tokenization">視覺 token 與重建</a>；想追多個聲音碼如何表達同一小段聲音，可以讀 <a href="#/lesson/speech-generation">語音生成</a>。</p>

## 前文放圖像或聲音時，接龍的條件也跟著變


<p>一張輸入照片，加上「改成某種風格」的文字，可以共同成為生成新圖像的條件。原課把輸入圖像先編碼，再讓模型產生輸出圖像的表示，最後用 decoder 還原新圖。</p>
<figure><a href="assets/frames/morning-genaiprinciples2026/frame-002024.webp"><img src="assets/frames/morning-genaiprinciples2026/frame-002024.webp" alt="圖像表示與文字指令共同作為輸入，模型生成另一張圖的表示" width="1280" height="720" loading="lazy"></a><figcaption>沿箭頭讀：輸入圖像經 encoder 變成模型可處理的表示；文字指定希望的變化；生成的新表示再經 decoder 還原影像。 <a href="https://www.youtube.com/watch?v=TigfpYPJk1s&amp;t=2024s">原片 33:44</a>。</figcaption></figure>
<p>聲音對話也可以用相似的結構：先把輸入聲音編碼，模型接續回應的聲音單位，再解碼為波形。若任務需要文字轉錄，文字序列也可以成為中間或輸出表示，資料流由任務設計決定。</p>
<figure><a href="assets/frames/morning-genaiprinciples2026/frame-002050.webp"><img src="assets/frames/morning-genaiprinciples2026/frame-002050.webp" alt="輸入聲音經編碼後成為條件，輸出聲音經解碼回波形" width="1280" height="720" loading="lazy"></a><figcaption>圖中前後兩組聲音符號分別屬於輸入與輸出。讀圖時，先分清已知條件和待生成的部分，再追各自經過哪個編碼器或解碼器。 <a href="https://www.youtube.com/watch?v=TigfpYPJk1s&amp;t=2050s">原片 34:10</a>。</figcaption></figure>
<p>token 的單位因表示法而變。課堂還把字母、詞、圖像、聲音與蛋白質序列放在一起：共同的起點是先決定資料怎麼表示、順序怎麼排，以及下一步可以選哪些單位。</p>
<figure><a href="assets/frames/morning-genaiprinciples2026/frame-002246.webp"><img src="assets/frames/morning-genaiprinciples2026/frame-002246.webp" alt="文字、圖像、聲音與蛋白質都可用不同單位表示序列" width="1280" height="720" loading="lazy"></a><figcaption>這張原片比下載版投影片多呈現蛋白質例子。每一列的單位定義不同，模型看到的序列長度與輸出空間也隨之改變。 <a href="https://www.youtube.com/watch?v=TigfpYPJk1s&amp;t=2246s">原片 37:26</a>。</figcaption></figure>

## 一個很大的輸出問題，拆成一串有條件的小選擇


<p>假設要輸出一段有 \(L\) 個單位的內容。一次猜中整個序列很複雜；自迴歸做法先固定順序，讓第 1 步看輸入、第 2 步再多看第一個輸出，依此繼續：</p>
<p>\[\begin{aligned}
P(y_{1:L}\mid x)&=\prod_{t=1}^{L}p_t,\\
p_t&=P(y_t\mid x,y_{&lt;t}).
\end{aligned}\]</p>
<figure><a href="assets/frames/morning-genaiprinciples2026/frame-002440.webp"><img src="assets/frames/morning-genaiprinciples2026/frame-002440.webp" alt="生成整段結構化輸出，被拆成依序產生y1到後續單位" width="1280" height="720" loading="lazy"></a><figcaption>圖中的每一個輸出都加回後續計算的條件。前面選了不同內容，後面的機率分布就會跟著改變。 <a href="https://www.youtube.com/watch?v=TigfpYPJk1s&amp;t=2440s">原片 40:40</a>。</figcaption></figure>
<p>這裡的 \(y_{&lt;t}\) 代表前面已生成的 \(t-1\) 個單位。對離散 token 模型而言，每一步輸出的是有限詞表上的分布，和「從固定類別選一個」的分類問題相通。只是這裡會重複執行，而且輸入會隨已生成內容增長。</p>
<figure><a href="assets/frames/morning-genaiprinciples2026/frame-002495.webp"><img src="assets/frames/morning-genaiprinciples2026/frame-002495.webp" alt="固定每步的候選集合後，生成可寫成逐步分類" width="1280" height="720" loading="lazy"></a><figcaption>原課把大範圍的生成問題，收斂到每一步如何選下一個類別。模型的架構負責算分數；外層生成流程負責接回輸出與決定何時停。 <a href="https://www.youtube.com/watch?v=TigfpYPJk1s&amp;t=2495s">原片 41:35</a>。</figcaption></figure>
<p>本篇後半就把這兩部分拆開實作。架構本身可以接著讀 <a href="#/lesson/transformer-generation">Transformer 如何產生下一個 token</a>。影像的生成順序與平行策略則在 <a href="#/lesson/autoregressive-image-generation">影像自迴歸生成</a> 接續；原課提到的擴散路線，可接 <a href="#/lesson/diffusion-objective">擴散模型的訓練目標</a>。</p>
<h3>每一步只有固定選項，整篇可以有多少種組合？</h3>
<figure><a href="assets/frames/genai-introduction2024/JGtqpQXfJis/t282000.webp"><img src="assets/frames/genai-introduction2024/JGtqpQXfJis/t282000.webp" width="1278" height="720" loading="lazy" alt="每個位置有一千種選擇，一百字序列的組合數為一千的一百次方，也就是十的三百次方"></a><figcaption>固定 100 個位置、每個位置可選 1,000 個字，得到 10³⁰⁰ 種字串。這是極大的有限集合；數量把所有排列都算進去，語意與題目要求還要用來挑選合適的輸出。 <a href="https://www.youtube.com/watch?v=JGtqpQXfJis&amp;t=282s">原片 4:42</a></figcaption></figure>
<p>沿原片的簡化設定，長度固定為 100，每個位置可選 1,000 個字。第一格有 1,000 種，前兩格有 \(1{,}000\times1{,}000\) 種；一路乘到第 100 格：</p>
<p>\[1{,}000^{100}=(10^3)^{100}=10^{300}.\]</p>
<p>這是有限的字串集合，規模已經大到很難逐一列舉。公式把每一種排列都算進去；要寫成一篇有意思、符合題目的文章，模型還得依前文調整後面選項的機率。於是，每一步從固定詞表選一個 token，累積起來就能組出大量不同的序列。本篇前面的 <a href="#/lesson/genai-principles-2025?section=append-and-stop">接回輸入與停止</a>，以及後面的 <a href="#/lesson/genai-principles-2025?section=token-ids">實際詞表與 token ID</a>，正好把這個過程接起來。</p>

## 接下來用哪個模型，哪些結果可以直接重跑？


<p>原課實作載入 <code>meta-llama/Llama-3.2-3B-Instruct</code>，最後再示範更換模型。Hugging Face 上的一個模型資料夾通常包含權重、模型設定、tokenizer 以及特殊 token／聊天模板設定；程式要把相配的部分一起載入。</p>
<figure><a href="assets/frames/morning-genaiprinciples2026/frame-002633.webp"><img src="assets/frames/morning-genaiprinciples2026/frame-002633.webp" alt="課堂列出Gemma、Llama與Mistral等可載入模型家族" width="1280" height="720" loading="lazy"></a><figcaption>這段把使用模型服務，轉成自己載入模型與 tokenizer 的程式流程。後面的實驗直接印出輸入、分數與輸出 ID。 <a href="https://www.youtube.com/watch?v=TigfpYPJk1s&amp;t=2633s">原片 43:53</a>。</figcaption></figure>
<p>本篇在專案現有 CPU 環境，實際跑了 <code>HuggingFaceTB/SmolLM2-135M</code> 與 <code>HuggingFaceTB/SmolLM2-135M-Instruct</code>。兩者各有 <strong>134,515,008 個參數</strong>，tokenizer 與模型詞表大小實測皆為 <strong>49,152</strong>。Base 是預訓練版；Instruct 是再用示範與偏好資料調整、用於指令與聊天的版本。模型卡說明這個系列以英文為主，因此主要問答使用英文；中文部分用來直接觀察分詞和二進位前綴的結果。</p>
<div class="table-scroll"><table><thead><tr><th>本次執行項目</th><th>實際設定</th></tr></thead><tbody><tr><td>環境</td><td>PyTorch 2.15.0+cpu、Transformers 4.57.3、tokenizers 0.22.2</td></tr><tr><td>推論</td><td>CPU、float32、2 threads；模型 eval 模式</td></tr><tr><td>生成範例</td><td>固定權重做推論；主要案例 greedy，另外保存三組 top-k 抽樣</td></tr><tr><td>時間</td><td>58.95 秒，包含兩個模型依序載入及全部推論；計時結束後另算四 logits 例子</td></tr><tr><td>本機輸出</td><td>results.json、greedy-trace.json、sampled-traces.json、mechanics.json</td></tr></tbody></table></div>
<p>先載入 Instruct 版，就能沿著後面幾節逐步操作。路徑從專案根目錄起算：</p>
<pre tabindex="0" role="region" aria-label="接下來用哪個模型，哪些結果可以直接重跑？"><code>import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

model_dir = (
    "sources/models/"
    "morning-genaiprinciples2026-smollm2-135m-instruct"
)
tokenizer = AutoTokenizer.from_pretrained(
    model_dir, local_files_only=True
)
model = AutoModelForCausalLM.from_pretrained(
    model_dir, local_files_only=True, dtype=torch.float32
).eval()</code></pre>
<p>這些本機數字對應的是 SmolLM2。本篇引用原片 Llama 畫面時，會就近標出模型與提示；實際來源與載入方式可對照 <a href="https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct">SmolLM2 官方模型卡</a>。</p>

## 同一個英文詞，前面的空白也可能改變 token ID

<p>Tokenizer 把文字轉成整數 ID。ID 是詞表內的索引，大小不表示語意強弱；也要和模型使用的詞表一起解讀。原課用 Llama tokenizer 展示：「大家好」切成兩個 ID，而 <code>hi</code>、<code>Hi</code>、<code>HI</code> 各有不同 ID。</p>
<figure><a href="assets/frames/morning-genaiprinciples2026/frame-003860.webp"><img src="assets/frames/morning-genaiprinciples2026/frame-003860.webp" alt="Llama tokenizer示範大家好，以及hi、Hi、HI的不同ID" width="1280" height="720" loading="lazy"></a><figcaption>這是原課的 Llama 結果；「大家好」為 [109429, 53901]。換成另一套 tokenizer，切法與編號都可能改變。 <a href="https://www.youtube.com/watch?v=TigfpYPJk1s&amp;t=3860s">原片 64:20</a>。</figcaption></figure>
<p>本篇 SmolLM2 的實際輸出如下。表格中的 <code>␠</code> 用來把空白顯示出來，程式裡仍是普通空白：</p>
<div class="table-scroll"><table><thead><tr><th>文字</th><th>SmolLM2 ID</th><th>逐個解碼的片段</th></tr></thead><tbody><tr><td>hi</td><td>[6004]</td><td>hi</td></tr><tr><td>Hi</td><td>[26843]</td><td>Hi</td></tr><tr><td>HI</td><td>[29724]</td><td>HI</td></tr><tr><td>good morning</td><td>[12018, 5738]</td><td>good／␠morning</td></tr><tr><td>i am good</td><td>[89, 744, 1123]</td><td>i／␠am／␠good</td></tr><tr><td>i amgood</td><td>[89, 744, 12018]</td><td>i／␠am／good</td></tr></tbody></table></div>
<figure><a href="assets/frames/morning-genaiprinciples2026/frame-003918.webp"><img src="assets/frames/morning-genaiprinciples2026/frame-003918.webp" alt="原課在good前加減空白，觀察詞片段與ID的改變" width="1280" height="720" loading="lazy"></a><figcaption>good 和前面有空白的 good，可以各自佔用詞表位置。注意模型吃進去的實際字元，包括大小寫、空白與換行。 <a href="https://www.youtube.com/watch?v=TigfpYPJk1s&amp;t=3918s">原片 65:18</a>。</figcaption></figure>
<pre tabindex="0" role="region" aria-label="同一個英文詞，前面的空白也可能改變 token ID"><code>text = "i am good"
ids = tokenizer.encode(text, add_special_tokens=False)
print(ids)
print([tokenizer.decode([i]) for i in ids])
print(tokenizer.decode(ids))</code></pre>
<p>原片還找到 Llama 的 ID 58040，解碼後是 128 個空白（<a href="https://www.youtube.com/watch?v=TigfpYPJk1s&amp;t=3675s">原片 1:01:15</a>）。這也說明 token 可以把一長段重複字元包成一個單位。下載版 notebook 的排序格目前用 <code>reverse=False</code>，會把短片段排前面；要依原片查看最長片段，該格排序要用 <code>reverse=True</code>。</p>
<p>原課印出的 Llama <code>tokenizer.vocab_size</code> 為 128,000，畫面也用到 ID 128000 等特殊 token。實作時可以一起印 <code>tokenizer.vocab_size</code>、<code>len(tokenizer)</code> 與 <code>model.config.vocab_size</code>，直接看基礎詞表、加入特殊 token 後的數量，以及模型輸出維度。這次 SmolLM2 三者都是 49,152。</p>

## 整個詞沒在詞表裡，tokenizer 怎麼收進來？

<p>直播有人問：模型沒學過某個罕見語言，tokenizer 怎麼先把那些文字送進去？可以從更小的單位開始。把字串寫成 UTF-8 bytes，再由 tokenizer 把常用片段合併成 tokens；一個完整的詞可以分成好幾個已有的片段。採用完整 byte 基底的詞表，最細可以回到 256 種 byte 值。</p>
<figure><a href="assets/frames/jCxb9aezG-M/frame-013290.webp"><img src="assets/frames/jCxb9aezG-M/frame-013290.webp" width="1280" height="720" loading="lazy" alt="課堂問答：罕見語言的字詞不在詞表中時，如何形成可輸入模型的tokens"></a><figcaption>這個問題接回前面把文法書與字典放進上下文的例子。先把文字編成模型能接收的 ID，模型再讀上下文中的規則與範例。<a href="https://www.youtube.com/watch?v=jCxb9aezG-M&amp;t=13241s">直播 3:40:41</a>。</figcaption></figure>
<p>直接用本篇已保存的 SmolLM2-135M tokenizer 跑四個字串。它的前處理與解碼使用 ByteLevel，詞表有 49,152 個項目。下面是實際輸出：</p>
<div class="table-scroll"><table><thead><tr><th>輸入</th><th>Token IDs</th><th>完整解碼</th></tr></thead><tbody>
<tr><td>你</td><td>[18645, 250]</td><td>你</td></tr>
<tr><td>龘</td><td>[180, 139, 242]</td><td>龘</td></tr>
<tr><td>Kalamang</td><td>[59, 20462, 604]</td><td>Kalamang</td></tr>
<tr><td>Qazmiv</td><td>[65, 1437, 93, 380]</td><td>Qazmiv</td></tr>
</tbody></table></div>
<p><code>Qazmiv</code> 是這裡自訂的字串；這次被切為 <code>Q／az／m／iv</code>。<code>Kalamang</code> 則切成 <code>K／alam／ang</code>。這些切法與編號來自上面指定的 tokenizer，換一套詞表就按它的實際輸出重新讀。</p>
<p>中文例子更能看出 byte 的作用。「你」是一個字元，UTF-8 表示是三個 bytes：十六進位的 <code>E4 BD A0</code>，也就是十進位的 <code>228, 189, 160</code>。這套 tokenizer 把它放進兩個 tokens：第一個涵蓋前兩個 bytes，第二個涵蓋最後一個 byte。</p>
<pre tabindex="0" role="region" aria-label="整個詞沒在詞表裡，tokenizer 怎麼收進來？"><code>ids = tokenizer.encode("你", add_special_tokens=False)
# [18645, 250]

[tokenizer.decode([i]) for i in ids]
# ["�", "�"]

tokenizer.decode(ids)
# "你"</code></pre>
<p>每個片段各自解碼時，UTF-8 字元還沒湊齊，所以畫面會出現替代字元 <code>�</code>。把整串 ID 一起交給 decoder，三個 bytes 接回來，原字就完整出現。讀模型逐步產生的 token 時，這個現象很實用：若當下只拿到半個字元，等後續片段接上，再看累積的完整解碼。</p>
<p>接著才進入翻譯那一段：模型讀取文法書、字典、雙語範例與待翻句子，再預測回答。想比較它從上下文學到了多少，可以準備文法書例句以外的新句子，對照有無這些資料時的翻譯結果。想追 tokenizer，則沿<a href="experiments/live2_embedding_and_bytes.py">同一支程式</a>查看 UTF-8 bytes、詞表片段、ID 與完整解碼。</p>
<p><a href="sources/notes/live2-embedding-and-bytes-results.json">完整結果檔</a>也列出每個字串的字元數、byte 數與 token 數。「你」在這三欄分別是 <strong>1、3、2</strong>。</p>

## 中文和 emoji 的片段：整串解碼，才接得回原字

<p>剛才逐個解碼英文片段很直觀，換成中文或 emoji，會遇到更細的單位。本機 tokenizer 把「大家好」編成 5 個 ID；其中某些 ID 只裝了一部分位元組。單獨解碼時，這部分尚未形成完整字元，會顯示替代字元 <code>�</code>。</p>
<div class="table-scroll"><table><thead><tr><th>原文字</th><th>實際 ID</th><th>逐 token 解碼後直接相接</th><th>一次解碼完整 ID</th></tr></thead><tbody><tr><td>大家好</td><td>[41479, 18310, 131, 48392, 138]</td><td>大����</td><td>大家好</td></tr><tr><td>🙂</td><td>[10813, 38887]</td><td>���</td><td>🙂</td></tr></tbody></table></div>
<p>兩種操作的差別很具體：</p>
<pre tabindex="0" role="region" aria-label="中文和 emoji 的片段：整串解碼，才接得回原字"><code>ids = tokenizer.encode("大家好", add_special_tokens=False)

# 一次解碼完整序列：大家好
print(tokenizer.decode(ids))

# 逐片段解碼，缺少完整字元的部分會變成 �
pieces = [tokenizer.decode([i]) for i in ids]
broken_text = "".join(pieces)
print(broken_text)
print(tokenizer.encode(broken_text, add_special_tokens=False))
# [41479, 24211, 24211, 24211, 24211]</code></pre>
<p>原始的後四個 ID 已變成四個替代字元的 ID 24211。因此本篇手寫生成迴圈<strong>把選到的整數 ID 直接附加到 ID 序列</strong>，在顯示結果時才解碼完整序列。原 notebook 的早期教學迴圈把單個 token 解成文字，再拼接文字重新編碼；改用 ID 接續，可以保留這裡實際遇到的字元片段。</p>
<p>要查 token 的內部詞表拼法，可用 <code>tokenizer.convert_ids_to_tokens(ids)</code>；要顯示人讀的完整文字，則用 <code>tokenizer.decode(ids)</code>。本次的原始 ID、內部拼法、分開解碼、合併解碼與重新編碼結果都保存在 <code>results.json</code> 的 <code>tokenization</code>。</p>

## 模型回傳一大張分數表，要取哪一列？


<p>先送入最短的算式前綴 <code>1+1=</code>。本機 SmolLM2 tokenizer 把它編成 <code>[33, 27, 33, 45]</code>，所以這批輸入只有 1 個序列、4 個位置。</p>
<pre tabindex="0" role="region" aria-label="模型回傳一大張分數表，要取哪一列？"><code>ids = tokenizer(
    "1+1=", add_special_tokens=False, return_tensors="pt"
).input_ids
with torch.inference_mode():
    logits = model(input_ids=ids, use_cache=False).logits

print(ids.tolist())   # [[33, 27, 33, 45]]
print(logits.shape)   # [1, 4, 49152]
next_logits = logits[0, -1]   # [49152]
probabilities = torch.softmax(next_logits.float(), dim=-1)
values, indices = torch.topk(probabilities, k=5)
for token_id, probability in zip(indices.tolist(), values.tolist()):
    print(token_id, repr(tokenizer.decode([token_id])), probability)</code></pre>
<p><strong>logit</strong> 是 softmax 前的分數。輸出形狀 <code>[1, 4, 49152]</code> 依序表示批次大小、輸入位置數、詞表大小。每個位置都有一列「在這個位置後面接什麼」的分數；現在要接在整個 <code>1+1=</code> 後面，所以取最後一列 <code>[0, -1]</code>。</p>
<div class="table-scroll"><table><thead><tr><th>SmolLM2-135M-Instruct 的候選</th><th>原始機率</th><th>換成百分比</th></tr></thead><tbody><tr><td>1</td><td>0.196490</td><td>19.6490%</td></tr><tr><td>2</td><td>0.145057</td><td>14.5057%</td></tr><tr><td>3</td><td>0.083648</td><td>8.3648%</td></tr><tr><td>0</td><td>0.073460</td><td>7.3460%</td></tr><tr><td>4</td><td>0.070272</td><td>7.0272%</td></tr></tbody></table></div>
<p>這次使用的是 <strong>Instruct 模型的裸文字前綴</strong>，沒有聊天模板。這一列分布把 1 排第一；後面會用官方模板，逐步追蹤巴黎問答。保留輸入格式，才能重現同一列數字。</p>
<figure><a href="assets/frames/morning-genaiprinciples2026/frame-004255.webp"><img src="assets/frames/morning-genaiprinciples2026/frame-004255.webp" alt="原片Llama對1加1前綴的分布，把2排第一" width="1280" height="720" loading="lazy"></a><figcaption>原課使用 Llama-3.2-3B-Instruct；畫面中的 2 為 0.6574，3 為 0.1224。這份結果與本機 SmolLM2 的模型、tokenizer 均不同，各自保留實際輸入與機率。 <a href="https://www.youtube.com/watch?v=TigfpYPJk1s&amp;t=4255s">原片 70:55</a>。</figcaption></figure>

## 「10」是一個 token，還是兩個？機率算法跟著改

<p>原課在前綴加入「在二進位中」，Llama 的最高機率候選變成 <code>10</code>。直接看原始畫面，ID 605 的 <code>10</code> 機率是 0.7012，ID 17 的 <code>2</code> 是 0.1341：</p>
<figure><a href="assets/frames/morning-genaiprinciples2026/frame-004306.webp"><img src="assets/frames/morning-genaiprinciples2026/frame-004306.webp" alt="二進位前綴下，Llama給10的機率0.7012，給2的機率0.1341" width="1280" height="720" loading="lazy"></a><figcaption>把小數乘 100：10 為 70.12%，2 為 13.41%。這裡依畫面上的數值換算；講解口述把後者說成 0.13%，和這一列數字有出入。 <a href="https://www.youtube.com/watch?v=TigfpYPJk1s&amp;t=4306s">原片 71:46</a>。</figcaption></figure>
<p>本機 SmolLM2 把字串 <code>10</code> 切成 <strong>[33, 32]</strong>，也就是先 <code>1</code>、再 <code>0</code>。要評分這條數字路徑，就先查接 1 的機率，把 1 的 ID 接進前文，再查接 0 的機率。</p>
<p>例如 Instruct 版收到英文裸前綴 <code>In binary, 1+1=</code> 時：</p>
<p>\[\begin{aligned}
P(\texttt{10}\mid x)
&=P(\texttt{1}\mid x)\,P(\texttt{0}\mid x,\texttt{1})\\
&\approx0.0183201\times0.2887014\\
&\approx0.00528905.
\end{aligned}\]</p>
<p>第二步是<strong>指定候選前綴 1 後的評分</strong>。程式把候選 ID 接回輸入，再讀模型對下一個候選 ID 的機率；這個計算用來評估指定路徑。若要評估含結束符號的整個回答，接下來再乘上該結束步的條件機率。</p>
<div class="table-scroll"><table><thead><tr><th>本機模型／裸前綴</th><th>下一個 token 的第一名</th><th>數字 2 的路徑機率</th><th>數字 10 的路徑機率</th></tr></thead><tbody><tr><td>Instruct／In binary, 1+1=</td><td>2：0.836135</td><td>0.836135</td><td>0.00528905</td></tr><tr><td>Instruct／在二進位中，1+1=</td><td>2：0.916287</td><td>0.916287</td><td>0.000486645</td></tr><tr><td>Base／In binary, 1+1=</td><td>0：0.490520</td><td>0.336289</td><td>0.00998660</td></tr></tbody></table></div>
<p>本機 Instruct 對中文二進位前綴，給錯誤的 2 約 91.63% 機率；base 在英文前綴則把 0 排第一。這份小實驗讓我們看到具體條件下的錯誤：哪個模型、哪種語言、是否使用模板，都已寫在表中。要判斷這道題是否答對，直接拿二進位的 \(1+1=10\) 核對；機率表則用來追模型實際偏向哪條生成路徑。</p>
<p>完整結果在 <a href="experiments/output/morning-genaiprinciples2026/results.json">results.json</a> 的 <code>distributions</code>：每筆保留前綴 ID、分數形狀、前十候選，以及兩個指定數字的逐步條件機率。</p>

## 把真正的八步攤開：The → capital → … → 結束

<p>現在用 SmolLM2-135M-Instruct 的官方聊天模板提問：</p>
<pre tabindex="0" role="region" aria-label="把真正的八步攤開：The → capital → … → 結束"><code>What is the capital of France? Answer in one sentence.</code></pre>
<p>模板展開後共有 42 個輸入 token，包含預設系統身分、使用者訊息與 assistant 開頭。逐步選最高機率候選，實際得到下面八步；<code>␠</code> 表示片段前的空白。</p>
<div class="table-scroll"><table><thead><tr><th>步驟</th><th>這步看見的 token 數</th><th>選到的 ID</th><th>解碼片段</th><th>原始模型機率</th></tr></thead><tbody><tr><td>1</td><td>42</td><td>504</td><td>The</td><td>0.707527</td></tr><tr><td>2</td><td>43</td><td>3575</td><td>␠capital</td><td>0.994691</td></tr><tr><td>3</td><td>44</td><td>282</td><td>␠of</td><td>0.987200</td></tr><tr><td>4</td><td>45</td><td>4649</td><td>␠France</td><td>0.998634</td></tr><tr><td>5</td><td>46</td><td>314</td><td>␠is</td><td>0.988918</td></tr><tr><td>6</td><td>47</td><td>7042</td><td>␠Paris</td><td>0.993109</td></tr><tr><td>7</td><td>48</td><td>30</td><td>.</td><td>0.749550</td></tr><tr><td>8</td><td>49</td><td>2</td><td>&lt;|im_end|&gt;</td><td>0.939249</td></tr></tbody></table></div>
<p>第一步選到 ID 504，序列長度從 42 變成 43；第二步看見前文加上 <code>The</code>，選到 <code> capital</code>。直到第八步選到 ID 2，這次回答結束。把整串新增 ID 一起解碼並略去特殊 token，得到：</p>
<pre><code>The capital of France is Paris.</code></pre>
<p>手寫版本最重要的部分只有幾行：</p>
<pre tabindex="0" role="region" aria-label="把真正的八步攤開：The → capital → … → 結束"><code>messages = [{
    "role": "user",
    "content": "What is the capital of France? Answer in one sentence."
}]
ids = tokenizer.apply_chat_template(
    messages, add_generation_prompt=True, return_tensors="pt"
)
input_length = ids.shape[1]
for _ in range(24):
    with torch.inference_mode():
        next_logits = model(input_ids=ids, use_cache=False).logits[0, -1]
    next_id = torch.argmax(next_logits).reshape(1, 1)
    ids = torch.cat([ids, next_id], dim=1)
    if next_id.item() == tokenizer.eos_token_id:
        break
print(tokenizer.decode(
    ids[0, input_length:], skip_special_tokens=True
))</code></pre>
<p>本篇的逐步紀錄每次都重新計算完整前文，並在內建 <code>generate</code> 對照中設定 <code>use_cache=False</code>。手寫迴圈與內建生成的八個新增 ID <strong>完全相同</strong>，紀錄中的 <code>same_new_ids</code> 為 <code>true</code>。對照檔是 <a href="experiments/output/morning-genaiprinciples2026/greedy-trace.json">greedy-trace.json</a>。</p>
<figure><a href="assets/frames/morning-genaiprinciples2026/frame-004485.webp"><img src="assets/frames/morning-genaiprinciples2026/frame-004485.webp" alt="原片用迴圈逐次加入最高機率token，印出累積文字" width="1280" height="720" loading="lazy"></a><figcaption>原課把每一輪的新增內容印出來；本篇把相同的外層流程改成保留 ID，並額外保存每一步的前文長度與機率。 <a href="https://www.youtube.com/watch?v=TigfpYPJk1s&amp;t=4485s">原片 74:45</a>。</figcaption></figure>
<p>這種每步選最高分的規則叫 <strong>greedy decoding</strong>。表中的 0.707527 是模型給 The 的機率；在 greedy 規則下，當它排名第一，這一步就會確定選它。</p>

## 同一份前文抽三次：句點後面，還可能繼續說話

<p>Greedy 每一步選第一名。改成 <strong>top-k sampling</strong> 後，程式先保留機率最高的 \(k\) 個候選，把保留機率重新正規化到總和為 1，再依這個分布抽一個。這裡取 \(k=3\)，前文、模型與最多 24 個新 token 都固定，預先設定三個 seed：11011、11012、11013。</p>
<div class="table-scroll"><table><thead><tr><th>seed</th><th>新增 token 數</th><th>停止原因</th><th>實際輸出</th></tr></thead><tbody><tr><td>11011</td><td>24</td><td>達到長度上限</td><td>The capital of France is Paris. I'm here to help with your queries, and I'll provide accurate and helpful information</td></tr><tr><td>11012</td><td>24</td><td>達到長度上限</td><td>The capital of France is Paris, a city steeped in history and cultural significance that is home to iconic landmarks like the E</td></tr><tr><td>11013</td><td>8</td><td>選到結束 token</td><td>The capital of France is Paris.</td></tr></tbody></table></div>
<p>三次都先生成 <code>The capital of France is Paris</code>。第七步的分布中，句點是 0.749550，逗號是 0.239337，結束 token 是 0.007929。保留這三個後，逗號的抽樣機率約 0.240102；seed 11012 就在這裡選到逗號，繼續描述巴黎，最後停在尚未寫完的 <code>E</code>。</p>
<p>另外兩條路先選句點。第八步看到的前三名是：</p>
<div class="table-scroll"><table><thead><tr><th>候選</th><th>原始機率</th><th>保留前三名後的意義</th></tr></thead><tbody><tr><td>&lt;|im_end|&gt;</td><td>0.93924850</td><td>最有可能在這裡結束</td></tr><tr><td>␠It</td><td>0.01767220</td><td>可以開啟另一句</td></tr><tr><td>␠I</td><td>0.00605039</td><td>仍在前三名，抽中後會繼續自述</td></tr></tbody></table></div>
<p>seed 11011 在第八步抽中 <code> I</code>。它在重新正規化後的機率為：</p>
<p>\[\begin{aligned}
Z&=0.93924850+0.01767220\\
&\quad+0.00605039\\
&\approx0.96297109,\\
P_{\mathrm{sample}}(\texttt{ I})
&=\frac{0.00605039}{Z}\\
&\approx0.00628305.
\end{aligned}\]</p>
<p>所以這一次雖然結束符號機率很高，實際路徑仍接了 <code>I'm here...</code>；seed 11013 則抽到結束。三個既定 seed 的完整結果都在上表，逐步紀錄保存在 <a href="experiments/output/morning-genaiprinciples2026/sampled-traces.json">sampled-traces.json</a>。</p>
<figure><a href="assets/frames/morning-genaiprinciples2026/frame-004740.webp"><img src="assets/frames/morning-genaiprinciples2026/frame-004740.webp" alt="原片把下一步候選限制在top-k，再按機率抽樣" width="1280" height="720" loading="lazy"></a><figcaption>看程式的 top-k 參數與抽樣步驟。保留候選後，抽樣使用的是重新正規化的機率；本篇另存原始機率和實際抽樣機率，方便逐步對照。 <a href="https://www.youtube.com/watch?v=TigfpYPJk1s&amp;t=4740s">原片 79:00</a>。</figcaption></figure>

## 溫度改機率的集中程度，top-p 決定保留到哪裡

<p>再拿前面的四個分數 \(z=[2,1,0,-1]\) 手算。對正溫度 \(T\)，把分數除以 \(T\)，再做 softmax：</p>
<p>\[p_i(T)=\frac{\exp(z_i/T)}{\sum_j\exp(z_j/T)}.\]</p>
<p>\(T=0.5\) 放大分數差距，第一名的機率升到約 0.865；\(T=2\) 縮小差距，第一名降到約 0.455。候選排序在這個例子裡相同，抽到各候選的比例改變了。</p>
<p><strong>top-p（nucleus sampling）</strong>則先按機率排序，保留累積機率至少達到門檻的最小前綴集合，再對保留項目重新正規化。門檻設成 0.8：</p>
<div class="table-scroll"><table><thead><tr><th>溫度</th><th>套用溫度後，從大到小的機率</th><th>累積到至少 0.8，保留哪些</th></tr></thead><tbody><tr><td>0.5</td><td>0.865、0.117、0.016、0.002</td><td>A 一個就已超過門檻</td></tr><tr><td>1</td><td>0.644、0.237、0.087、0.032</td><td>A + B ≈ 0.881，保留兩個</td></tr><tr><td>2</td><td>0.455、0.276、0.167、0.102</td><td>A + B ≈ 0.731；再加 C ≈ 0.898，保留三個</td></tr></tbody></table></div>
<figure><a href="assets/diagrams/morning-genaiprinciples2026/temperature-nucleus.png"><img src="assets/diagrams/morning-genaiprinciples2026/temperature-nucleus.png" alt="三個溫度的原始分布與top-p保留後分布" width="1760" height="1840" loading="lazy"></a><figcaption>同一組自設分數的實際計算。灰色是溫度作用後的機率；綠色是再套用 top-p=0.8 並重新正規化後，抽樣真正使用的分布。</figcaption></figure>
<p>top-k 固定候選個數；top-p 的保留個數隨當下分布改變。例如上圖的 \(T=0.5\)，套用 top-p 後只剩 A，抽樣也會確定選 A。</p>
<p>若改用 top-k=3，在原本 \(T=1\) 的分布中，前三項總機率為 0.967941，重新正規化後是 <code>[0.665241, 0.244728, 0.090031]</code>。這和 top-p=0.8 保留兩項的結果可以直接比較。</p>
<p>在本篇核對的 <a href="https://huggingface.co/docs/transformers/v4.57.3/en/main_classes/text_generation">Transformers 4.57.3</a> 介面中，抽樣要搭配 <code>do_sample=True</code>。若使用 <code>do_sample=False</code> 做這裡的 greedy 對照，程式按最高分選擇；調整抽樣溫度時，先把採樣開關一起列進設定。</p>

## 輸出停在完整句子，還是被長度上限切斷？

<p>剛才 seed 11013 寫完巴黎那句後選到結束 token；另兩條路因為已產生 24 個新 token 而停下來。程式把停止原因一起保存，讀結果時就能知道該往哪裡查。</p>
<figure><a href="assets/frames/morning-genaiprinciples2026/frame-004842.webp"><img src="assets/frames/morning-genaiprinciples2026/frame-004842.webp" alt="原課整理文字編碼、模型生成、解碼，以及長度與結束條件" width="1280" height="720" loading="lazy"></a><figcaption>生成函式把逐步迴圈包起來。觀察結果時，同時看輸入長度、允許生成多少新 token，以及最後是否選到結束 ID。 <a href="https://www.youtube.com/watch?v=TigfpYPJk1s&amp;t=4842s">原片 80:42</a>。</figcaption></figure>
<div class="table-scroll"><table><thead><tr><th>設定或數值</th><th>在這次例子中怎麼讀</th></tr></thead><tbody><tr><td>max_new_tokens=24</td><td>最多新增 24 個 token；其中也可能包含結束 token。</td></tr><tr><td>max_length=50</td><td>限制輸入加輸出的總長度。42 個輸入 token 時，最多再放 8 個；34 個輸入 token 時，最多再放 16 個。</td></tr><tr><td>SmolLM2-Instruct 的 eos_token_id=2</td><td>本次以 &lt;|im_end|&gt; 結束回答；Base 的 eos_token_id 則為 0。</td></tr><tr><td>巴黎 greedy 的 8 個新 token</td><td>前 7 個解碼成句子，最後 1 個是結束 token；完整 ID 序列長度是 42 + 8 = 50。</td></tr></tbody></table></div>
<p>如果你希望不同長度的問題都能生成最多 40 個新 token，可以直接設定 <code>max_new_tokens=40</code>。本篇把模型生成後的新增 ID、可見文字和停止原因都留在同一筆結果裡；像 <code>...like the E</code> 這種輸出，可以直接看到它是在上限處截斷。</p>
<p>程式在單筆、沒有 padding 的生成中，把 <code>pad_token_id</code> 設為此模型的結束 ID，並明確傳入 <code>eos_token_id</code>。要換模型時，重新查看它的設定與輸出；原片教學中的「END」是概念上的結束標記，實際 ID 由模型與 tokenizer 決定。</p>

## 裸問句、自訂格式、官方模板，實際送進去的內容長什麼樣？


<p>回到同一句 <code>Who are you?</code>。這一節固定 SmolLM2-135M-Instruct、greedy、最多 40 個新 token，改變實際輸入。官方 tokenizer 在第一則訊息不是 system 時，會自動補入一段預設系統身分。以下就是這次的完整展開結果：</p>
<pre tabindex="0" role="region" aria-label="裸問句、自訂格式、官方模板，實際送進去的內容長什麼樣？"><code>&lt;|im_start|&gt;system
You are a helpful AI assistant named SmolLM, trained by Hugging Face&lt;|im_end|&gt;
&lt;|im_start|&gt;user
Who are you?&lt;|im_end|&gt;
&lt;|im_start|&gt;assistant
</code></pre>
<p>預設系統訊息已寫出 <strong>named SmolLM, trained by Hugging Face</strong>；末尾的 assistant 標記與換行，讓生成從回答內容開始。可以直接用這段程式查看自己的實際輸入：</p>
<pre tabindex="0" role="region" aria-label="裸問句、自訂格式、官方模板，實際送進去的內容長什麼樣？"><code>messages = [{"role": "user", "content": "Who are you?"}]
print(tokenizer.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True
))</code></pre>
<div class="table-scroll"><table><thead><tr><th>輸入方式</th><th>輸入 token 數</th><th>實際結果與停止方式</th></tr></thead><tbody><tr><td>裸問句：Who are you?</td><td>4</td><td>直接選到 &lt;|im_end|&gt;；1 個新 token，可見文字為空。</td></tr><tr><td>自訂文字：User: Who are you? 然後換行 Assistant:</td><td>10</td><td>以旅行顧問身分自述，生成 40 個 token 後達上限。</td></tr><tr><td>上方官方模板</td><td>34</td><td>自稱 SmolLM，與輸入中預設 system 的名字一致；40 個 token 後達上限。</td></tr></tbody></table></div>
<h3>自訂格式的實際輸出</h3>
<pre tabindex="0" role="region" aria-label="裸問句、自訂格式、官方模板，實際送進去的內容長什麼樣？"><code> I'm a seasoned travel agent, and I've been helping people plan their dream trips for years. I've worked with many clients, from solo travelers to business travelers, and I've seen it all</code></pre>
<h3>官方模板的實際輸出</h3>
<pre tabindex="0" role="region" aria-label="裸問句、自訂格式、官方模板，實際送進去的內容長什麼樣？"><code>I am a helpful AI assistant named SmolLM, trained by Hugging Face. I am here to assist you in various aspects of life, from personal to professional. Whether you are looking for advice</code></pre>
<p>兩段都在長度上限處停下，因此最後一句尚未完成。預訓練 Base 版收到同一裸問句，則反覆接出 <code>I am a man.</code>，同樣走到 40 個新 token 的上限。這些輸入與結果都保存在 <code>results.json</code>。</p>
<figure><a href="assets/frames/morning-genaiprinciples2026/frame-005336.webp"><img src="assets/frames/morning-genaiprinciples2026/frame-005336.webp" alt="原課的Llama專用聊天標記，含系統內容、使用者訊息與assistant開頭" width="1280" height="720" loading="lazy"></a><figcaption>原片使用 Llama 的模板，這次顯示 Today Date 為 12 Sep 2025；下載版 notebook 保存的另一輪結果是 14 Sep 2025。模型家族的標記格式要跟各自 tokenizer 對上。 <a href="https://www.youtube.com/watch?v=TigfpYPJk1s&amp;t=5336s">原片 88:56</a>。</figcaption></figure>
<p>在 <a href="https://huggingface.co/docs/transformers/v4.57.3/en/chat_templating">Transformers 4.57.3 的聊天模板介面</a>，<code>add_generation_prompt=True</code> 請模板加上開始新回覆所需的開頭。最直接的用法是讓 <code>apply_chat_template(..., return_tensors="pt")</code> 一次產生 ID。若先取得模板字串再交給 tokenizer 編碼，使用 <code>add_special_tokens=False</code>，讓模板已包含的特殊 token 保持一份。</p>

## 把名字寫進 system，模型接著還加了哪些內容？


<p>原片中，Llama 曾回答自己是「GPT-3.5」；講者把名字寫進系統訊息後，再問一次。這給了一個可以直接操作的觀察：名字資訊在輸入中出現時，回答會怎麼變？</p>
<figure><a href="assets/frames/morning-genaiprinciples2026/frame-005398.webp"><img src="assets/frames/morning-genaiprinciples2026/frame-005398.webp" alt="原片載入Llama，生成回答卻自稱GPT-3.5" width="1280" height="720" loading="lazy"></a><figcaption>讀這個畫面時，分別找載入的模型與生成文字。下載版 notebook 保存的另一輪自介使用 Gigabot；本篇以這張原片所示的 GPT-3.5 為準。 <a href="https://www.youtube.com/watch?v=TigfpYPJk1s&amp;t=5398s">原片 89:58</a>。</figcaption></figure>
<p>本機試驗把 system 設成：</p>
<pre tabindex="0" role="region" aria-label="把名字寫進 system，模型接著還加了哪些內容？"><code>Your name is Cedar. Answer in one short sentence.</code></pre>
<p>user 仍是 <code>Who are you?</code>。實際得到：</p>
<pre tabindex="0" role="region" aria-label="把名字寫進 system，模型接著還加了哪些內容？"><code>I am Cedar, a skilled and dedicated botanist, specializing in the fascinating world of plant biology. I've spent years studying the intricate relationships between plants, from the intricate networks of roots to the delicate balance</code></pre>
<p>這次輸出用了指定名字 Cedar，接著添加植物學家身分與經驗，並在 40 個新 token 上限處停住。輸入提供了名字與一句話要求；植物學家背景是這次生成時新添的內容。</p>
<div class="table-scroll"><table><thead><tr><th>檢查項目</th><th>這次結果</th></tr></thead><tbody><tr><td>是否使用指定名字 Cedar</td><td>有，開頭就是 I am Cedar。</td></tr><tr><td>是否遵守 one short sentence</td><td>沒有；第一句後又繼續另一句，最後達長度上限。</td></tr><tr><td>植物學家背景從哪裡來</td><td>本次輸入未提供這項背景；它出現在生成結果中。</td></tr></tbody></table></div>
<p>名字、格式、內容來源可以各自從同一份輸入輸出核對。後面更換模型的例子也會沿用這個讀法。</p>

## 日期例子：內容跟上了，輸出格式還有沒有照做？


<p>這次指定的測試日期是 <strong>2030-05-17</strong>。先看完整訊息配置：第一組只有 user，會由 tokenizer 加入前面看過的預設 SmolLM 身分；第二組由我們提供 system，直接放入日期與格式要求。</p>
<div class="table-scroll"><table><thead><tr><th>案例</th><th>送入模板前的 messages</th><th>實際輸出</th></tr></thead><tbody><tr><td>date-absent</td><td>user: What is today's date? Answer using YYYY-MM-DD only.</td><td>Today's date is 2023-01-01.</td></tr><tr><td>date-supplied</td><td>system: Today's date is 2030-05-17. Answer using YYYY-MM-DD only.<br>user: What is today's date?</td><td>Today's date is 2030-05-17.</td></tr></tbody></table></div>
<p>第一組接出 2023-01-01；第二組引用指定的 2030-05-17。兩組都產生 17 個新 token 後選到結束符號，輸入長度也都是 47 個 token；訊息內容與格式要求所在的角色，則如表格所示。</p>
<p>第二組回答的日期值吻合測試設定，但完整字串仍是 <code>Today's date is 2030-05-17.</code>，多了前綴與句點。若需求是固定格式的 <code>2030-05-17</code>，這份輸出在格式項目會判為失敗。把內容值和字串格式都列入檢查，就能清楚說出這一次成功在哪裡、下一步要改哪裡。</p>

## 訂單編號 731：把前一輪真的放進下一次輸入

<p>現在問 <code>What is my order number? Answer with the number only.</code>。第一組只提供這句問題；第二組在它前面放入兩則本篇預先編寫的測試對話：</p>
<pre tabindex="0" role="region" aria-label="訂單編號 731：把前一輪真的放進下一次輸入"><code>messages = [
    {"role": "user", "content": "My order number is 731."},
    {"role": "assistant", "content": "Your order number is 731."},
    {
        "role": "user",
        "content": "What is my order number? Answer with the number only."
    },
]</code></pre>
<p>其中前一則 assistant 訊息是這個固定測試資料的一部分。兩組都使用官方模板與相同模型權重。</p>
<div class="table-scroll"><table><thead><tr><th>歷史配置</th><th>模板展開後輸入長度</th><th>實際回答</th></tr></thead><tbody><tr><td>只有最後一個問題</td><td>42 tokens</td><td>My order number is 1234567890</td></tr><tr><td>加上上方兩則對話</td><td>71 tokens</td><td>Your order number is 731.</td></tr></tbody></table></div>
<p>沒有訂單資料時，這次生成了 <code>1234567890</code>；把歷史放進輸入後，回答改用 <code>731</code>。第二組依然多了 <code>Your order number is</code>，所以「編號正確」與「只印數字」這兩項，結果分別是通過與未通過。</p>
<figure><a href="assets/frames/morning-genaiprinciples2026/frame-005995.webp"><img src="assets/frames/morning-genaiprinciples2026/frame-005995.webp" alt="原課把先前user與assistant訊息一起放入下一次生成" width="1280" height="720" loading="lazy"></a><figcaption>這一格顯示序列化後的多輪歷史。下載版與原片的對話字串可以不同，追流程時仍是把已保存訊息排好，再送進下一次生成。 <a href="https://www.youtube.com/watch?v=TigfpYPJk1s&amp;t=5995s">原片 99:55</a>。</figcaption></figure>
<p>實作聊天程式時，完成一輪後通常把使用者問題和實際 assistant 回答加入 <code>messages</code>，下一輪再套模板。這裡的對照把前文固定，方便直接檢查有無 731 這項資訊時的差別。</p>

## 先寫好「1. apple／2.」，再讓模型接下去

<p>原課示範先替 assistant 填入句子開頭，再讓模型繼續補完。這種做法常稱為 <strong>assistant prefill</strong>。本篇改用一個容易核對的水果清單：先要求列三種水果，再把 assistant 的未完成內容設成：</p>
<pre><code>1. apple
2.</code></pre>
<figure><a href="assets/frames/morning-genaiprinciples2026/frame-005612.webp"><img src="assets/frames/morning-genaiprinciples2026/frame-005612.webp" alt="原片先指定assistant開頭，再讓模型續寫同一則訊息" width="1280" height="720" loading="lazy"></a><figcaption>這一格的重點是生成起點：模型從已填好的 assistant 內容後面接續，而不是另外開啟一個新的回覆。 <a href="https://www.youtube.com/watch?v=TigfpYPJk1s&amp;t=5612s">原片 93:32</a>。</figcaption></figure>
<p>本篇使用 Transformers 4.57.3 的 <code>continue_final_message=True</code>：</p>
<pre tabindex="0" role="region" aria-label="先寫好「1. apple／2.」，再讓模型接下去"><code>messages = [
    {"role": "user", "content": "List three fruits."},
    {"role": "assistant", "content": "1. apple\n2."},
]
ids = tokenizer.apply_chat_template(
    messages,
    continue_final_message=True,
    add_generation_prompt=False,
    return_tensors="pt",
)</code></pre>
<p>看模板尾端就能辨認差別。一般已關閉的 assistant 訊息，結尾包含 <code>2.&lt;|im_end|&gt;</code> 與換行；續寫版本停在 <code>2.</code>，讓下一個 token 直接接在它後面。這個設定和「開始新 assistant 回覆」的 <code>add_generation_prompt=True</code> 擇一使用。</p>
<p>本次輸入共 40 個 token，實際新增 6 個 token，其中包含最後的結束符號。新增的可見文字是：</p>
<pre><code> banana
3. orange</code></pre>
<p>與我們預先寫好的開頭接在一起，完整 assistant 內容成為：</p>
<pre><code>1. apple
2. banana
3. orange</code></pre>
<p>原 notebook 在 Llama 範例中，直接切掉末尾的一個結束 ID 來達成續寫。本篇用模板提供的續寫參數處理尾端；對照字串保存在 <code>results.json</code> 的 <code>prefill_formats</code>。介面定義可見 <a href="https://huggingface.co/docs/transformers/v4.57.3/en/chat_templating">官方聊天模板文件</a>。</p>

## 從分數到字串：model、generate、pipeline 各做哪一段？

<p>現在可以把原課的三種介面放回同一條流程。它們回傳的東西不同，因此取答案的位置也不同：</p>
<div class="table-scroll"><table><thead><tr><th>呼叫方式</th><th>主要工作</th><th>這篇怎麼取結果</th></tr></thead><tbody><tr><td>model(input_ids=...)</td><td>對輸入序列計算各位置的下一步分數</td><td>取 logits[0, -1]，得到詞表上的分數。</td></tr><tr><td>model.generate(...)</td><td>重複計算、選 token、附加前文，直到停止</td><td>對這裡的 decoder-only 模型，回傳 ID 含原輸入；從輸入長度後切出新增部分。</td></tr><tr><td>pipeline('text-generation', ...)</td><td>依輸入型態處理模板、編碼、生成與解碼</td><td>聊天 messages 輸入的回傳值，從最後一則 assistant 的 content 取答案。</td></tr></tbody></table></div>
<p>沿用前面已載入的 CPU 模型與 tokenizer，這段可以直接產生並取出回覆：</p>
<pre tabindex="0" role="region" aria-label="從分數到字串：model、generate、pipeline 各做哪一段？"><code>messages = [{"role": "user", "content": "Who are you?"}]
ids = tokenizer.apply_chat_template(
    messages, add_generation_prompt=True, return_tensors="pt"
)
with torch.inference_mode():
    outputs = model.generate(
        input_ids=ids,
        attention_mask=torch.ones_like(ids),
        do_sample=False,
        max_new_tokens=40,
        use_cache=False,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.eos_token_id,
    )
new_ids = outputs[0, ids.shape[1]:]
response = tokenizer.decode(new_ids, skip_special_tokens=True)
print(response)</code></pre>
<p>切片以<strong>輸入 ID 的長度</strong>為界。原 notebook 的早期聊天程式曾把整段輸出解碼後，再用 Llama 的 header 字串切出回答；這裡直接切新增 ID，讀者可以清楚看到哪一段是這次生成的。</p>
<figure><a href="assets/frames/morning-genaiprinciples2026/frame-006144.webp"><img src="assets/frames/morning-genaiprinciples2026/frame-006144.webp" alt="原課對照明確編碼生成解碼與pipeline的資料流" width="1280" height="720" loading="lazy"></a><figcaption>左半圖把 messages、聊天模板、ID、generate 與 decode 逐步展開；右半由 pipe 承接這條流程。 <a href="https://www.youtube.com/watch?v=TigfpYPJk1s&amp;t=6144s">原片 102:24</a>。</figcaption></figure><figure><a href="assets/frames/morning-genaiprinciples2026/frame-006187.webp"><img src="assets/frames/morning-genaiprinciples2026/frame-006187.webp" alt="原片pipe呼叫與從generated_text最後一則訊息取content的程式" width="1280" height="720" loading="lazy"></a><figcaption>畫面中 messages 傳入 pipe，接著以 outputs[0]['generated_text'][-1]['content'] 取回覆。上方棕色文字是被註解的明確編解碼版本。 <a href="https://www.youtube.com/watch?v=TigfpYPJk1s&amp;t=6187s">原片 103:07</a>。</figcaption></figure>
<p>本篇把同一個已載入模型交給 pipeline，使用相同 greedy 與長度設定：</p>
<pre tabindex="0" role="region" aria-label="從分數到字串：model、generate、pipeline 各做哪一段？"><code>from transformers import pipeline
pipe = pipeline(
    "text-generation", model=model, tokenizer=tokenizer, device=-1
)
result = pipe(
    messages,
    do_sample=False,
    max_new_tokens=40,
    use_cache=False,
    eos_token_id=tokenizer.eos_token_id,
    pad_token_id=tokenizer.eos_token_id,
)
pipe_response = result[0]["generated_text"][-1]["content"]</code></pre>
<p>這次 <code>pipe_response</code> 與前面明確編碼、生成、切片、解碼所得的字串<strong>完全一致</strong>；保存結果的 <code>same_response_as_explicit</code> 為 <code>true</code>。需要逐步追數字時，拆開看三段；建立簡短的聊天程式時，則可以使用 pipeline 的同一條資料流。</p>

## 跟著原 notebook 做時，先把這幾個位置對上

<p>原課的 <a href="https://colab.research.google.com/drive/1EjiX46muxSMy0avtHPXiulVUhmu37Kyi?usp=sharing">官方 Colab</a> 共有 68 個 cells。本篇保留一份 <a href="sources/code/morning-genaiprinciples2026-official.ipynb">下載時的原 notebook</a>，可和下面的功能順序一起讀：</p>
<div class="table-scroll"><table><thead><tr><th>原 notebook 的區段</th><th>操作後要看到什麼</th><th>本篇對應的追蹤方式</th></tr></thead><tbody><tr><td>安裝套件、載入模型與 tokenizer</td><td>確認載入哪個模型，以及參數實際放在哪個裝置</td><td>本篇固定 Transformers 4.57.3、CPU，記錄模型名稱、參數量與詞表大小。</td></tr><tr><td>encode／decode 與列出詞表</td><td>同一字串的 ID、各片段及重新解碼文字</td><td>大小寫／空白，以及中文與 emoji 的整串解碼結果。</td></tr><tr><td>取得 logits 與最高機率候選</td><td>看到最後一個輸入位置的下一步分布</td><td>[1,4,49152] 的形狀、1+1 與二進位條件。</td></tr><tr><td>手寫 greedy／sampling 迴圈</td><td>每次新選的 token 寫回下一輪輸入</td><td>完整八步 greedy，以及三個固定 seed 的 top-k 路徑。</td></tr><tr><td>model.generate 與聊天模板</td><td>生成長度、結束位置及真正送入的模板字串</td><td>原始分數、生成規則與格式設定各自列出。</td></tr><tr><td>單輪、歷史、assistant 開頭與 pipeline</td><td>把訊息保存、序列化，再取新增回答</td><td>日期、Cedar、731、三種水果與 pipeline 的實際結果。</td></tr></tbody></table></div>
<figure><a href="assets/frames/morning-genaiprinciples2026/frame-002802.webp"><img src="assets/frames/morning-genaiprinciples2026/frame-002802.webp" alt="原課在Colab選擇執行階段與GPU" width="1280" height="720" loading="lazy"></a><figcaption>這是原課當時的 Colab 操作畫面。下載版 notebook 開頭已補充：前面直接呼叫 model／generate 的程式實際在 CPU，最後的 pipeline 才使用 GPU。 <a href="https://www.youtube.com/watch?v=TigfpYPJk1s&amp;t=2802s">原片 46:42</a>。</figcaption></figure>
<p>選了 GPU 執行階段後，可以用 <code>next(model.parameters()).device</code> 查看模型實際位置，並查看 <code>ids.device</code>。要使用 GPU 時，載入設定或搬移操作必須把模型與輸入放到同一個目標裝置。本篇保存的所有 135M 推論皆在 CPU。</p>
<p>原 notebook 的安裝指令使用未鎖版本的 <code>pip install -U transformers</code>，保存的當時安裝輸出是 4.56.1；本篇的本機實驗與介面核對使用 4.57.3。跟做時先記下實際版本，再對照本篇顯示的參數與模板字串。</p>
<p>最後一格原碼有一個可直接修正的變數拼字：賦值寫成 <code>emodel_id</code>，建立 pipeline 時讀的是 <code>model_id</code>。把模型 ID 的變數名稱統一，讀取的就會是這一格剛指定的值。若沿用較早 cell 的舊 <code>model_id</code>，程式載入的模型會跟你剛編輯的那行不同。</p>

## 模型換了，system 還留著舊名字，回答會怎樣？

<p>影片最後換成 Gemma，系統訊息卻還寫著 LLaMA。畫面上的生成回答也沿用 LLaMA 這個名字。前面的 Cedar 例子已經示範同一種資訊流：輸入裡明寫的自我介紹，會影響後續自述。</p>
<figure><a href="assets/frames/morning-genaiprinciples2026/frame-006235.webp"><img src="assets/frames/morning-genaiprinciples2026/frame-006235.webp" alt="原片model_id指定Gemma3 4B，system訊息仍指定LLaMA身分" width="1280" height="720" loading="lazy"></a><figcaption>這一張同時看得到 model_id = 'google/gemma-3-4b-it'，以及 messages 裡仍寫著「你是 LLaMA」的 system 內容。 <a href="https://www.youtube.com/watch?v=TigfpYPJk1s&amp;t=6235s">原片 103:55</a>。</figcaption></figure><figure><a href="assets/frames/morning-genaiprinciples2026/frame-006285.webp"><img src="assets/frames/morning-genaiprinciples2026/frame-006285.webp" alt="下載完成後，實際生成回答仍自稱LLaMA" width="1280" height="720" loading="lazy"></a><figcaption>這張保留下載結束後的實際回答，模型自稱 LLaMA。搭配前一張設定圖，就能追到本次載入的 Gemma 與輸入裡保留的身分設定。 <a href="https://www.youtube.com/watch?v=TigfpYPJk1s&amp;t=6285s">原片 104:45</a>。</figcaption></figure>
<p>更換模型時，從模型卡找到相應載入介面，讓模型、tokenizer 與聊天模板都對應新的模型，接著檢查應用程式自行放入的 system 內容。需要記錄執行身分時，可以保存載入路徑、<code>model.__class__.__name__</code> 與模型設定；生成的自介則按實際輸入與輸出來閱讀。</p>
<p>同樣地，取答案的程式若硬寫 Llama 專用 header，換模型時也要重新對照。前一節的新增 ID 切片，以及 pipeline 回傳的 assistant <code>content</code>，都讓這段資料流更直接可查。</p>

## 在專案裡重跑，從哪四份紀錄讀出完整流程？

<p>在專案根目錄開啟終端機，使用本次已實跑的環境：</p>
<pre tabindex="0" role="region" aria-label="在專案裡重跑，從哪四份紀錄讀出完整流程？"><code>.\.qa\torch-env\Scripts\python.exe experiments\morning-genaiprinciples2026.py --output experiments\output\morning-genaiprinciples2026-rerun</code></pre>
<p>程式預設讀取這兩個本機模型資料夾：</p>
<pre tabindex="0" role="region" aria-label="在專案裡重跑，從哪四份紀錄讀出完整流程？"><code>sources/models/finetuning-workshop/smollm2-135m
sources/models/morning-genaiprinciples2026-smollm2-135m-instruct</code></pre>
<p><a href="experiments/morning-genaiprinciples2026.py">完整實驗程式</a> 把前面各步串在一起。上面的命令把新結果寫進 <code>morning-genaiprinciples2026-rerun</code>；本文採用的既有結果則留在原目錄：</p>
<div class="table-scroll"><table><thead><tr><th>紀錄</th><th>讀取順序與可核對內容</th></tr></thead><tbody><tr><td><a href="experiments/output/morning-genaiprinciples2026/results.json">results.json</a></td><td>先看 environment／models，再看 tokenization、distributions、generations 與 pipeline；每個生成案例都留完整輸入、ID、輸出和停止原因。</td></tr><tr><td><a href="experiments/output/morning-genaiprinciples2026/greedy-trace.json">greedy-trace.json</a></td><td>從 42 個輸入 token 開始，逐步追八次選擇，對照內建 generate 的新增 ID。</td></tr><tr><td><a href="experiments/output/morning-genaiprinciples2026/sampled-traces.json">sampled-traces.json</a></td><td>看三個 seed 第七步與第八步的分岔，逐項比較原始模型機率和抽樣機率。</td></tr><tr><td><a href="experiments/output/morning-genaiprinciples2026/mechanics.json">mechanics.json</a></td><td>重算四個 logits 的 softmax、損失、梯度、一次更新、溫度、top-k 與 top-p。</td></tr></tbody></table></div>
<p>兩張數值圖由 <a href="experiments/morning-genaiprinciples2026-figures.py">繪圖程式</a> 直接讀取本文保存的 <code>mechanics.json</code> 產生。你可以先改手算例子的分數或正確目標，預測哪個梯度會變號，再用程式輸出核對；改生成參數時，保留輸入、seed、上限與停止原因，就能逐步解釋不同結果。</p>
<p>讀完這份講義後，適合接 <a href="#/lesson/transformer-generation">Transformer 如何計算下一個 token</a>，把本篇當成函數的模型拆開；也可以接 <a href="#/lesson/pretrain-alignment">預訓練與對齊</a>，追參數怎麼從資料學來。想把查到的內容放進回答，則從 <a href="#/lesson/context-selection">上下文選擇</a> 接續。</p>
<h3>想沿 2023 年那場總覽讀下去</h3>
<p>〈80 分鐘快速了解大型語言模型〉收在 <a href="https://voidful.github.io/LA_2023_fall/2023-fall.html">2023 線代的 11 月 10 日課表</a>，後來也列為 <a href="https://speech.ee.ntu.edu.tw/~hylee/genai/2024-spring.php">2024 生成式 AI 導論的 2 月 23 日補充</a>。下面按講稿順序接到已展開的講義；想查原圖，可開 <a href="sources/pdf/la2023-llm-80min-v5.pdf">84 頁講稿</a>或<a href="sources/ppt/la2023-llm-80min-v5.pptx" download>PPTX 與備註</a>。</p>
<div class="table-scroll" tabindex="0" role="region" aria-label="2023 大型語言模型總覽的講稿與講義對照"><table><thead><tr><th scope="col">原講稿</th><th scope="col">這段在回答什麼</th><th scope="col">接著讀</th></tr></thead><tbody>
<tr><th scope="row">第 2–5 頁</th><td>判斷題的答案與理由，及模型生成的三向量題。</td><td><a href="#/lesson/linear-algebra-chatgpt-exams-2022?section=v2023-five-true-false">五道判斷題與完整反例</a>。</td></tr>
<tr><th scope="row">第 6–8 頁</th><td>提供文體例子、設定課程助教，再回到 GPT 的名稱。</td><td>本篇<a href="#/lesson/genai-principles-2025?section=runtime-information">作業文件示範</a>與<a href="#/lesson/prompting-and-finetuning-2023?section=icl-input">把例子放進輸入</a>。</td></tr>
<tr><th scope="row">第 9–20 頁</th><td>下一個 token、抽樣、對話歷史與訓練時的預測目標。</td><td>本篇<a href="#/lesson/genai-principles-2025?section=one-next-token">從一個 token 開始</a>；想比較搜尋路徑，接<a href="#/lesson/transformer-generation?section=decoding">greedy 與 beam 的數值例子</a>。</td></tr>
<tr><th scope="row">第 21–40 頁</th><td>預訓練、指令示範、人類偏好與 reward model。</td><td><a href="#/lesson/llm-learning-journey-2025?section=small-sft">示範資料如何改變模型</a>與<a href="#/lesson/llm-learning-journey-2025?section=reward-model">成對偏好怎麼變成分數</a>。</td></tr>
<tr><th scope="row">第 31–32 頁</th><td>用英文問答資料微調，再到中文問答測試。</td><td><a href="#/lesson/self-supervised?section=multilingual-qa">完整實驗條件與表格</a>。原表的 63.3 是 EM、78.8 是 F1。</td></tr>
<tr><th scope="row">第 41–60 頁</th><td>圖像輸入、明確要求、給例子、列計算過程，以及自動找提示。</td><td><a href="#/lesson/genai-principles-2025?section=pixels-and-waveforms">圖像與聲音輸入</a>、<a href="#/lesson/prompting-and-finetuning-2023?section=worked-example-cot">CoT 算例</a>、<a href="#/lesson/prompting-and-finetuning-2023?section=ape-propose-score">APE 的提議與評分</a>、<a href="#/lesson/self-improving-experience?section=prompt-search">OPRO 的搜尋迴圈</a>。</td></tr>
<tr><th scope="row">第 61–67 頁</th><td>讀上傳文件、產生投影片，搜尋工具回傳資料之後怎麼寫答案。</td><td><a href="#/lesson/tool-use-webgpt-toolformer-2023?section=one-extra-decision">工具呼叫的三個決定</a>與<a href="#/lesson/tool-use-webgpt-toolformer-2023?section=claim-and-source">把主張對回引用</a>。</td></tr>
<tr><th scope="row">第 68–70 頁</th><td>把長任務拆成可處理的小步驟。</td><td><a href="#/lesson/llm-planning-execution-2023?section=re3-premise">Re3 的背景、人設、章節規劃</a>與後續逐步生成。</td></tr>
<tr><th scope="row">第 71–77 頁</th><td>檢查前一版回答，再依評語修訂。</td><td><a href="#/lesson/self-reflection-agents-2023?section=festival-three-versions">花節問答的三個版本</a>、<a href="#/lesson/self-reflection-agents-2023?section=critique-then-revise">Constitutional AI</a>、<a href="#/lesson/self-reflection-agents-2023?section=dera-roles">DERA 的角色分工</a>。</td></tr>
<tr><th scope="row">第 78–84 頁</th><td>把環境描述轉成動作規劃，以及後續課程入口。</td><td><a href="#/lesson/agent-principles-2024?section=soda-change">把執行後的觀察送回下一步</a>。</td></tr>
</tbody></table></div>
<p>這場講座還拿「把李宏毅 YouTube 影片整理成學習地圖」當規劃例子：模型列出了蒐集、摘要、分類的步驟；老師描述當年試用的代理停在讀取影片內容。這段可對照<a href="https://www.youtube.com/watch?v=wG8-IUtqu-s&amp;t=4798s">原片 1:19:58</a>，看每個子任務需要什麼輸入、實際交出了什麼結果。</p>
<p>片尾背包例則把「打開背包、放入筆電」改寫成移動、夾取、放下的文字步驟，示範到動作規劃。想讀到執行與回饋如何接回來，就接表格最後的環境互動篇。原講稿第 57 頁雞兔例的 0%／80% 是該次課堂示範結果；題目 10 個頭、36 隻腳的答案為 2 隻雞、8 隻兔。</p>

## 沿 2024 年的十份作業，把觀念接成一次操作

<p>想從這篇往實作走，可以沿 2024 春季的作業順序讀：先用模型完成一個工作，再試著改參數，接著讀它的線索與評分，最後把多個步驟組在一起。每份作業都有現成的圖文講義，下面直接連到它開始動手的位置。</p>
<figure><a href="assets/frames/genai-introduction2024/AVIKFXLCPY8/t1434000.webp"><img src="assets/frames/genai-introduction2024/AVIKFXLCPY8/t1434000.webp" width="1278" height="720" loading="lazy" alt="2024 年十份作業規劃完整展開，程式與訓練欄標示各份作業的活動"></a><figcaption>2024 年開課時的作業規劃。訓練欄圈出第 5、6、10 份；日期欄是當時規劃的發布日，各作業後續公告與實際流程已接到下表的專章。 <a href="https://www.youtube.com/watch?v=AVIKFXLCPY8&amp;t=1434s">原片 23:54</a></figcaption></figure>
<div class="table-scroll" tabindex="0" role="region" aria-label="2024 年十份生成式 AI 作業的閱讀路線"><table><thead><tr><th scope="col">作業</th><th scope="col">沿著做什麼</th><th scope="col">和模型的關係</th></tr></thead><tbody><tr><th scope="row"><a href="#/lesson/ai-generated-media-workshop-2024?section=forty-first-impressions">HW1 真假難辨的世界</a></th><td>讀四十份素材，留下自己判斷來源的線索</td><td>觀察素材</td></tr><tr><th scope="row"><a href="#/lesson/ai-essay-writing-workshop-2024?section=two-essays">HW2 都是 AI 的作文比賽</a></th><td>把原稿、改稿與評語對在一起</td><td>使用現成模型</td></tr><tr><th scope="row"><a href="#/lesson/genai2024-hw3-api-apps?section=an-app-starts-with-a-job">HW3 以 AI 搭建自己的應用</a></th><td>把提示接進程式，追輸入、回覆與對話紀錄</td><td>使用現成模型</td></tr><tr><th scope="row"><a href="#/lesson/ai-hypnosis-workshop-2024?section=paper-square">HW4 成為 AI 催眠大師</a></th><td>從一道數學題看提示、作答步驟與計分</td><td>使用現成模型</td></tr><tr><th scope="row"><a href="#/lesson/tang-poem-finetuning-2024?section=start">HW5 訓練自己的語言模型</a></th><td>用唐詩配對資料微調，再讀續寫結果</td><td>微調模型</td></tr><tr><th scope="row"><a href="#/lesson/human-preference-dpo-workshop-2024?section=start">HW6 AI 透過人類的回饋學習</a></th><td>用偏好配對改變回答傾向</td><td>訓練模型</td></tr><tr><th scope="row"><a href="#/lesson/token-attribution-workshop-2024?section=two-observations">HW7 了解生成式 AI 在想甚麼</a></th><td>追一個輸出詞的輸入線索與梯度</td><td>讀取模型內部</td></tr><tr><th scope="row"><a href="#/lesson/genai2024-hw8-safety-lab?section=a-missing-fact">HW8 生成式 AI 的安全性議題</a></th><td>比較有害續寫評分與資訊不足的選擇題</td><td>評測模型</td></tr><tr><th scope="row"><a href="#/lesson/lecture-summary-workshop-2024?section=where-the-summary-came-from">HW9 演講影片快速摘要</a></th><td>沿音訊、逐字稿、中間摘要追到成品</td><td>組合現成模型</td></tr><tr><th scope="row"><a href="#/lesson/face-personalization-workshop-2024?section=goal">HW10 客製化自己的影像生成 AI</a></th><td>更新 LoRA，對照人物特徵與文字指定的衣服</td><td>微調模型</td></tr></tbody></table></div>
<p>第一次做，可以從 HW1、HW2 感受輸入與產物，再選 HW3 把一個常用提示接成程式。想看參數真的改變，就從 HW5 的唐詩配對走到 HW6 的偏好配對；想追回答的依據與評分，接 HW7、HW8。HW9 把語音與文字模型串起來，HW10 則把微調延伸到影像。</p>
<figure><a href="assets/frames/genai-introduction2024/vCxyd_S4R24/t054000.webp"><img src="assets/frames/genai-introduction2024/vCxyd_S4R24/t054000.webp" width="1278" height="720" loading="lazy" alt="2024 年課程規則列出老師第一堂、助教公告作業、老師第二堂的上課順序"></a><figcaption>課程把助教的作業說明排在兩段主講之間。找一份作業的操作步驟時，可沿作業表直接讀對應助教講義。畫面中的上課時間與錄影安排屬於 2024 春季。 <a href="https://www.youtube.com/watch?v=vCxyd_S4R24&amp;t=54s">原片 0:54</a></figcaption></figure>
<p>在 2024 年的上課安排裡，助教會在兩段主講之間說明作業，操作細節由各份作業的影片與投影片接續。當時成績由十份作業各 10 分組成，另有 DLI 證書加分，具體加分方式留待後續公告。第 0 講也明說作業可使用 AI，部分評分會交給語言模型；相關操作已放在各作業章節。<a href="sources/pdf/genai2024-0223-course.pdf#page=16">原教材第 16、18、21 頁</a>。</p>
<p>課程原始入口：<a href="https://speech.ee.ntu.edu.tw/~hylee/genai/2024-spring.php">2024 春季官方課表</a>。兩份教材可在這裡對照：課程說明的 <a href="sources/pdf/genai2024-0223-course.pdf">PDF</a>、<a href="sources/ppt/genai2024-0223-course.pptx" download>PowerPoint</a>，以及生成式 AI 導論的 <a href="sources/pdf/genai2024-0223-intro-gai.pdf">PDF</a>、<a href="sources/ppt/genai2024-0223-intro-gai.pptx" download>PowerPoint</a>。</p><p>第一講片尾推薦的〈80 分鐘快速了解大型語言模型〉，也收在同一天的補充材料。可接<a href="#/lesson/genai-principles-2025?section=run-and-inspect">2023 總覽的講稿與講義對照表</a>，依原講稿順序讀生成、訓練、提示、工具與規劃。<a href="https://www.youtube.com/watch?v=JGtqpQXfJis&amp;t=1748s">原片 29:08</a>。</p>

## 同一題多算幾次，額外的時間花在哪裡？


<p>直播最後又有人問：把模型的回答整理後丟回去，反覆幾輪，會不會更好？老師提了兩種做法：同一題產生多個答案，選出最常出現的答案；或把一份解題過程再交給模型檢查、驗算。這些做法把額外運算花在<strong>生成候選與檢查候選</strong>。<a href="https://www.youtube.com/watch?v=KdWbpl9-66k&amp;t=12235s">直播 3:23:55</a>。</p>
<p>用一組手算例子看差別：題目是 17 × 19，五份候選答案為 [323, 323, 323, 333, 323]。多數決會選 323，因為它出現四次；另一條路是驗算：17 × (20 − 1) = 340 − 17 = 323。前者依據候選的出現次數，後者依據可檢查的計算。做程式題時，還可以把候選程式交給題目的測試案例，直接查看輸出是否符合要求。</p>
<p>把「再算一次」寫成程式後，值得記錄的是每題產生幾份候選、如何選答案，以及花掉多少 token 或時間。若只問第二次「你確定嗎」，程式手上還缺一個明確的選擇規則。想接著看投票、評分與搜尋的差別，可以讀<a href="#/lesson/reasoning-scaling">多抽、評分、搜尋：推理算力該花在哪裡？</a>。</p>
<p>前一個提問也把這點接回微調：本堂的聊天模板、歷史紀錄與提示詞操作，都透過改變輸入來改變續寫結果；微調則用訓練資料算出損失，再更新模型參數。選實作方法時，可以先寫清楚自己要改的是「這次提供的資訊與生成流程」，還是「模型參數」。<a href="https://www.youtube.com/watch?v=KdWbpl9-66k&amp;t=12206s">直播 3:23:26</a>。</p>
