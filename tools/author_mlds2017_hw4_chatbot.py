from pathlib import Path as _CoursePath
import os as _course_os
if __name__ == '__main__':
    _course_os.chdir(_CoursePath(__file__).resolve().parents[1] / 'course')
from pathlib import Path
import json,html,shutil
from PIL import Image
ROOT=(Path(__file__).resolve().parents[1] / 'course')
EXP=ROOT/'experiments/mlds2017-hw4-chatbot'
results=json.loads((EXP/'outputs/results.json').read_text(encoding='utf8'))
data=json.loads((EXP/'data/data.json').read_text(encoding='utf8'))
mechanics=json.loads((EXP/'outputs/mechanics.json').read_text(encoding='utf8'))
sections=[];coverage={}
def p(text):return '<p>'+text+'</p>'
def formula(text):return '<p class="math-display">\\['+html.escape(text)+'\\]</p>'
def code(text,label='範例程式'):
    return '<pre tabindex="0" role="region" aria-label="'+html.escape(label,quote=True)+'"><code>'+html.escape(text)+'</code></pre>'
def table(headers,rows,label):
    return '<div class="table-scroll" tabindex="0" role="region" aria-label="'+html.escape(label,quote=True)+'"><table><caption>'+label+'</caption><thead><tr>'+''.join('<th scope="col">'+h+'</th>' for h in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join(('<th scope="row">'+v+'</th>') if i==0 else '<td>'+v+'</td>' for i,v in enumerate(row))+'</tr>' for row in rows)+'</tbody></table></div>'
def fig(page,alt,caption):
    src=f'assets/slides/mlds2017-hw4-chatbot/page-{page:03}.webp'
    w,h=Image.open(ROOT/src).size
    return f'<figure class="lesson-figure"><img src="{src}" alt="{html.escape(alt,quote=True)}" width="{w}" height="{h}" loading="lazy"><figcaption>{caption} <a href="sources/pdf/mlds2017-hw4-chatbot.pdf#page={page}">原投影片第 {page} 頁</a></figcaption></figure>'
def plot(name,alt,caption):
    src=f'assets/experiments/mlds2017-hw4-chatbot/{name}.png'
    dest=ROOT/src;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(EXP/'figures'/f'{name}.png',dest)
    w,h=Image.open(dest).size
    return f'<figure class="lesson-figure"><img src="{src}" alt="{html.escape(alt,quote=True)}" width="{w}" height="{h}" loading="lazy"><figcaption>{caption}</figcaption></figure>'
def add(sid,title,body,pages=()):
    if isinstance(pages,int):pages=(pages,)
    if pages:
        coverage[sid]=list(pages)
        body+='<p class="source-note"><a href="sources/pdf/mlds2017-hw4-chatbot.pdf#page='+str(pages[0])+'">原教材第 '+ '、'.join(map(str,pages))+' 頁</a></p>'
    sections.append({'id':sid,'title':title,'html':body})
add('reply-worth-reading','先讓模型會接話，再看它到底接了什麼',p('你問「How are you?」，聊天機器人回「I’m fine, thank you.」；你問「Can you help me?」，它回「Yes, that’s my pleasure.」。句子通順、回應也搭得上，這是 HW4 的起點。接著換十個不同問題，如果它總是回「I don’t know.」，我們就會發現：會產生一句話，距離每次都說出合適的話，還有很具體的一段訓練工作。')+p('這份作業先做 encoder–decoder 的逐字預測，再讓模型自己抽一整句回答，用整句分數調整生成機率。你會一路碰到 exposure bias、scheduled sampling、REINFORCE、baseline、Monte Carlo rollout、MIXER 與 actor–critic。最後用真正的 Cornell 電影對話跑一輪 S2S 和 RL，讀回它實際產生的句子。')+p('跟做實驗得到一個很有意思的結果：測試 BLEU-2 從 0.20884 到 0.21019，但 128 題裡回答「i don’t know.」的次數從 106 次增到 119 次。這正適合拿來理解 <strong>reward、選模指標與讀者感受到的回答品質，如何一起決定訓練方向</strong>。數字、權重與每題原始輸出都能在後面的筆記本重算。'),(1,2,3,20,29,30))
add('task-scope','這次要做的是開放領域、單回合聊天',p('Task-oriented chatbot 有明確工作，例如訂票、點餐、協助排除程式問題；輸入通常要轉成可執行的任務與參數。Open-domain chatbot 面對各種日常話題，作業要你把一句輸入接成一句合理的回覆。投影片用「Know everything!」形容話題範圍，實作上仍是從訓練對話學到條件回覆分布。')+p('多回合還會多出「前後的人設要一致」這個問題。原圖裡，模型先說住洛杉磯，換句話問就變馬德里，再問國家又說英格蘭；年齡也從 16 變 18。HW4 把任務定為 <strong>open-domain、single-turn</strong>，因此資料的一筆就是「當前輸入、下一句回覆」。若自己加上多輪歷史，資料建構、state 和評估也要一起改成多輪設定。')+fig(6,'住處與年齡前後不一致的聊天範例','同一個意思換個問法，回答就改變了。這張圖把「單次接話」與「跨回合維持同一個人」的要求放在同一段對話裡。'),(4,5,6))
add('data-options','先選能還原對話順序的資料',table(['資料','原教材提供什麼','動手前要處理什麼'],[
['Cornell Movie-Dialogs Corpus','電影台詞與 conversation ID 清單','依 ID 重建相鄰回覆，保留電影與句子 ID'],
['OpenSubtitles','字幕 XML、句子與時間標記','抽文字、移除非對話內容，再訂出句子配對規則'],
['Marsan-Ma chat_corpus','整理過的 OpenSubtitle 與 Twitter_en','查看每種檔案的一組對話怎麼分隔，處理重複與殘句'],
['chatterbot corpus、CallHome','其他可選對話資料','先查看格式、語言、話者與回合邊界'],
['自行收集','作業允許自選資料','在報告交代來源、處理方式與切分方式']],'原作業的資料選項')+p('資料選擇會直接影響回覆風格。電影人物常用簡短回話、叫名字或接前面劇情；字幕還可能把同一個人的一句話切成兩行。先抽幾組輸入／回覆讀一遍，確認它們真的是你要模型學的「上一句、下一句」。本講義的完整訓練使用 Cornell，資料下載、解析與挑選規則都保留在 ZIP。'),(7))
add('cornell-join','Cornell 的兩個檔案，要用 line ID 接起來',p('先把 <code>movie_lines.txt</code> 讀成字典：key 是 line ID，value 包含說話者、電影 ID 和台詞。欄位以 <code> +++$+++ </code> 分隔，台詞是最後一欄。再讀 <code>movie_conversations.txt</code>：最後一欄是一段對話裡按時間排列的 ID 清單。')+fig(8,'Cornell 的 conversation ID 清單與台詞索引','上方清單決定順序，下方檔案提供每個 ID 的內容。截圖下方的 L275、L274 反向排列，正好提醒我們要跟清單走。')+p('例如清單是 L271、L272、L273、L274、L275，就建出四筆：L271→L272、L272→L273、L273→L274、L274→L275。一句可以同時是上一筆的回答和下一筆的輸入。遇到下一段 conversation，就重新開始配對。')+code("line_ids = ast.literal_eval(fields[3])\nfor left, right in zip(line_ids, line_ids[1:]):\n    source = lines[left]\n    target = lines[right]\n    pairs.append((source, target))",'依 conversation ID 建立相鄰對話')+p('Python 的 <code>ast.literal_eval</code> 會把原檔裡的 list 字面值解析成 ID 清單。下載檔是 ISO-8859-1 編碼；跟做的 <code>prepare.py</code> 使用這個編碼讀取，再另存 UTF-8 JSON。原資料說明可讀 <a href="https://www.cs.cornell.edu/~cristian/Cornell_Movie-Dialogs_Corpus.html">Cornell 官方頁</a>。'),(8))
add('subtitle-xml','字幕 XML 裡的時間和字，要各自讀懂',p('OpenSubtitles 範例裡，<code>&lt;s&gt;</code> 包一個字幕句，<code>&lt;w&gt;</code> 包字，<code>&lt;time&gt;</code> 記錄時間。做文字模型時，先取出字的內容，處理標點、超連結等非對話文字，再決定哪些句子配在一起。')+fig(9,'OpenSubtitles XML 的句子、文字與時間標記','文字節點能還原字幕內容；相鄰字幕是不是換人說話，要由資料處理規則決定。')+p('原教材指向 Vinyals 與 Le 的 <a href="https://arxiv.org/abs/1506.05869v3">A Neural Conversational Model</a> §4.2：該實驗移除 XML 標籤和明顯非對話文字，將相鄰句當作上一句與下一句；論文明說字幕的 turn taking 標示不清，同一個人也可能連續說兩句。採這條路時，訓練任務實際上就是「根據上一個字幕句預測下一個字幕句」。'),(9))
add('chat-corpus-cleaning','已整理的聊天檔，還是要讀幾組實際內容',p('Marsan-Ma 的 OpenSubtitle 範例把重複句直接擺在眼前：「this time the damage」接著又出現一次，「jesus」也重複。Twitter_en 則常見縮寫、口語、話題突然轉換與帶有情緒的內容。這些句子進了訓練，模型就會從它們學回覆習慣。')+fig(10,'OpenSubtitle 文字檔的重複句與片段','重複字幕可能讓模型反覆練同一種回覆；不完整的句子也會成為訓練目標。')+fig(11,'Twitter_en 逐組聊天文字','先辨認檔案中的對話配對方式，再抽樣讀內容，才能知道模型實際收到什麼上下文。')+p('實作時可依資料特性移除完全重複的配對、過短且無資訊的回覆，或修正斷句。每次改資料都記下留下多少筆、哪些類型被刪掉。像「Yes.」「No.」有時就是完整答案；若一律刪掉所有短句，模型也會少學到這類合理回覆。'),(10,11,25))
add('seq2seq-walkthrough','把「How’s the weather」走成「Today is very hot」',p('Encoder 依序讀輸入，將前面讀過的內容整理在 hidden state。Decoder 從起始符號開始，先預測 Today，再根據已經知道的輸入和前綴 Today 預測 is，接著是 very、hot。圖中的黃色方塊是重複使用同一組參數的 recurrent 模組，橫向虛線表示 hidden state 傳到下一步。')+fig(12,'Encoder 讀天氣問題，decoder 逐字產生回答','每個輸出位置都看得到輸入的表示和前面已出現的回答前綴，因此整句機率可以拆成一串條件機率。')+formula(r'p_\theta(y\mid x)=\prod_{t=1}^{T}p_\theta(y_t\mid x,y_{<t})')+p('這裡 <em>x</em> 是輸入句，<em>y</em> 是含 EOS 的回答，<em>T</em> 是回答的有效長度。每一步 softmax 輸出整個字典的機率。Greedy decoding 取機率最大的字；sampling 依機率抽字。RL 的訓練會用後者，才能比較同一題不同生成路徑得到的 reward。'),(12,13))
add('teacher-forcing','Teacher forcing：這一步猜錯，下一步仍餵正確前綴',p('原圖的正確回答是 Today／is／very／hot，但目前模型各步可能猜 Yesterday／was／so／cool。訓練第二步時，餵入的仍是正確的 Today，第三步餵 is。每一步用正確字的負 log probability 算 cross entropy，再透過 BPTT 更新共享參數。')+fig(14,'Cross entropy 的紅色標準答案與模型各步預測','紅字同時標出正確 target 和下一步的輸入。模型當下最常猜的字，與下一步實際餵入的字可以不同。')+formula(r'L_{\mathrm{XE}}=-\sum_{t=1}^{T}\log p_\theta(y_t^*\mid x,y_{<t}^*)')+p('假設四個正確字的機率依序是 0.5、0.25、0.8、0.5，整段機率是 0.05，負對數和約 2.9957；若採每個有效 token 平均，再除以 4。實際程式還會加上 EOS 的那一步。句子長短不同時，清楚指定「每句平均」或「每個有效 token 平均」，loss 的大小才有可比較的意義。'),(14))
add('special-tokens','BOS、EOS、PAD 各做一件事',table(['符號','在訓練中的位置','生成時怎麼用'],[
['BOS','放在 decoder 第一個輸入位置','啟動第一個字的預測'],
['EOS','接在每句 target 的最後','生成 EOS 就結束該句；EOS 的 log probability 仍計入 policy loss'],
['PAD','把同 batch 的句子補成相同長度','PAD 不當作回覆動作，也不計入 target loss'],
['UNK','訓練字典沒收錄的 token','保留為可生成的 token，觀察它出現多少次']],'四種符號的用途')+p('以 today is very hot 為例，decoder input 是 BOS／today／is／very／hot；target 是 today／is／very／hot／EOS。向左位移一格後，每個位置都在預測「下一個 token」。若別句較長，多出來的 target PAD 用 <code>ignore_index=PAD</code> 排除。來源 padding 也要從 attention 分母排除，讓權重加總在真實輸入與 EOS 上。')+p('本實驗每句保留 2–12 個文字 token，最多生成 13 步，讓 12 字之後有位置放 EOS。句子若在第 5 步結束，第 6 步以後的 log probability 全部乘零；這個 mask 在 batch 裡每句各自更新。'))
add('exposure-bias','開始自己接字後，模型看到的路徑就變了',p('Teacher forcing 讓模型常在正確前綴上練習。真正生成時，模型選出 was，下一步就讀 was；再選 so，後面就要沿著 Today was so 繼續。原圖因此從標準答案 Today is very hot，走成 Today was so awesome。')+fig(15,'自由生成把上一個預測字餵回 decoder','錯字或替代說法會改變後續的 hidden state；模型接下來面對的前綴，是自己選出來的。')+p('Exposure bias 指的就是這個訓練與生成的前綴分布差距。想改善它，可以在訓練中讓模型讀到自己的前綴，練習從那些狀態繼續接話。另一個問題是「最後怎麼評分」：逐字猜中參考答案，和整句回答是否合適，會引導模型做出不同選擇。接下來分別看這兩件具體工作。'),(15,18))
add('scheduled-sampling','每一步抽硬幣，混合正確字與模型選的字',p('DAD／scheduled sampling 從全 teacher forcing 開始，隨訓練進行，提高使用模型上一個預測字的機率。投影片的例子設為 0.5：第二步餵 Yesterday，第三步回到正確的 is，第四步餵模型的 so。')+fig(17,'機率 0.5 的 scheduled sampling 輸入選擇','底部刪掉的字是這次沒採用的輸入，頂端紅字仍是每個位置的監督 target。')+p('每個位置的 target 仍照原答案排列。這會帶來位置對齊問題：MIXER 論文舉例，原句是 I took a long walk，模型前面已產生 I took a walk，第五個位置的 target 仍是 walk。此時強迫它再接 walk，就偏離了目前前綴需要的下一字。')+p('筆記本的 <code>scheduled_sampling_loss</code> 實際跑了模型輸入機率 0、0.5、1，並列出 loss、抽到模型輸入的次數和 backward 結果。選字是離散操作；梯度沿著 recurrent hidden state 和各步 cross entropy 回傳，抽出的 token ID 本身當作固定輸入。'),(16,17))
add('sequence-score','整句評分，想獎勵什麼就要寫清楚',p('Cross entropy 問的是：「在這個正確前綴下，下一個參考字有多大機率？」BLEU 一類指標讀完生成句後，才比較它與參考答案的重疊。兩句都有可能自然地回答同一個問題，卻因用字不同拿到不同分數。')+p('序列層級訓練把最終分數寫成 <em>R(x,y)</em>。它可以是 n-gram 指標、固定模型評出的條件機率，也可以是你自己定義的重複懲罰。分數只要能對生成結果計算，就能透過取樣機率的梯度訓練 policy。這是原教材把 BLEU 接到 RL 的原因。')+p('先做一個可以正常訓練的 S2S，再讓它產生整句、算 reward、更新生成機率。隨機初始化的模型在龐大字典裡亂抽，很難常抽到值得獎勵的句子；預訓練讓探索從已學到的句型附近開始。'),(18,19,25,28))
add('dummy-replies','「I don’t know」怎麼變成常見答案',p('原教材 demo 列出 I am sorry、I don’t know、what do you mean 等 dummy reply。這些回答在許多對話都會出現，逐字預測模型容易學到它們很安全、很常見。若 greedy decoding 每次都沿著高機率路徑走，就可能把不同問題壓成同一種回答。')+p('助教建議先把 S2S 練好，也可以移除過度泛用或太短的回覆。要動手判斷，先數「最常見的完整回覆出現幾次」，再看那些回覆對應的輸入。在本實驗的 selected S2S，128 題 dev 有 112 題得到 i don’t know.；這個現象已經在 RL 前存在，後面的比較就從這個狀態出發。')+p('報告可以列出你刪了哪些資料類型、留下多少資料，以及同一批問題的回答是否改變。若 reward 仍偏好某些常見短句，資料清理後也可能繼續走回它們；因此下一步要讀懂 reward 的算式。'),(20,25))
add('rl-dictionary','把 decoder 翻成 RL 的 state、action 和 policy',table(['RL 名稱','在這份作業裡','一個具體例子'],[
['Agent','整個 seq2seq 模型','讀完問題並逐字產生回答'],
['State','輸入 x 加上已生成前綴 y&lt;t；RNN hidden state 表示這些內容','問題是天氣，前綴是 Today was'],
['Action','下一個 token','從字典裡選 so 或 very'],
['Policy','下一字機率分布','pθ(so｜x, Today was)'],
['Trajectory','從 BOS 走到 EOS 的整串選字','Today was so awesome EOS'],
['Reward','對生成句或各段 prefix 的評分','整句 BLEU 或 coherence 分數']],'Decoder 的 RL 對應')+fig(23,'生成句算完 reward，再更新產生各字的 policy','藍色箭頭表示取樣的字成為下一步輸入；整句 reward 回來後，調整的是這條路徑被選中的機率。')+p('原投影片把 state 簡寫成 input sentence。逐字展開時，同一個問題在 Today 後面、Today was 後面的下一字分布不同，所以完整 state 要包含已產生的前綴。投影片的 AlphaGo 圖則提供同一套直覺：觀察當下狀態、依 policy 選動作、收到 reward，再調整 policy。'),(21,22,23))
add('policy-objective','要提高的是平均 reward，不是固定一個抽樣句的分數',formula(r'J(\theta)=\mathbb E_{y\sim p_\theta(\cdot\mid x)}[R(x,y)]')+p('把同一題所有可能的回答列出來，每句有自己的 reward，也有模型給它的機率；J 就是這些 reward 的機率加權平均。訓練想讓高分回答更常被抽到。原圖用軌跡 τ 和積分表示一般 RL；文字是離散序列，這裡用求和寫得更直接。')+formula(r'J(\theta)=\sum_y p_\theta(y\mid x)\,R(x,y)')+fig(26,'期望 reward、機率梯度與 log-derivative 恆等式','Reward 固定為評分結果，θ 改變每種回答被抽中的機率。這一步先對機率微分。')+p('若你先抽好幾句，再把那些固定 reward 相加，計算圖裡就少了「參數如何影響被抽到的機率」。Policy gradient 先在完整期望上對機率微分，再改寫成可取樣估計的形式。'),(26))
add('score-function','一行 log 恆等式，把梯度變成可以抽樣的平均',formula('\\begin{gathered}p_\\theta=p_\\theta(y\\mid x),\\qquad R=R(x,y),\\\\ \\nabla_\\theta p_\\theta=p_\\theta\\nabla_\\theta\\log p_\\theta\\end{gathered}')+formula('\\begin{aligned}\\nabla_\\theta J&=\\sum_y p_\\theta R\\nabla_\\theta\\log p_\\theta\\\\ &=\\mathbb E_y[R\\nabla_\\theta\\log p_\\theta]\\end{aligned}')+fig(27,'把機率梯度改寫成期望後，用 K 條取樣軌跡取平均','抽樣分布裡已經帶有 pθ；每個抽到的樣本用 reward 乘 log probability 的梯度。')+formula('\\begin{gathered}\\ell_{kt}=\\log p_\\theta(y_t^{(k)}\\mid x,y_{<t}^{(k)}),\\\\ R_k=R(x,y^{(k)}),\\qquad g_k=\\sum_{t=1}^{T_k}\\nabla_\\theta\\ell_{kt},\\\\ \\widehat{\\nabla_\\theta J}=\\frac1K\\sum_{k=1}^{K}R_kg_k\\end{gathered}')+p('先對一整句的 log probability 拆成各 token 的和，就得到可以用 RNN 的 BPTT 計算的形式。Reward 當成固定權重；真正微分的是各步 log probability。每句包含 EOS 的決定，EOS 以後的補齊位置則排除。'),(26,27))
add('gradient-sign','Reward 比 baseline 好，就提高這次選擇的機率',formula('\\begin{gathered}\\ell_k=\\log p_\\theta(y^{(k)}\\mid x_k),\\\\ L_{\\mathrm{PG}}=-\\frac1K\\sum_k(R_k-b_k)\\ell_k\\end{gathered}')+p('Optimizer 一般做最小化，因此前面放負號。若 R−b 為正，最小化會提高這句的 log probability；若 R−b 為負，就降低這次路徑的機率。Reward 的絕對值可以全為負數，真正決定相對更新方向的是 advantage。')+p('用三個完整回答 A、B、C 算一次：機率是 (0.2, 0.5, 0.3)，reward 是 (1.0, 0.4, 0.1)。平均 reward 為 0.43。對 softmax logits 的精確梯度是 pⱼ(Rⱼ−0.43)，因此得到 (0.114, −0.015, −0.099)。A 的機率要上升，B 和 C 要下降。<code>mechanics.py</code> 同時以完整枚舉和 autograd 算出這組結果。')+code("with torch.no_grad():\n    baseline = reward(greedy_response)\nadvantage = (sample_reward - baseline).detach()\npolicy_loss = -(advantage * sampled_sequence_logprob).mean()\npolicy_loss.backward()", '最小化 policy-gradient loss 的核心步驟'),(25,27,45))
add('baseline-identity','Baseline 為什麼可以扣，條件在哪裡',p('固定一個 state，讓 b 隨 state 改變，但對當前取樣動作保持相同。它對期望梯度的貢獻為：')+formula('\\begin{gathered}q_a=p_\\theta(a\\mid s),\\\\ \\sum_a q_ab(s)\\nabla_\\theta\\log q_a\\\\ =b(s)\\nabla_\\theta\\sum_a q_a=0\\end{gathered}')+p('所以扣掉這種 baseline，期望更新方向維持原樣，單次抽樣的波動則會改變。逐句 REINFORCE 可以用同題的一個 baseline；逐字方法可以用依前綴計算的 bₜ。實作時把 baseline 從 policy loss 的微分路徑切開，讓它在這一步扮演控制抽樣波動的數值。')+p('前面 state 裡包含輸入與既有前綴；「與當前動作無關」指的是在這個 state 固定後，baseline 不因這次抽到了哪個候選而改變。若讓 baseline 使用這次抽樣本身，推導就要把這個依賴納入。'),(25,45))
add('baseline-choices','常數、其他樣本平均、greedy 回覆，各怎麼用',table(['投影片選項','計算方式','實作時看哪裡'],[
['Constant','預先選定一個 scalar','reward 尺度改了，常數也要重新考慮'],
['Average','其他抽樣 reward 的平均','對每個樣本排除它自己；同題多個獨立樣本可用 leave-one-out'],
['Argmax','同題每步取 argmax，完整生成後計算 reward','它是 greedy 整句的分數；當前 sampled 回覆與它比較'],
['學習式 baseline','由輸入或前綴預測未來 reward','以回報做 regression，policy loss 使用 detach 後的預測值']],'原作業的 baseline 選項與論文補充')+p('若同一題獨立抽 K 句，直接把包含自己的 batch mean 當 baseline，平均梯度會縮成原本的 (K−1)/K。K=2 的枚舉例子得到 (0.057, −0.0075, −0.0495)；改用另一句的 reward，期望恢復 (0.114, −0.015, −0.099)。這也是投影片寫「other rewards」時值得保留的細節。')+p('完整跟做選的是 argmax baseline：同一個現行模型、同一題、相同最大長度，以 greedy 生成得到 b，再獨立抽樣得到 R。它會隨模型更新而改變，該次 loss 仍把 b 當固定數字。'),(45))
add('baseline-numbers','看 variance 的數字，就知道 baseline 改了哪一部分',plot('baseline-variance','四種常數 baseline 的梯度變異與相同的期望梯度','同一個三答案例子，baseline 從 0 換到 0.43，梯度各座標的 variance 總和從 0.205718 降到 0.066312；右圖的期望更新方向維持相同。')+table(['Baseline','梯度 variance 總和'],[['0','0.205718'],['0.4','0.068598'],['平均 reward 0.43','0.066312'],['這個 logits 參數化下的最佳常數 0.476452','0.064974']],'完整枚舉的 baseline 結果')+p('「最佳」在這裡指最小化梯度座標 variance 總和。它會依參數化和 score gradient 的大小改變，所以最佳常數不一定正好等於平均 reward。這個例子把公式算到數字，讓你能分清楚：baseline 改變抽樣估計的波動；想讓模型更喜歡有內容的回答，要改的是 reward 的定義。'))

add('reward-menu','作業給你的 reward 菜單，從可計算的目標開始選',p('助教列了 BLEU、CIDEr、Meteor、ROUGE-L、sequence probability，以及自己設計的規則。前四種都要拿生成句和參考文字比較；sequence probability 則可交給固定的語言或對話模型評分。想懲罰重複、鼓勵特定長度，也可以把規則寫成 reward 項。')+fig(32,'生成完整句後，把候選與參考答案送進評分器','圖中評分器標成 CIDEr，頁面文字以 BLEU 為例；共同流程是先生成整句，再得到一個 scalar reward。')+p('選定評分方式後，要固定 tokenization、大小寫、標點、參考答案數量、平滑方式，以及先逐句算再平均或先彙總語料計算。這些選擇都會改變短句拿到的分數。後面的實驗會把其中一套規則完整寫出來，讓每個數字都能從原句算回去。'),(31,32))
add('bleu-worked','把跟做的 BLEU-2 算到每個分子與分母',p('令候選句長度為 c、參考長度為 r。對 n=1 和 n=2，先把候選 n-gram 數量和參考數量比對，每種 n-gram 的命中數最多計到參考出現次數；這叫 clipped count。跟做使用：')+formula('\\begin{gathered}\\widetilde p_n=\\frac{\\mathrm{matched}_n+1}{\\mathrm{total}_n+1},\\\\ \\mathrm{BP}=\\exp\\!\\left(\\min(0,1-r/c)\\right)\\end{gathered}')+formula(r'R=\mathrm{BP}\sqrt{\widetilde p_1\widetilde p_2}')+p('參考是 today is very hot，候選是 today was so awesome：四個 unigram 命中 today 一個，三個 bigram 沒命中，長度相同，所以 BP=1，分數為 √((1+1)/(4+1) × (0+1)/(3+1))=0.316228。若候選完全不重疊、同樣四個字，分數仍為 √(1/5×1/4)=0.223607。')+table(['候選句','跟做 BLEU-2','為什麼'],[
['today is very hot','1.000000','每個 n-gram 都命中，長度相同'],
['today was so awesome','0.316228','一個 unigram 命中，bigram 由平滑得到非零值'],
['i do not know','0.223607','沒有命中，add-one 仍提供非零值'],
['today','0.049787','短句的 BP=exp(−3)；本實作無 bigram 時平滑 precision 為 1']],'同一參考答案的四種回覆')+p('本實驗是句子層級 BLEU-2，再平均 128 題；MIXER 原論文的翻譯評估採 corpus BLEU-4。讀結果時把指標全名和設定一起保留。聊天的一個問題常有多種可接受回覆，所以實驗也同時列出實際回覆、重複次數和 distinct ratio。'),(18,19,31,32))
add('ease-of-answering','Ease of answering：希望你說完後，對方還接得下去',p('先手動列出一小組 dull replies，例如 I have no idea。現在模型提出回答 a，我們把 a 當成下一輪輸入，讓一個預訓練 seq2seq 評分：它接著說出每句 dull reply 的機率有多大？這些機率越低，ease-of-answering reward 越高。')+formula('\\begin{gathered}r_1(a)=\\\\ -\\frac1{|S|}\\sum_{s\\in S}\\frac1{|s|}\\log p_{\\mathrm{S2S}}(s\\mid a)\\end{gathered}')+fig(24,'Ease of answering 與 semantic coherence 的 reward 公式','第一項讀的是「回答 a 之後接出 dull reply s」的機率；第二項讀的是「目前上下文接出 a」的機率。兩個條件方向不同。')+p('S 是 dull reply 清單，|S| 是清單有幾句，|s| 是那一句有幾個 token。投影片沿用 N 的大小寫分別標示這兩種長度，這裡直接寫集合大小與句長，計算時更容易對齊。')+p('兩句 dull reply 的機率為 0.25、0.0625，長度是 2、4，則 r₁=−½(log0.25/2+log0.0625/4)=0.693147。假如模型對兩句 dull reply 都更不容易接出來，這個 reward 就會上升。這是在獎勵「讓下一輪有更多可聊的方向」，與單純把自己的 a 從禁用句清單刪除，是不同的計算位置。'),(24))
add('semantic-coherence','Semantic coherence：回覆要接得上眼前的話',p('投影片採用的 coherence 是：用預訓練 seq2seq 計算回答 a 在前文下的 log probability，再除以回答長度。高機率的自然接續有較高分，離譜、語法混亂的序列則通常得到較低分。固定評分模型後，policy 才有一把穩定的尺。')+formula(r'r_3^{\mathrm{slide}}=\frac1{|a|}\log p_{\mathrm{S2S}}(a\mid q_i,p_i)')+p('投影片的 pᵢ、qᵢ 來自引用論文的兩個前文回合；HW4 的單回合版本可以把條件改成當前輸入 x，重新訓練相符的評分模型。若 forward log probability 是 −6、回答長度是 3，這一項就是 −2。機率的 log 常為負，因此「較高」是更靠近零。')+p('引用的 <a href="https://arxiv.org/abs/1606.01541">Li 等人 EMNLP 2016 論文</a> §3.4 還加上 backward term：由回答 a 去預測上一句 qᵢ，評估回答保留了多少前文資訊。Backward model 用來源、目標對調的資料訓練。')+formula('\\begin{aligned}r_3^{\\mathrm{paper}}={}&\\frac{\\log p_{\\mathrm{S2S}}(a\\mid q_i,p_i)}{|a|}\\\\ &+\\frac{\\log p_{\\mathrm{back}}(q_i\\mid a)}{|q_i|}\\end{aligned}')+p('若 backward log probability 是 −8、前文長度是 4，完整論文版本就得到 −2−2=−4。投影片保留 forward 項，論文版本使用兩個方向；動手實作時，依你採用的版本列出公式與模型。'),(24,33))
add('reward-combination','把容易接話和接得合理放在同一個 reward 裡',p('HW4 投影片把 ease of answering 和 coherence 做線性組合。你可以寫 R=λ₁r₁+λ₃r₃，在 dev 上觀察調整權重後的實際句子。兩個項目會有拉扯：只強調「不要引出 dull reply」，模型可能偏向陌生或跳題的說法；加上 coherence，則會鼓勵它保留自然的上下文關聯。')+p('Li 論文還研究 information flow：比較同一位 agent 相鄰兩次發言的 encoder 表示，降低重複內容的報酬。論文使用 −log cosine similarity，並以 (0.25, 0.25, 0.5) 組合 ease、information flow、coherence。若採這個 log-cosine 公式，程式需讓取 log 的值位於正數定義域。這是該多回合研究的設定；HW4 的 reward 投影片列的是兩項組合，作業也開放自己選 reward。')+p('先記錄各分項的分布再調權重，會比盯著總分更有用。例如一項從 −10 到 −2，另一項只從 0.5 到 0.7，兩者即使乘相同係數，對更新的影響也會差很多。完整跟做選 BLEU-2 作為一個容易逐項重算的 reward，讓我們直接觀察它偏好什麼回答。'),(24,30,31,33))
add('monte-carlo','想評估某個前綴，就從那裡接完好幾次',p('整句只抽一次，得到的是那一條後續路徑的 reward。若要知道「選出這個字之後，平均來說會走到多好的句子」，就固定輸入和已生成 prefix，讓後半段重新抽 N 次，再取平均。')+fig(34,'在每個時間步固定前綴，再用 Monte Carlo 估計後續 reward','已生成的字保留，尚未生成的後綴反覆取樣。評分的位置不同，就會得到不同的 Q 估計。')+formula('\\begin{gathered}R_n=R\\!\\left(x,y_{1:t},\\widetilde y_{t+1:T}^{(n)}\\right),\\\\ \\widehat Q(s_t,a_t)=\\frac1N\\sum_{n=1}^{N}R_n\\end{gathered}')+p('例如前綴是 Today，八次續寫得到八個整句分數；平均後，這個數字就能替 Today 那一步提供權重。走到 Today was 時再從新前綴續寫。到 EOS 已經有完整句，直接使用終局分數。N 增加會花更多生成成本，但能把同一前綴的後續隨機性平均掉。'),(34))
nb_run=json.loads((EXP/'outputs/notebook-run.json').read_text(encoding='utf8'))
roll=nb_run['rollouts']
add('rollout-run','同一題固定 i 或 what，實際續寫八次',p('筆記本拿第一筆 dev 問題「The night before the shooting.」，參考回覆是「How was she?」。固定第一個字 i 或 what，然後從 selected S2S 的 policy 各續寫八次，最多生成 13 步。')+table(['固定前綴','後綴抽樣數','八次平均 reward'],[[html.escape(' '.join(v['prefix'])),str(v['n']),f"{v['estimated_q']:.6f}"] for v in roll],'實際 Monte Carlo rollout')+p('i 的八次 reward 約落在 0.149–0.293，what 約落在 0.080–0.316。個別句子的分數差距，比兩組平均的差距大。你可以改 N 或 seed，觀察同一 prefix 的估計怎麼變。完整八句、各句 reward 與 prefix 都保留在 <a href="experiments/mlds2017-hw4-chatbot/outputs/notebook-run.json">notebook-run.json</a>。')+code("prefix_ids = [vocab.index('what')]\nrollout = rollout_prefix(\n    model, x, lengths, prefix_ids,\n    vocab, reference_tokens, n=8\n)\nprint(rollout['rewards'])\nprint(rollout['estimated_q'])",'固定前綴的 Monte Carlo 續寫'))
add('mixer-overview','MIXER：先學短尾巴，再讓模型接管整句',p('MIXER 全名是 Mixed Incremental Cross-Entropy REINFORCE。它先用 cross entropy 預訓練，再把每句切成兩段：前 s 步用正確前綴和 XENT，後面的 T−s 步由模型取樣，用最終 reward 做 REINFORCE。每訓練一段時間，縮短 s，讓模型負責更長的尾巴。')+fig(36,'MIXER 的預訓練與逐段縮短 XENT 前綴演算法','先以完整正確序列學出可用的 policy，再逐步增加自行生成的範圍。')+fig(37,'MIXER 同時使用前綴 XENT 和後段整句 reward','整句 BLEU 讀完生成結果後才算；前綴仍能從明確的正確字得到監督。')+p('要讀這張圖，可以先問「這一步輸入從哪裡來」，再問「這一步 loss 用什麼」。兩段都會透過 recurrent state 影響後面的生成；在實作的 local surrogate loss 裡，前段有 XE，後段有 reward 加權的 sampled log probability。'),(35,36,37))
add('mixer-index','用五個 target 位置，手動排一次 MIXER schedule',table(['Teacher target 數 s','Cross entropy 的位置','REINFORCE 的位置'],[
['5','today、is、very、hot、EOS','尚無'],
['3','today、is、very','hot、EOS'],
['1','today','is、very、hot、EOS'],
['0','尚無','today、is、very、hot、EOS']],'BOS 不計入 target 位置的示意排程')+p('這張表把 BOS 排除在 target 位置之外，所以最後 s=0。原論文把起始符號列為序列第一個位置，偽碼下限寫 s=1。抄程式時先選好索引定義，就能看清最後是否已讓所有回答 token 自行產生。')+p('在自選的 surrogate loss 尺度下，可寫成下面這個形式。前半項只計 teacher 區域，後半項只加總 sampled 區域的 log probability；R 仍是完整生成句的分數。')+formula('\\begin{gathered}L_{\\mathrm{mix}}=\\\\ -\\sum_{t\\le s}\\log p_\\theta(y_t^*\\mid x,y_{<t}^*)\\\\ -\\sum_{t>s}(R-b)\\log p_\\theta(\\hat y_t\\mid x,\\tilde y_{<t})\\end{gathered}')+p('兩段前綴的交界、EOS 停止和 PAD mask 都已寫進 <code>advanced.py</code>。實際小批次最長 target 是 10，所以筆記本跑的是 s=10、3、1、0；每組從同一份 S2S 權重開始，真的完成 backward、gradient clipping 和一次 optimizer step。全 teacher 區域時 sampled log probability 為 0，整句由模型取樣時 XE 區域為空。'),(36,37))
add('value-functions','V 問現在這裡好不好，Q 問接下來選這個字好不好',p('先把整句回報拆成每步 reward：R(ŷ,Y)=Σₜrₜ。最簡單的做法是前面各步 r=0，最後一步給整句分數；也可以用後面介紹的 reward shaping 把訊號分散到每個 prefix。')+fig(39,'Return、prefix value 與 candidate-token action value 的定義','V 在固定前綴後平均未來結果；Q 先固定下一個候選字 a，再平均後續結果。')+formula(r'V(s_t)=\sum_a\pi_\theta(a\mid s_t)Q(s_t,a)')+p('例如下一字選項的 policy 是 (0.7, 0.3)，critic 評出的 Q 是 (0.3, 0.9)，那麼 V=0.7×0.3+0.3×0.9=0.48。第二個字雖然目前較少被選，critic 卻預期它帶來更高 reward；actor 的更新就會往第二個字移動。'),(38,39))
add('actor-critic','Actor 選字，critic 估計選下去的報酬',p('Monte Carlo 每次都要把尾巴重新生成好幾遍。Actor–critic 改成訓練另一個網路，輸入目前的前綴，直接輸出每個候選字的預期後續回報 Q̂。Actor 依這些分數更新下一字機率；critic 則用實際 reward 與下一步估計值持續練準。')+fig(40,'Actor 讀輸入 X，critic 讀標準答案 Y 並回傳各步 Q','右邊的 encoder 讀的是訓練標準答案；decoder 跟著 actor 已生成的字走，評估它下一步可以選哪些字。虛線是可選的 actor hidden state 輸入。')+p('這裡引用 Bahdanau 等人的 <a href="https://arxiv.org/abs/1607.07086v3">An Actor-Critic Algorithm for Sequence Prediction</a>。Critic 在訓練時看得到標準答案 Y，因為任務分數 R(ŷ,Y) 本來就靠它計算。推論產生回覆時使用 actor；訓練用的答案資訊留在 critic 的評分工作裡。')+p('投影片用 GAN 幫助類比兩個網路互相提供訊號。這個 critic 的訓練目標是預測 task reward 的 Q 值；GAN discriminator 的訓練目標則是區分真實與生成資料。看雙網路圖時，先看各自的 loss，角色就清楚了。'),(35,38,40))
add('all-action-gradient','把所有候選字加起來，梯度就用機率本身',formula('\\begin{gathered}\\pi_{kta}=\\pi_\\theta(a\\mid s_t^{(k)}),\\\\ q_{kta}=\\widehat Q_\\phi(s_t^{(k)},a),\\\\ \\nabla_\\theta J\\approx\\frac1M\\sum_{k=1}^{M}\\sum_t\\sum_{a\\in\\mathcal A}q_{kta}\\nabla_\\theta\\pi_{kta}\\end{gathered}')+p('這個寫法在每個已取樣的 prefix 上，對字典所有 action 求和，所以內層是 ∇π。REINFORCE 只抽一個 action，抽樣時已經帶有 π 的權重，才寫成 ∇logπ。若把「全 action 求和」直接換成 log probability 而沒乘 π，就會改變梯度。')+p('原投影片的 M 筆樣本外層寫總和；這裡用 1/M 寫成平均，方便讓 batch 大小改變時尺度一致。當 Q 為精確值，這是 policy gradient 的另一個估計方式；實際使用學出來的 Q̂，其預測誤差會進入 actor 更新。')+p('延續 π=(0.7,0.3)、Q=(0.3,0.9) 的例子，V=0.48。對 logits 的梯度是 πⱼ(Qⱼ−V)，得到 (−0.126,+0.126)。程式把 Q 當固定權重，最小化 −Σₐπ(a｜s)Q̂(s,a)，再另外訓練 critic。'),(40))
add('td-target','Critic 的 target：眼前 reward 加上下一步期望',p('Temporal-difference learning 用一次轉移就建立 target。選完 ŷₜ、得到 rₜ 後，下一個 state 是更新過的 prefix。把下一個 state 的各 action Q 值，按下一步 policy 加權平均，再加上 rₜ。本課的有限序列使用未折扣回報：')+formula("\\begin{gathered}\\pi'_a=\\pi_{\\theta'}(a\\mid s_{t+1}),\\\\ Q'_a=\\widehat Q_{\\phi'}(s_{t+1},a),\\\\ q_t=r_t+\\sum_a\\pi'_aQ'_a\\end{gathered}")+fig(41,'TD target、Monte Carlo return 與目標網路','TD 讀下一個 prefix 的 Q；Monte Carlo 則真的把後續走完，累加觀察到的 reward。')+p('算一次：rₜ=0.1，下一步 policy=(0.6,0.4)，target critic Q=(0.8,0.2)，因此 qₜ=0.1+0.6×0.8+0.4×0.2=0.66。目前 Q̂=0.45，平方誤差為 (0.45−0.66)²=0.0441，對目前 Q̂ 的梯度是 −0.42，梯度下降會把 Q̂ 往上推。')+p('到 EOS 或設定的終止位置，未來回報設為 0，target 剩當步 reward。計算 critic loss 時，target qₜ 用 no_grad／detach 固定；正在被調整的是 Q̂φ(sₜ,ŷₜ)。Monte Carlo target 則是從這一步到最後實際收到的 reward 總和。'),(41))
add('target-networks','讓評分目標慢一點動，避免兩個網路互相追著跑',p('Actor 改變會改變句子分布，critic 改變又會改變 actor 的更新方向。論文用 delayed actor 產生訓練樣本，用 target critic 建立 TD target；兩者都慢慢追上正在學習的網路。')+formula('\\begin{gathered}\\theta^{\\prime}\\leftarrow\\tau_\\theta\\theta+(1-\\tau_\\theta)\\theta^{\\prime},\\\\ \\phi^{\\prime}\\leftarrow\\tau_\\phi\\phi+(1-\\tau_\\phi)\\phi^{\\prime}\\end{gathered}')+p('例如 target 參數原本 0.4，現在訓練參數是 1.0，更新率 τ=0.1，就得到 0.46。這裡的 τ 是目標權重更新率；它和 reward discount 的工作不同。本課公式使用未折扣的有限序列回報。')+p('完整步驟是：用 delayed actor 抽樣；用 delayed actor 與 target critic 算固定 target；更新 live critic；更新 live actor；最後才緩慢更新兩份 target。原投影片提到 DDPG，是在對照這類 target-network 技巧的使用方式。'),(41,43))
add('rare-action-values','字典很大時，少被抽到的字也可能被亂打高分',p('某個罕見字很少出現在 sampled trajectory，critic 對它拿到的訓練訊號就少。如果它恰好被估得很高，對所有 action 求和的 actor 更新仍會看到這個高分，開始把機率移過去。論文因此在 critic loss 裡加入各 action Q 值相對平均的平方差：')+formula('\\begin{gathered}\\bar Q_t=\\frac1{|\\mathcal A|}\\sum_b\\widehat Q(s_t,b),\\\\ C_t=\\sum_a\\left(\\widehat Q(s_t,a)-\\bar Q_t\\right)^2\\end{gathered}')+fig(42,'Critic 的 value penalty 與 prefix reward shaping','上半部讓各候選的 Q 值不要無限制偏離平均；下半部把完整分數改寫成逐步差值。')+p('若三個 Q 是 (0.2,0.3,4.0)，平均為 1.5，C=(−1.3)²+(−1.2)²+2.5²=9.38。這個 penalty 對所有 action 生效，會把它們往平均拉；TD loss 則提供哪些差異有實際 reward 支持。λC 越大，縮小差異的力量越強。'),(42))
add('reward-shaping','前綴多了一個字，分數增加多少就給多少',p('只在句尾給分，critic 在前面要推測很遠。Reward shaping 先對每個 prefix 算分，然後把相鄰 prefix 的分數差當作這一步 reward。')+formula(r'r_t=R(\hat y_{1:t},Y)-R(\hat y_{1:t-1},Y)')+plot('reward-shaping','前綴分數折線與每步相鄰差值','分數 0、0.2、0.15、0.6、0.7 變成四個 reward：0.2、−0.05、0.45、0.1，總和仍是 0.7。')+p('中間有一步得到負 reward，意思是新加的 token 讓目前 prefix 的分數下降。把所有差值加起來，中間項互相消掉；空前綴分數設為 0 時，總和就等於完整句分數。這個 telescoping 關係適用於這裡的未折扣設定與固定終止規則。')+p('實作要保留空前綴、每個真實生成位置和終止位置的評分約定。若途中又插入新的長度懲罰或 discount，就把整個 return 重新寫出來，確認你想優化的總分。'),(39,42))
add('actor-critic-loop','把 actor–critic 演算法逐行接起來',fig(43,'Actor–critic 的樣本、TD target、雙網路更新與 soft update','讀這張圖時，先找四組參數：actor θ、critic φ，以及延遲版本 θ′、φ′。每行更新哪一組，就知道梯度該往哪裡走。')+'<ol><li>取一筆訓練資料 (X,Y)，用 delayed actor 生成 Ŷ。</li><li>逐步算 reward，並用下一個 prefix 的 target Q 建立 qₜ；終止後未來值為 0。</li><li>最小化 Σₜ(Q̂φ(sₜ,ŷₜ)−qₜ)²，再加上 ΣₜλC Cₜ，更新 critic。</li><li>把 critic 分數固定，對 actor 做全 action 的 policy-gradient 更新。若加入監督項，再加 λXE L<sub>XE</sub>。</li><li>用小更新率讓 delayed actor 與 target critic 追上 live 網路，繼續下一批資料。</li></ol>'+p('原圖 Algorithm 1 的附加監督項印成 ∂p/∂θ，論文正文則稱它為 log-likelihood gradient。若實作的是正文所述的 MLE 混合項，使用 ∂logp/∂θ，也就是最小化 cross entropy；兩個微分會差一個機率因子。這份跟做的混合項明確採 0.2×cross entropy，程式和公式保持同一個定義。'),(43))
add('pretrain-order','先練 actor，再讓 critic 學會評它的回覆',fig(44,'完整 actor–critic 的三階段預訓練順序','Actor 先學會產生有結構的序列；critic 再以固定 actor 的樣本練習預測回報，最後兩者一起更新。')+p('若兩個網路都隨機初始化，actor 多半產生低分亂句，critic 的分數也沒有可用意義。原論文因此先以 teacher forcing 預訓練 actor，再固定 actor，用它產生的樣本預訓練 critic，等 critic 的 TD 誤差進入穩定階段，才開始聯合更新。')+p('一個好用的除錯順序也可以照這個切：先看 S2S 能否在少量資料上降低 XE；再讓固定 actor 的 critic target 與預測值對上；最後觀察聯合訓練後，分數高的字是否真的更常被選。這樣每次只在一個明確的計算關係上找問題。'),(25,44))
add('methods-together','現在把幾種方法放回同一個生成流程',table(['方法','訓練時讀什麼前綴','更新訊號','額外工作'],[
['Teacher forcing','正確答案前綴','每步正確字的 cross entropy','資料對齊與有效位置 mask'],
['Scheduled sampling','正確與模型前綴混合','每步原答案同位置的 XE','模型輸入機率的 schedule'],
['REINFORCE','模型取樣前綴','整句 reward 減 baseline','保留 sampled token 的 log probability'],
['Monte Carlo rollout','固定當前 prefix，再抽後綴','多次完成句的平均 reward','每個 prefix 的 N 次續寫'],
['MIXER','前段正確、後段取樣','前段 XE 加後段 REINFORCE','逐段縮短 teacher prefix'],
['Actor–critic','actor 取樣前綴','critic 對候選 action 的 Q','critic、TD target、目標網路、預訓練']],'同一個 decoder 的六種訓練方式')+p('要先把 HW4 做起來，走 S2S→整句 REINFORCE＋greedy baseline 很直接。你會遇到的每個張量都已在上面出現：輸入、前綴、log probability、reward、baseline、mask。接著再把 rollout、MIXER 或 critic 加在「如何估計每步權重」的位置，就能清楚比較它們改了哪裡。'),(19,22,30,34,35,36,38,45))

add('download-start','先打開能跑的完整包',p('<a href="experiments/mlds2017-hw4-follow-along.zip" download>下載完整跟做 ZIP</a>，解壓後開啟 <a href="experiments/mlds2017-hw4-chatbot/follow-along.ipynb" download>已執行的 follow-along.ipynb</a>。ZIP 含程式、4,352 組選定對話、四份訓練權重、完整紀錄、圖表與三種模式的 sample output。')+code("python -m pip install -r requirements.txt\npython generate.py BEST sample_input.txt sample_output_BEST.txt\npython mechanics.py",'安裝依賴並產生範例回覆')+p('用 VS Code 或 Jupyter 開啟筆記本，依序跑資料、梯度、scheduled sampling、MIXER、rollout、完整 test 評估與命令列輸出。完整訓練可執行下一個指令，把新結果另存到 rerun。')+code("python train.py --epochs 30 --rl-steps 300 --output rerun",'重新執行完整 S2S 與 RL 訓練')+p('本教材跟做環境為 Python 3.12.14、PyTorch 2.15.0+cpu，使用 2 個 CPU threads；這次完整訓練與評估紀錄為 148.844 秒。2017 正式作業指定 Python＋TensorFlow r1.0，歷史格式與配分列在本文後段。'))
add('data-run','這次實際訓練用了哪些電影對話',table(['步驟','筆數或設定'],[
['讀入 movie_lines.txt','304,713 句'],
['依 conversation 展開相鄰配對','221,616 組'],
['兩句各保留 2–12 tokens，再套用字元條件','94,902 組，來自 616 部有合格配對的電影'],
['切分單位','電影；dev 60 部、test 60 部、train 496 部'],
['固定抽取資料','train 4,096 組、dev 128 組、test 128 組'],
['字典','2,000 個 train 常見詞加 PAD／BOS／EOS／UNK，共 2,004'],
['隨機種子','20170519；先洗牌電影，再洗牌各 split 的配對']],'完整資料處理結果')+p('文字先移除 HTML 標記，再做 NFKD、轉 ASCII、小寫化；regex 保留英文字、內部 apostrophe、數字與 . ! ? ,。長度以處理後 token 計，標點也占一格。配對至少要含一個英文字 token。這些是本跟做採用的縮小實驗規則，原作業開放自行收集與處理資料。')+p('原 Cornell README 描述 617 部電影、304,713 句，並以自身統計單位列出 220,579 conversational exchanges；上表的 221,616 是此程式實際逐段展開相鄰 line ID 的計數。資料包保留原 README 和本次 counts，可各自回查。')+p('原始電影 ID 的 train/dev/test 交集皆為 0。切分後才用 train 建字典，dev 的回覆 OOV token 比例約 10.54%，test 約 9.20%。這些原詞會在模型 target 裡映射成 UNK，但 BLEU 比較時仍使用原始 token，所以一個 UNK 會失去原詞的精確匹配。'))
add('model-run','88 萬個參數的 GRU，張量怎麼流過去',table(['位置','本實驗張量與設定'],[
['Embedding','字典 2,004 × 維度 96'],
['Encoder','單層 GRU，hidden 128；依真實長度 pack'],
['Encoder memory','每個來源位置留下 128 維向量'],
['Decoder','單層 GRU，hidden 128；初始狀態接 encoder 最後 state'],
['Attention','decoder state 與各 memory 做 dot product；排除來源 PAD 後 softmax'],
['輸出層','128 維 decoder state 和 128 維 context 串接，線性映射到 2,004 logits'],
['參數總數','880,980，全部由隨機初始化開始']],'跟做模型架構')+formula('\\begin{gathered}e_{t,j}=h_t^\\top m_j,\\\\ \\alpha_{t,j}=\\mathrm{softmax}_j(e_{t,j}),\\\\ c_t=\\sum_j\\alpha_{t,j}m_j\\end{gathered}')+p('輸出層讀 [hₜ;cₜ]，得到下一字 logits。這份小模型把 attention context 用在輸出層，recurrent decoder 的下一步仍讀 token embedding 與自己的 hidden state。讀程式時對照 <code>encode</code>、<code>attend</code>、<code>teacher_logits</code> 三個方法，就能把圖與 shape 接起來。')+p('第一個四題 batch 的 source shape 是 (4,9)，target 是 (4,10)，logits 是 (4,10,2004)。初始 XE 約 7.61143，backward 的梯度皆為有限數；每個 attention row 的加總約為 1。這些都由已執行筆記本重新計算。'))
add('supervised-run','S2S 訓練：loss 持續降，dev 的故事卻開始分岔',p('S2S 用 batch size 64、Adam learning rate 0.001，訓練 30 epochs；4,096 題剛好每個 epoch 64 batches，共 1,920 次更新。每次更新做 gradient norm clipping=5。每個 epoch 用固定 128 題 dev 做 greedy decoding，再依 mean sentence BLEU-2 保存 checkpoint。')+plot('supervised-training','三十個 S2S epochs 的 XE、dev NLL、BLEU 與回覆集中程度','虛線是依 dev BLEU 選出的 epoch 4。後面訓練 XE 繼續降低，dev NLL 卻上升；回答種類增加，最常見回覆的次數下降。')+p('Epoch 4 的 dev BLEU-2=0.178754，整段最高，因此存成 s2s.pt。Epoch 30 的 train batch-mean XE 已降到 1.044868，dev NLL 卻到 4.721914；這表示模型對 train 的正確字更有把握，對未見電影的正確回覆則更難給出高機率。')+p('圖中 training XE 是訓練過程各 batch 的 token-mean loss 再平均；dev NLL 是固定 epoch 結束後，以所有有效 dev target token 加權的平均。它們讀的是不同資料與時間點，圖用來觀察趨勢。選模另依事先指定的 dev BLEU 執行，最終 epoch 另存為 s2s-last.pt。'))
add('rl-run','RL 訓練的一個 batch，真的做了哪些事',p('完整 RL 從 selected S2S epoch 4 開始，Adam learning rate 0.0002，batch size 16，共 300 次更新。每個 batch 從 train 有放回抽題，對同一批輸入分別產生 greedy 回覆和 sampled 回覆。')+code("with torch.no_grad():\n    greedy, _, _ = model.generate(x, lengths, sample=False)\n    baseline = score_each(greedy, references)\nsampled, logp, _ = model.generate(x, lengths, sample=True)\nrewards = score_each(sampled.detach(), references)\nadvantage = (rewards - baseline).detach()\npolicy_loss = -(advantage * logp).mean()\nxent = model.xent(x, lengths, target)\nloss = policy_loss + 0.2 * xent\noptimizer.zero_grad()\nloss.backward()\ntorch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)\noptimizer.step()", '本次完整訓練的 policy-gradient 更新結構')+p('這裡的 <code>score_each</code> 對每句呼叫本文定義的 BLEU-2；完整檔案 <code>train.py</code> 將它寫成逐句 list comprehension。<code>logp</code> 是每句有效 sampled token 的 log probability 總和，含 EOS。PAD 與 BOS 在生成 policy 中被排除，之後才建立 Categorical distribution，讓 log probability 對上實際取樣分布。')+p('監督項係數 0.2 固定，持續提供正確 target 的訊號。這條完整訓練路線是整句 REINFORCE＋greedy baseline＋XE；MIXER 的前綴排程另在筆記本以四組小批次實際更新，actor–critic 的梯度、TD 和 shaping 則用可精算的數值例子跟做。'))
add('rl-curves','BLEU 回升時，常見回答也重新集中',plot('rl-training','三百次 RL 更新中的 dev BLEU、distinct-2 與最常見回覆次數','Step 0 是 selected S2S。中段回覆曾較分散，後段又集中到 i don’t know.；最高 dev BLEU 出現在 step 275。')+p('RL 第 75 步時，dev 最常見回覆出現 56 次；到第 275 步升為 119 次，第 300 步升為 124 次。相對地，BLEU 在中段下降後又回升，最高值 0.181985 出現在 step 275，所以 rl.pt 保存這一步，rl-last.pt 保存第 300 步。')+p('這段曲線值得和前面 reward 算例一起看：四字回覆即使只重疊常見詞或標點，也可能得到非零平滑分數。模型沿著這個評分方式更新，回答內容和回覆集中程度就需要一起閱讀。想改進後續實驗，可以先找出哪些問題一直被同一句回答，再檢查 reward 對替代回覆的排名。'))
metric_rows=[]
for label,m in [('S2S epoch 4',results['S2S']['test']['metrics']),('RL step 275',results['RL']['test']['metrics']),
                ('S2S epoch 30',json.loads((EXP/'outputs/s2s-last-test.json').read_text())['metrics']),
                ('RL step 300',json.loads((EXP/'outputs/rl-last-test.json').read_text())['metrics'])]:
    metric_rows.append([label,f"{m['mean_sentence_bleu2']:.6f}",f"{m['perplexity']:.4f}",str(m['unique_replies']),str(m['largest_reply_count']),f"{m['distinct2']:.6f}"])
add('heldout-results','四份權重放到同一批未見電影，比較才看得清楚',table(['Checkpoint','BLEU-2','Perplexity','回覆種類','最常見回覆次數','Distinct-2'],metric_rows,'128 題 test 的實際結果')+plot('checkpoint-comparison','Selected 與 final checkpoints 的測試 BLEU、perplexity、回覆種類','BLEU、正確字的機率和生成多樣性，會選出不同的行為。四份權重都保留，方便查看每一題。')+p('S2S 與 RL 的 BEST 依 <strong>dev</strong> 決定：0.181985 高於 0.178754，所以 BEST 指向 RL step 275。Test 評估是在這個決定之後進行。第 300 步 test BLEU 比第 275 步高，保存的 BEST 決策仍沿用 dev 的選擇。')+p('Perplexity 是 exp(有效 target token 的平均 NLL)，使用 teacher-forced 參考前綴。Distinct-2 是這批生成回覆中「不同 bigram 數／所有 bigram 出現次數」，各句的 bigram 分開計算，不跨句連接。回覆種類則直接數不同完整字串。本表的最後兩列用來觀察訓練尾端狀態，選定模型仍是前兩列。'))
example_rows=[]
for a,b in list(zip(results['S2S']['test']['outputs'],results['RL']['test']['outputs']))[:8]:
    example_rows.append([html.escape(a['input_id']+' · '+a['input']),html.escape(a['reference']),html.escape(a['hypothesis']),html.escape(b['hypothesis'])])
add('read-generated-answers','直接讀連續八題，就能看到模型的習慣',table(['輸入','資料中的下一句','S2S','RL'],example_rows,'Test 清單前八題，依原順序列出')+p('這八題從 test 清單開頭連續取出，沒有挑成功案例。它們涵蓋短問句、人物狀況和帶劇情的發言，兩個 selected 模型大多仍回 i don’t know.。讀者可以把這張表與 106/128、119/128 的完整統計接起來。')+p('在 <a href="experiments/mlds2017-hw4-chatbot/outputs/results.json">results.json</a> 裡，每題還有 movie ID、input/reply line ID、原文、生成 tokens 和個別 BLEU。筆記本會列出兩個 checkpoint 回答不同的前幾題，讓你繼續看「分數的改變到底發生在哪些輸入」。'))
add('attention-real','Attention 的每列加總是 1，接著還要看它看哪裡',plot('attention-example','輸入 Very. 時各生成 token 對來源位置的 attention','模型對 Very. 產生 i don’t know.，attention 大多集中在來源 EOS 的 encoder state。EOS state 已經整合前面的來源內容。')+p('第一題輸入是 Very.，參考回答是 Honest?。橫軸是 very、句點、來源 EOS；縱軸是生成的 i、don’t、know、句點、EOS。這張圖直接取自 selected S2S 的 attention 張量。')+p('來源 EOS 位於 encoder 最後一個真實位置，它的 hidden state 已讀完整句。此例顯示輸出層強烈使用這個位置的表示；若想知道輸入文字對回答的實際影響，可以固定權重，改寫輸入後比較 logits、生成句和 attention。原始數值存在 <a href="experiments/mlds2017-hw4-chatbot/outputs/attention-example.json">attention-example.json</a>，每列加總與 PAD 排除可直接查看。'))
add('improvement-design','下一次實驗，先選一個你想改變的行為',table(['目前觀察','一個可執行的改動','保留哪些比較條件'],[
['大多輸入得到同一句話','降低大量重複或泛用回覆的訓練占比','固定 movie split、字典規則與解碼方式'],
['短句得到不低的平滑 BLEU','重算另一種 smoothing 或加入明訂的回覆品質項','先用同一批候選句比較 reward 排名'],
['模型把 UNK 當成常見輸出','增加資料與字典涵蓋，或換成 subword tokenization','重新報告 OOV、句長、參數量和指標定義'],
['後期 train XE 降、dev NLL 升','改資料量、容量或正則化，並比較選模指標','先定 dev 規則，再看 test'],
['PG 抽樣變動大','比較同題多次抽樣、leave-one-out 或 learned baseline','reward、起點權重、更新次數保持相同'],
['前綴一變就接不下去','把 MIXER schedule 接進完整訓練','記錄每個階段 teacher prefix 長度']],'從實際觀察選擇下一個實驗')+p('若要研究「RL 這一步是否帶來改善」，再加一條從相同 S2S checkpoint 出發、相同額外更新預算的純 XE continuation。現在保存的結果描述這次 S2S→混合 RL 的訓練路徑；新增這個對照，就能更直接比較目標改變的影響。每次選兩三個問題，把原回答與新回答並排讀，也會更容易發現分數沒說出的行為。'))
add('submission-interface','原作業的 run.sh：模式、輸入檔、輸出檔',fig(46,'2017 HW4 的框架、期限與三個命令列參數','助教以 run.sh 產生回覆，三個參數依序是模式、輸入檔、輸出檔；原時限是 10 分鐘。')+code("bash run.sh S2S sample_input.txt sample_output_S2S.txt\nbash run.sh RL sample_input.txt sample_output_RL.txt\nbash run.sh BEST sample_input.txt sample_output_BEST.txt",'2017 HW4 三種模式的呼叫方式')+p('S2S 是監督學習 seq2seq，RL 是加入 reinforcement learning 的版本，BEST 是你要拿來做最好輸出的設定。投影片的 [S2S, RL, BEST] 表示可選模式，命令列實際只傳其中一個字。助教以這個入口讀檔、產生回覆，原要求在 10 分鐘內輸出。')+p('原始資料夾是 MLDS2017/hw4，包含 run.sh、sample_input.txt、三份 sample_output_*.txt、report.pdf 和其他執行所需檔案。原框架指定 <strong>Python with TensorFlow r1.0</strong>；文字處理可用任何工具，資料可自行蒐集。本教材 ZIP 的 generate.py 用 PyTorch CPU，保留相同三參數介面。'),(46))
add('line-output','一行輸入，一行回覆，順序原封不動',p('投影片給三行輸入 Hello、How are you?、What’s your name?，輸出也有三行。run.sh 讀取整個輸入檔，逐行產生一句，不在檔案裡插入題號、log 或說明文字；執行訊息可以印到終端機。')+p('QA 補充：sample testing data 由自己提供，大約 5–10 句。本包附 8 句，三個模式都實際執行過，各輸出 8 行。<code>generate.py</code> 將輸入 token 截到最多 12 個，依這個小模型的資料設定推論；每句最多生成 13 步。')+code("python generate.py S2S sample_input.txt sample_output_S2S.txt\npython generate.py RL sample_input.txt sample_output_RL.txt\npython generate.py BEST sample_input.txt sample_output_BEST.txt",'Windows 使用 Python 的等價入口')+p('交付完整推論所需檔案時，權重與字典要一起放入；相同 token ID 才能對應回相同詞。這份權重把 config、state_dict、vocab 和選模資訊包在一起，推論會從權重讀取它們。'),(47,51))
add('report-content','四頁報告，要把實際做法和結果排進去',fig(48,'HW4 報告的五個評分項目與四頁上限','環境、模型、reward、改進、觀察和分工都有配分；用明確設定、實際數字和例句，最容易讓讀者重建你的實驗。')+table(['原報告項目','占課程總分','這次可以放什麼'],[
['Environment & datasets','1%','Python／PyTorch 版本、CPU threads、Cornell 處理與 movie split'],
['Model & reward functions','2%','GRU＋dot attention、完整 BLEU-2 公式、greedy baseline、0.2 XE'],
['How to improve performance','3%','寫清楚每次變更，提供同題回答與指標變化'],
['Experiment settings & observations','3%','30 epochs／300 steps、選模規則、各 checkpoint 數字與 dummy reply'],
['Team division','1%','實際各成員負責的資料、模型、實驗與報告工作']],'2017 報告配分')+p('原要求不超過 4 頁，使用中文，若無法打中文則例外。本包附 report-example.md，把本次資料、方法和實測結果整理成完整範例，也附 report-template.md 供你換成自己的實驗。分工欄填實際完成的人與工作；自學練習就寫自己實際做了什麼。'),(48))
add('grading-history','把原學期的配分與期限留在一起',table(['項目','原規則'],[
['HW4 總占比','20%'],
['格式','1%'],
['程式','4%：S2S 2%＋RL 2%'],
['報告','10%'],
['各組互評','5%'],
['互評前三名加分','5%、3%、1%；需上台說明方法'],
['期限','2017 年 6 月 8 日（四）23:59:59，UTC+8'],
['遲交','投影片寫每遲一天扣 30%；延期表另行公布'],
['其他','禁止抄襲；sample input 約 5–10 句，自行提供']],'2017 Spring HW4 原始規則')+p('這份投影片由初次說明與續篇組成；前半部第 28 頁預告下一週 5/19 公布配分，後半部第 46–51 頁給出完整格式、截止日、報告與 QA。回顧原學期作業時，依後半部的正式內容準備檔案。'),(28,46,49,50,51))
add('files-to-edit','想改資料、reward 或解碼，從這幾個檔案進去',table(['檔案','可以直接改的地方'],[
['prepare.py','分詞、長度篩選、movie split、資料數量與字典'],
['core.py','GRU、attention、teacher forcing、生成 mask、BLEU-2 與評估'],
['train.py','S2S 與 RL 訓練、reward、baseline、混合係數、dev 選模'],
['advanced.py','scheduled sampling、MIXER prefix、Monte Carlo completion'],
['mechanics.py','精確 policy gradient、baseline variance、TD 與 shaping 算例'],
['generate.py / run.sh','三個模式、逐行輸入輸出、推論長度'],
['follow-along.ipynb','已執行的逐步操作、圖表、test 重算與回覆比較'],
['outputs/','四份權重、完整結果、每輪曲線、原句與生成句']],'跟做檔案入口')+p('讀完可以先重算三答案 policy gradient，再跑筆記本的 MIXER 小批次，最後挑十題自己在意的問題做固定比較。當你看到一個回答時，就能追到它的 token、log probability、reward、baseline，知道這次更新究竟在鼓勵什麼。'))

exercises=[]
def q(question,options,answer,explanation):
    exercises.append({'question':question,'options':options,'answer':answer,'explanation':explanation})
q('HW4 的一筆基本訓練資料是什麼？',['整份電影劇本與電影評分','一句輸入與下一句回覆','使用者身分與付費紀錄','一張圖片與描述'],1,'原作業設定為 open-domain、single-turn chatbot，一筆資料是當前輸入與接續回覆。')
q('Cornell conversation 列出 [L1, L2, L3] 時，依本實驗規則會建立哪些配對？',['L1→L2、L2→L3','只做 L1→L3','L1→L1、L2→L2、L3→L3','把三句隨機排序'],0,'先以 line ID 找回文字，再依 conversation 中的順序建立相鄰句對。')
q('本實驗先按電影切分 train、dev、test，是要控制哪一種重疊？',['每句的英文單字重疊','每份資料的長度重疊','每個 batch 的大小重疊','同一部電影的台詞與角色脈絡跨集合'],3,'同一部電影的相鄰台詞很接近。按 movie ID 切分，能讓測試面對未出現在訓練集合的電影。')
q('Teacher forcing 在預測第 t 個答案 token 時，送入的是什麼？',['一律送 PAD','前一個正確答案 token','隨機另一部電影的 token','最後一個答案 token'],1,'Teacher forcing 使用正確的前綴；自由生成則使用模型自己已經選出的前綴。')
q('模型生成 Today was …，接下來沿著錯誤前綴越走越遠。這對應哪個問題？',['字典太大就必然出錯','資料檔案編碼','exposure bias','BLEU 的 clipped count'],2,'訓練時常看到正確前綴，推論時要接住自己生成的前綴，兩種 state 分布產生差異。')
q('Scheduled sampling 的本實作把 model-input probability 設為 1，意義是什麼？',['下一步有效輸入全部使用模型抽到的 token，loss 仍對原正確答案算 XE','把所有答案標成 1','停用 decoder','讓所有句子 reward 都是 1'],0,'改變的是下一步 decoder 的輸入來源；當步 supervised target 仍是原資料的答案。')
q('Policy gradient 裡，整句的 log probability 如何計算？',['把各 token 機率直接相加','只取第一個 token','把各 token 的 log probability 加總，包含實際生成的 EOS','取句子字數的對數'],2,'自回歸整句機率是條件機率連乘，取 log 後變成加總；EOS 是決定停止的 action。')
q('最小化 L = −(R−b) log p，若 R−b > 0，更新會鼓勵什麼？',['降低這句的機率','提高這句在相同輸入下的機率','把 reward 強制設成 0','只改 tokenizer'],1,'正 advantage 讓這次抽到的句子得到機率上的鼓勵；負 advantage 則往相反方向調整。')
q('為什麼 state-dependent baseline 可以保留 policy-gradient 的期望？',['baseline 的每個值都得是 0','因為字典只含三個字','因為 BLEU 能微分','固定 state 時 baseline 不依賴當前 sampled action，且 Σa ∇π(a|s)=0'],3,'把 baseline 移到對 action 的加總外，留下 ∇Σaπ(a|s)=∇1=0。')
q('同一批兩筆樣本直接用含自己的 batch 平均 reward 當 baseline，精確枚舉顯示梯度期望會如何？',['變成原本的一半','完全保持原值','必然反向','變成兩倍'],0,'含自己的平均與當前 reward 有依賴；兩筆時期望縮為 (1−1/2) 倍。Leave-one-out 在這個獨立抽樣例子保留原期望。')
q('三答案例子 π=(0.2,0.5,0.3)、R=(1,0.4,0.1)，期望 reward 是多少？',['0.3','0.5','0.43','1.5'],2,'0.2×1 + 0.5×0.4 + 0.3×0.1 = 0.43。')
q('同一例子的 logit 梯度為 (0.114,−0.015,−0.099)，應如何解讀？',['三個答案都提高','A 受到鼓勵，B、C 的相對機率往下調','只鼓勵目前機率最大的 B','reward 低的 C 最值得提高'],1,'各分量等於 πi(Ri−E[R])。A 的 reward 高於平均，B 與 C 低於平均。')
q('本實驗的 sentence BLEU-2 使用哪個計分設計？',['逐字正確率，沒有長度處理','只看 unigram，沒有平滑','整個 test 合併成一個 corpus BLEU-4','unigram、bigram clipped precision 各加一平滑，再乘 brevity penalty'],3,'實驗 core.py 明確實作句級 BLEU-2、add-one 與 brevity penalty；讀結果時依這個定義解讀。')
q('Ease of answering 使用 dull-answer 集合 S，鼓勵哪一類回答？',['讓下一輪難以接話的回答','使預訓練模型較不容易接出 S 中無聊回話的回答','包含最多 PAD 的回答','與任意輸入完全相同的回答'],1,'對 dull response 的平均長度正規化 log probability 取負號；dull response 越容易出現，分數越低。')
q('投影片的 semantic coherence 與 Li 等人論文版本有什麼對應？',['投影片只列 forward conditional log probability；論文再加入 backward term','兩者都只算句子長度','投影片完整列出三種 reward 權重','論文沒有條件機率'],0,'投影片說明回覆在輸入下的合理性；論文還用 backward model 評估能否由回覆推回先前內容。')
q('對同一個 prefix 做 N 次 Monte Carlo completion，平均整句 reward 在估計什麼？',['prefix 的 Unicode 長度','token 的字典順位','從該 prefix 按目前 policy 繼續生成的期望回報','原資料總行數'],2,'固定已生成的前綴，再抽不同後續，把最終 reward 平均，估計這個 prefix 往後的價值。')
q('MIXER 把 teacher-forced target positions s 從 T 逐步降到 0，訓練如何改變？',['始終只有 XE','模型只生成第一字','永遠把 EOS 遮掉','逐步增加使用 sampled suffix 與 REINFORCE 的範圍'],3,'前 s 個目標位置用 XE，後段自己取樣並以整句分數更新；最後所有目標位置都進入序列訓練。')
q('原 MIXER 論文演算法結束在 s=1，本講義目標 token 索引結束在 s=0，原因是什麼？',['其中一邊一定漏算最後一字','論文序列包含固定的起始 token；本講義的目標位置排除 BOS','因為兩者的 reward 不同','因為語言不同'],1,'先確認索引是否把 BOS 算進序列。兩種寫法都能表達所有要預測的答案 token 進入 REINFORCE。')
q('V(s) 與 Q(s,a) 的差別是什麼？',['V 固定 state 後平均下一個 action；Q 另外固定當前 action','V 是字典，Q 是字串','V 只在 train，Q 只在 test','兩者永遠數值相同'],0,'Q 指定接下來先做哪個 action；V 對 policy 的 action 分布加權 Q。')
q('π=(0.7,0.3)，Q=(0.3,0.9)，V 是多少？',['0.6','1.2','0.48','0.21'],2,'V=0.7×0.3+0.3×0.9=0.48。')
q('Critic 已對所有 action 給出 Q，完整 action sum 的 actor 梯度應寫成哪個形式？',['Σa ∇logπ(a|s) Q(s,a)，沒有 π 權重','只取 argmax action 的 Q','對 Q 全部設 0','Σa ∇π(a|s) Q(s,a)，等價於 Σa π(a|s)∇logπ(a|s)Q(s,a)'],3,'完整加總需要 action 的機率權重；從 π 取樣後的估計才常寫成 ∇logπ(a|s)Q(s,a)。')
q('原 actor–critic sequence prediction 的 critic 在訓練時能讀什麼額外資訊？',['未來使用者的私人資訊','這筆樣本的 reference sequence Y','test 集的最終排名','隨機另一題答案'],1,'Critic 用 reference 幫忙評分；部署產生答案的是以輸入 X 與已生成前綴為條件的 actor。')
q('TD 例子 r=0.1、下一步 π=(0.6,0.4)、Qtarget=(0.8,0.2)，目標值是多少？',['0.66','0.45','0.1','0.56'],0,'0.1+0.6×0.8+0.4×0.2=0.66；終止狀態的後續值設為 0。')
q('Delayed target network 用 τ=0.1，舊目標參數 0.4、新參數 1.0，一次更新後是多少？',['1.4','0.9','0.46','0.04'],2,'θtarget←(1−τ)θtarget+τθ=0.9×0.4+0.1×1.0=0.46。')
q('Rare-action variance penalty 想減少哪個情況？',['所有常見詞都被設為 PAD','BLEU 需要參考答案','訓練句子含標點','少抽到的 action 出現過大的 Q 偏差，進而拉動完整 action sum'],3,'懲罰各 action Q 相對當步平均 Q 的離散程度，讓少有資料支撐的 Q 不容易飆高。')
q('Prefix score 為 [0,0.2,0.15,0.6,0.7]，差分 reward 的總和是多少？',['1.65','0.7','0.15','−0.05'],1,'差分為 [0.2,−0.05,0.45,0.1]，相加後中間項抵消，剩下 0.7−0。')
q('Actor–critic 的預訓練順序如何安排？',['先 XE 預訓練 actor，再固定 actor 訓練 critic，最後共同訓練','先凍結兩個隨機模型到最後','只訓練 critic 就直接輸出答案','從 test 最佳答案反推 actor'],0,'先讓 actor 產生可用的 sequence，再讓 critic 在這個分布上學回報，最後開始共同更新。')
q('本實驗用哪一份資料決定 S2S epoch 4 與 RL step 275？',['train 的最後一批','test BLEU','dev sentence BLEU-2','使用者手動挑最喜歡的句子'],2,'訓練期間根據 dev BLEU-2 存最佳 checkpoint，test 在選好後評估。')
q('S2S 早期 checkpoint 在 128 題 test 只產生 4 種不同回覆，哪個檢查最直接揭露這件事？',['只看參數總數','只看訓練花幾秒','只看檔案大小','讀取逐題輸出並計算 unique replies 與最常見回覆次數'],3,'完整預測檔同時保留 input、reference、prediction；unique 和最大集中次數能顯示模型是否反覆回同一句。')
q('RL test BLEU-2 小幅上升，最常見回覆由 106 題增為 119 題，這次結果應怎麼寫？',['回答多樣性全面改善','BLEU-2 上升，同時輸出更集中；報告一起列兩項與原句','省略輸出集中度','只留下最後一次最高 test 分數'],1,'把實際觀察並列，才能看出目前 reward 與選模方式偏好的回答。')
q('S2S epoch 30 有 91 種 test 回覆，但 dev NLL 變差，適合怎麼處理？',['保留多樣性、NLL、逐句例子一起比較，依預先選好的 dev 規則取 checkpoint','因為種類多就自動改選它','刪除所有早期結果','用 test 每題選最好的模型拼答案'],0,'句型數、參考回答的預測機率與語意品質回答不同的實驗問題，選模仍按先前指定的 dev 指標執行。')
q('要分辨 RL 更新與單純多訓練 300 步的差別，下一個對照應怎麼做？',['改成完全不同電影與字典','只比較參數檔日期','從同一 S2S checkpoint 做匹配步數與 batch 的 XE continuation','把 test 換成 train'],2,'控制起點、資料、更新次數與其他條件，再比較 RL 與持續 XE 的 dev 指標和固定問題。')
q('實際 attention 幾乎放在輸入 EOS，應如何讀這張圖？',['EOS 沒有任何輸入資訊','模型完全沒有 encoder','所有 attention 模型都會這樣','這個 checkpoint 偏向讀 encoder 最後狀態；該狀態已整合先前輸入，再搭配輸出集中度一起檢查'],3,'RNN 的最後 hidden state 帶有前面序列資訊。要描述這份權重的讀取方式，還要把實際回答一併讀回。')
q('原作業 run.sh 的三個參數依序是什麼？',['mode、input file、output file','資料量、epoch、learning rate','username、password、token','影片網址、字幕、投影片'],0,'模式為 S2S、RL、BEST；接著是輸入文字檔與輸出文字檔。')
q('輸入檔有 8 行，執行 generate.py 後輸出應如何安排？',['只印最高分那一句','每個 epoch 一行','8 行，每行對應同位置輸入的回覆','把 debug 訊息混進答案檔'],2,'原作業規定逐行對應；跟做筆記本對三種模式都實際檢查了 8 行輸出。')
q('原 2017 正式報告要求哪個內容？',['只附參數數量','環境、模型與 reward、改進做法與實驗觀察、實際分工，總長最多四頁','只附最後一張圖片','只寫課程心得'],1,'報告欄位與配分都在原投影片第 48 頁；本包提供一份有實測數字的範例與可填寫模板。')
q('原作業正式框架要求與本次跟做環境各是什麼？',['兩者都是 TensorFlow 2','兩者都是不使用框架','原作業要求 PyTorch 2.15，本次用 TensorFlow r1.0','原作業寫 Python / TensorFlow r1.0；本次可執行範例是 Python / PyTorch CPU'],3,'講義保留原年度繳交規則，也把現行跟做程式的已測環境獨立列出。')
q('資料詞不在訓練字典時，本實作怎麼處理？',['映到 UNK，並記錄各 split 的 OOV 比例','把整份 test 刪除','把 test 單字加入訓練字典後再選模','改成任意近義詞'],0,'字典只用 train 建立，dev/test 依同一字典轉 ID；原始 reference 仍保留供輸出閱讀與評分。')
q('Full teacher-forced MIXER 小批次的 BLEU 平均約 0.886，為何沒有到 1？',['BOS 一定扣分','只有長度超過 100 才會得 1','teacher token 經字典轉換會包含 UNK，評分 reference 保留原詞','原作業所有 reward 都除以 2'],2,'當原詞不在字典時，強制送入的是 UNK ID；把這段 ID 解回文字後，與保留原詞的 reference 仍有差異。')
q('想重現完整訓練且保留隨附權重，套件的指令應怎麼用？',['刪除 outputs 後直接開筆記本','先刪除 data.json','把 output 指到原影片網址','執行 train.py --output rerun，把新結果寫到獨立目錄'],3,'套件附已執行結果供直接閱讀；重新訓練可指定不同 output 目錄，保留兩次實驗方便比較。')

sources=[
{'id':'mlds2017-hw4-chatbot-slides','title':'HW4: Chat-bot — 2017 Spring MLDS 助教作業說明','url':'https://docs.google.com/presentation/d/1e-9a7MmHDi1OfXrSFh_NOuyXjK2cN640JcZ5D08MBEk/edit','pdf':'sources/pdf/mlds2017-hw4-chatbot.pdf','year':2017,'kind':'slides','read':'51 頁圖文、51 張 PPTX 與全部 notes 完整讀取；9 張接觸表與採用的 25 張原頁逐張檢視。第 2、30 頁 notes 有其他作業模板殘留，正式規則依第 46–51 頁。'},
{'id':'mlds2017-spring-official-hw4','title':'MLDS 2017 Spring 原課表：Homework / Final，2017/05/19 HW4','url':'https://speech.ee.ntu.edu.tw/~tlkagk/courses_MLDS17.html','year':2017,'kind':'course','read':'核對 HW4 作業列與原投影片連結；本列沒有單獨的作業影片。相關主課為 RL and GAN for Sentence Generation and Chat-bot。'},
{'id':'cornell-dialogs-corpus','title':'Cornell Movie-Dialogs Corpus — 原始資料與 README','url':'https://www.cs.cornell.edu/~cristian/Cornell_Movie-Dialogs_Corpus.html','year':2011,'kind':'data','read':'取得官方 ZIP，完整讀 README、movie_lines 與 movie_conversations 格式，逐筆建立相鄰句對；保留原 ID 與 movie split。'},
{'id':'vinyals2015-conversation-v3','title':'A Neural Conversational Model — v3','url':'https://arxiv.org/abs/1506.05869v3','pdf':'sources/papers/mlds2017-hw4-vinyals2015v3.pdf','year':2015,'kind':'paper','read':'8 頁全文；核對 OpenSubtitles 清理、相鄰句配對、最大概似訓練與開放領域回答例子。'},
{'id':'mixer2016-v7','title':'Sequence Level Training with Recurrent Neural Networks — v7','url':'https://arxiv.org/abs/1511.06732v7','pdf':'sources/papers/autoregressive2017-mixer2016.pdf','year':2016,'kind':'paper','read':'16 頁全文含附錄；核對 MIXER、序列 reward、baseline、從 XE 漸進轉換的演算法與 BOS 索引。'},
{'id':'actorcritic2017-v3','title':'An Actor-Critic Algorithm for Sequence Prediction — v3','url':'https://arxiv.org/abs/1607.07086v3','pdf':'sources/papers/mlds2017-hw4-actorcritic2017v3.pdf','year':2017,'kind':'paper','read':'17 頁全文含附錄；核對 full-action gradient、reference-aware critic、TD target、delayed networks、variance penalty、reward shaping 與預訓練順序。'},
{'id':'li2016-dialogue-rl','title':'Deep Reinforcement Learning for Dialogue Generation','url':'https://arxiv.org/abs/1606.01541','pdf':'sources/papers/gan-sequence-2018/li2016-dialogue-rl.pdf','year':2016,'kind':'paper','read':'11 頁全文；核對 ease of answering、information flow、forward/backward semantic coherence、三項 reward 權重與多回合背景。'}
]
lesson={
'id':'mlds2017-hw4-chatbot',
'title':'2017 HW4 聊天機器人：從逐字預測做到整句獎勵',
'topic':'文字生成',
'summary':'把 51 頁原作業從資料配對、teacher forcing、policy gradient 一路拆到 MIXER 與 actor–critic。用真實 Cornell 對話跑 S2S 和 RL，逐句讀回輸出，也看懂 BLEU、回答集中度與選模之間的關係。',
'level':'進階','minutes':240,'prerequisites':['seqgan-chatbot-2017'],
'routes':['generation','train-small-model'],'related':['seqgan-chatbot-2017','mlds2017-a3c','mlds2017-qlearning-ddpg'],
'status':'ready','updated':'2026-11-21','sources':sources,'sections':sections,'exercises':exercises
}
from bs4 import BeautifulSoup
import re

d=lesson
s={x['id']:x for x in d['sections']}
# Readable native figures resolve the concrete source discrepancy.
def fig(src,caption):
    return '<figure class="lesson-figure"><img loading="lazy" src="'+src+'" alt="'+html.escape({'paper-mixer-algorithm':'MIXER 原論文 Figure 4 與 Algorithm 1','paper-li-rewards':'Li 論文三種對話 reward 公式','paper-actorcritic-algorithm':'Actor–critic 原論文 Algorithm 1','01-lengths':'訓練與測試對話的 token 長度分布','03-sampled-gradients':'三種抽樣 action 的單次 logit 梯度','07-response-frequency':'S2S 與 RL 最常見回覆次數','08-input-controls':'固定回答與替換輸入的評分對照','09-attention':'三份權重對同一問題的 attention'}.get(Path(src).stem,caption),quote=True)+'"><figcaption>'+caption+'</figcaption></figure>'
def add(section,body,marker):
    if marker not in s[section]['html']:s[section]['html']+=body
old='這張表把 BOS 排除在 target 位置之外，所以最後 s=0。原論文把起始符號列為序列第一個位置，偽碼下限寫 s=1。抄程式時先選好索引定義，就能看清最後是否已讓所有回答 token 自行產生。'
new='這張表將 BOS 排除在 target 位置之外。原論文第 8 頁 Figure 4 的第一個預測步驟仍連到 XENT，Algorithm 1 也以 s=1 結束；這個階段保留第一個 target 的監督。第 7 頁文字則描述逐步延伸到整句 REINFORCE。表中 s=0 是另列的全句 RL 延伸，跟做也把它當獨立設定執行。'
assert old in s['mixer-index']['html']
s['mixer-index']['html']=s['mixer-index']['html'].replace(old,new)
add('mixer-index',fig('assets/figures/mlds2017-hw4-chatbot/paper-mixer-algorithm.webp','MIXER v7 第 8 頁。Figure 4 的第一個預測位置仍使用 XENT；對照 Algorithm 1 的 s=1 終點，再看表中的 s=0 延伸。')+'<p class="source-note"><a href="sources/papers/autoregressive2017-mixer2016.pdf#page=8">MIXER v7，第 7–8 頁</a></p>','paper-mixer-algorithm.webp')
add('semantic-coherence',fig('assets/figures/mlds2017-hw4-chatbot/paper-li-rewards.webp','Li 等人原論文第 4 頁同時列出三個 reward；Eq.3 的 coherence 包含 forward 與 backward 兩項。'),'paper-li-rewards.webp')
add('actor-critic-loop',fig('assets/figures/mlds2017-hw4-chatbot/paper-actorcritic-algorithm.webp','Actor–critic 原論文第 4 頁。Algorithm 1 的輔助項印成機率梯度，內文談 log-likelihood；採 XENT 時依本文寫出的 log-probability 梯度。'),'paper-actorcritic-algorithm.webp')
add('data-run',fig('assets/figures/mlds2017-hw4-chatbot/01-lengths.png','本次 train/test 的輸入與回答句長；標點計入 token，EOS 另外加入。每個 split 各自正規化為比例。'),'01-lengths.png')
add('gradient-sign',r'<p>同一個例子，若抽到第一個 action 且 \(b=0.4\)，單次 logit 梯度為 \((1-0.4)((1,0,0)-(0.2,0.5,0.3))=(0.48,-0.30,-0.18)\)。抽到其他 action 的結果也列在下圖；依 \(p\) 加權後回到上面的精確梯度。</p>'+fig('assets/figures/mlds2017-hw4-chatbot/03-sampled-gradients.png','每列是一種被抽到的 action；欄是三個 logit。單次結果依抽樣不同，加權平均仍回到精確 policy gradient。'),'03-sampled-gradients.png')
add('baseline-numbers',r'<p>這個例子也可直接解出最佳常數：\(b^*=\mathbb E[R\|\nabla\log p(a)\|^2]/\mathbb E[\|\nabla\log p(a)\|^2]\)。權重來自 score vector 的長度，所以得到 0.476452，與平均 reward 0.43 稍有差別。</p>','score vector 的長度')
add('rl-curves',fig('assets/figures/mlds2017-hw4-chatbot/07-response-frequency.png','同一批 128 題 test：i don’t know. 從 106 次增加為 119 次，UNK 句與 what? 的次數也一併保留。'),'07-response-frequency.png')
new_sections=[
{'id':'constant-reply-control','title':'把模型拿開，固定回同一句會拿幾分？','html':"""<p>每個問題都回 <code>i don't know.</code>，用同樣 128 筆 test reference 與同一個 BLEU-2 函式重算，平均為 <strong>0.213536</strong>。這比選中的 S2S 0.208843、RL 0.210193 都高。這個對照把 reward 的偏好直接攤開：目前的句級平滑、短句與常見標點，已足以讓一個固定回答取得這樣的分數。</p><table><caption>相同參考答案，四種固定回答</caption><thead><tr><th scope="col">固定回答</th><th scope="col">mean sentence BLEU-2</th></tr></thead><tbody><tr><td>i don't know.</td><td>0.213536</td></tr><tr><td>yes.</td><td>0.153169</td></tr><tr><td>what?</td><td>0.142240</td></tr><tr><td>i don't know. i don't know.</td><td>0.172917</td></tr></tbody></table><p>將同一句重複兩次，分數降到 0.172917；長度、n-gram 分母與 clipped count 都會一起改變。想改 reward 時，可以先用這四句及幾個對題回覆重算排名，再決定訓練該鼓勵什麼。</p><p class="source-note">實驗：<a href="experiments/mlds2017-hw4-chatbot/outputs/input-controls.json">逐項 controls 數據</a>；<a href="experiments/mlds2017-hw4-chatbot/analyze.py">完整評估程式</a>。</p>"""},
{'id':'shuffled-input-control','title':'保留參考答案，把輸入換成別題再問一次','html':"""<p>將 test 輸入循環位移 31 格，參考答案仍保持原順序，再用同一組權重做 greedy decoding。輸入集合保持相同，改變的是輸入與參考答案的配對。這能直接觀察：換一個問題，模型究竟有沒有換答案？</p>"""+fig('assets/figures/mlds2017-hw4-chatbot/08-input-controls.png','左圖比較原始輸入與替換輸入的 BLEU-2；右圖數每筆回答是否完全相同。虛線是固定回答 control。')+"""<table><caption>相同權重、相同參考答案，只有問題重新配對</caption><thead><tr><th scope="col">權重</th><th scope="col">原輸入 BLEU-2</th><th scope="col">換題 BLEU-2</th><th scope="col">回答完全相同</th><th scope="col">換題後 NLL 增加</th></tr></thead><tbody><tr><td>S2S epoch 4</td><td>0.208843</td><td>0.203912</td><td>88 / 128</td><td>0.040758</td></tr><tr><td>RL step 275</td><td>0.210193</td><td>0.212321</td><td>110 / 128</td><td>0.041197</td></tr><tr><td>S2S epoch 30</td><td>0.175280</td><td>0.167313</td><td>2 / 128</td><td>0.175078</td></tr></tbody></table><p>RL 換題後仍有 110 筆產生同一句，BLEU-2 還微升。第 30 輪有 126 筆回答改變，正確配對對 teacher-forced NLL 的影響也較大。接著逐句讀新回覆，就能分辨它改出了合理內容、UNK，或另一句無關的話。</p><p>這裡問的是「固定權重對輸入有多敏感」。要比較 RL 與額外訓練的影響，可接著做後面表格中的 XE continuation，保持相同起點與更新預算。</p>"""},
{'id':'policy-step-real','title':'從同一份 S2S 起跑，真的更新一次參數','html':"""<p>Notebook 另外新載入 <code>s2s.pt</code>，取 train 前 16 題、固定 sampling seed 20170608，實際執行一次本文的 RL 更新。Sampled reward 平均為 0.156546，greedy baseline 平均為 0.205364，advantage 平均 −0.048818；policy loss 為 −1.422812，XENT 為 3.557240，加上 0.2 倍監督項後總 loss 為 −0.711365。</p><p>這個 loss 會帶正負號，因為它是用來構造 reward 加權梯度的式子。讀回答品質時仍回到 reward 和實際生成句。這次 gradient norm 約 0.742880，輸出層權重更新的 L2 差為 0.141765，筆記本也逐句列出 sampled 與 greedy 回答。</p><p>一次更新使用新載入的模型物件；封裝權重繼續供前後比較。數字與 seed 寫在 <a href="experiments/mlds2017-hw4-chatbot/outputs/notebook-one-step.json">notebook-one-step.json</a>，你可以在同一格修改 reward 或混合係數，觀察更新方向如何改變。</p>"""}
]
for item,after in [(new_sections[0],'heldout-results'),(new_sections[1],'constant-reply-control'),(new_sections[2],'rl-run')]:
    if item['id'] not in {x['id'] for x in d['sections']}:
        idx=next(i for i,x in enumerate(d['sections']) if x['id']==after)
        d['sections'].insert(idx+1,item)
add('attention-real',fig('assets/figures/mlds2017-hw4-chatbot/09-attention.png','同一題 Is he on his own?，三份權重的來源位置與生成 token 對照。來源 EOS 是最後一欄；生成 EOS 是最後一列。')+'<p>這三份權重也幾乎集中讀來源 EOS。第 30 輪在換題後有 126 / 128 筆回答改變，和它讀取整句 encoder state 的路徑一起看，就能把 attention 位置與輸入敏感程度接起來。</p>','09-attention.png')
# Preserve the original forty questions, correcting the source-index error.
q=d['exercises'][17]
q['question']='原 MIXER Figure 4 / Algorithm 1 到 s=1 時，第一個實際預測位置怎麼處理？'
q['options']=['完全停止更新','仍使用 XENT；全句 RL 在跟做另列為 s=0 延伸','BOS 直接充當第一個生成答案','略過第一個 target，只學 EOS']
q['answer']=1
q['explanation']='原圖第一個由 BOS 開始的預測步驟仍接到 XENT，Algorithm 1 以 s=1 結束。第 7 頁正文描述逐步走到整句 REINFORCE，跟做把 s=0 另外列出。'
d['exercises'][16]['question']='把 MIXER 的 target 前綴排程延伸到 s=0，訓練如何改變？'
# Read the proposed sixty questions as data and add twenty distinct checks.
proposed=[('這份 HW4 的核心任務是什麼？', '給一句輸入，產生文法與內容合理的單輪回覆', '辨認輸入的電影片名', '替每句台詞標記說話者性別', '第 4–6 頁以單輪聊天為主要任務；開放領域可有多種合理回答，讀結果時要逐句對照輸入。'), ('Cornell 的輸入與回答，應該怎麼配成一組？', '依 movie_conversations 的相鄰 line ID，再回查 movie_lines', '直接把 movie_lines 檔案的每兩行當一組', '將所有問題和所有回答各自排序再配對', 'conversation 保存同一段對話的順序。相鄰 ID 才建立前後關係，資料檔的儲存順序不負責提供這個關係。'), ('跟做為何依電影切 train/dev/test？', '讓同一部電影的台詞留在同一個 split', '讓三個 split 都含完全相同的電影', '保證每個問題只有唯一正確回答', '電影層級切分能把同一電影的角色、情境與相鄰台詞一起留在同一邊。此次 movie ID 交集為零。'), ('詞表應該從哪一部分資料建立？', '訓練集', '測試集的回答', '先合併 train/dev/test 再挑最常見詞', '跟做只用訓練配對統計詞頻，再讓 dev/test 以同一個詞表編碼，未收錄的詞轉成 UNK。'), ('PAD、BOS、EOS 在跟做中的安排何者正確？', 'BOS 啟動 decoder，EOS 表示結束，PAD 補齊 batch 且忽略其 loss', '三者都是一般回答詞，生成時自由抽樣', 'EOS 只放輸入句，回答不使用', '生成時遮掉 PAD/BOS，EOS 保留為 action。teacher-forced loss 忽略 PAD，序列 log probability 包含生成 EOS 的一步。'), ('Teacher forcing 在第 t 步餵給 decoder 哪個前詞？', '正確答案的前一個詞', '模型上一輪訓練最常生成的詞', '參考答案的最後一個詞', '訓練輸入是 BOS 接上右移一格的正確答案；預測時改餵模型自己剛生成的詞。'), ('Exposure bias 在這裡具體指哪個差異？', '訓練常讀正確前詞，生成時卻要接住自己的前面輸出', '模型詞表太大而吃不下記憶體', '同一個句子有兩種標點', '一個早期錯詞會改變後面的條件；teacher forcing 訓練看到的前綴分布與真正生成的前綴分布不同。'), ('Scheduled sampling 怎麼改變訓練？', '逐步把部分正確前詞換成模型生成的前詞', '把 reward 直接加到每個 embedding', '跳過所有 EOS 位置的 loss', '它改變 decoder 訓練時接到的前詞，讓模型練習接續自己產生的前綴。'), ('BLEU 等整句分數，為什麼可以拿來訓練抽樣模型？', '用 score-function 梯度把 reward 乘上抽樣路徑的 log-probability 梯度', '必須先對離散文字 ID 直接微分', '只要把 BLEU 當成 vocabulary 的一個詞', 'REINFORCE 使用 R(y)∇log pθ(y|x)，reward 的計算可以是離散整句評分。'), ('逐詞生成的 policy state 要保留什麼？', '輸入句與已生成的前綴', '只有最後得到的 BLEU 分數', '只有固定的起始 BOS', '下一詞機率取決於輸入與先前生成詞。原投影片將 state 簡寫為輸入句，逐詞實作還要保留前綴或對應 hidden state。'), ('整句的 log probability 如何由各步得到？', '把每一步條件 log probability 相加', '把每一步 log probability 相乘', '只看機率最高那個詞', '自迴歸機率是條件機率連乘，取 log 後變成加總；跟做把生成 EOS 的一步也加進去。'), ('R=0.1、baseline=0.4 時，對這次抽到路徑的更新傾向是什麼？', '降低該路徑的機率', '提高該路徑的機率', '把整個模型所有梯度設成零', 'advantage 是 −0.3。最小化 −A log p 時，負 advantage 會把此次抽到路徑的機率往下調。'), ('p=(0.2,0.5,0.3)，R=(1,0.4,0.1)，期望 reward 是多少？', '0.43', '0.50', '0.31', '逐項加權：0.2×1+0.5×0.4+0.3×0.1=0.43。'), ('上題對 softmax logits 的精確梯度是多少？', '(0.114, −0.015, −0.099)', '(1, 0.4, 0.1)', '(0.2, 0.5, 0.3)', '使用 p_i(R_i−J)。三個分量加總為零，符合 softmax 同時平移 logits 不改變機率的性質。'), ('抽到第一個 action，baseline=0.4，單次梯度是多少？', '(0.48, −0.30, −0.18)', '(0.60, 0, 0)', '(0.114, −0.015, −0.099)', '(1−0.4)×[(1,0,0)−(0.2,0.5,0.3)]。(0.114, −0.015, −0.099) 是所有 action 加權後的期望。'), ('固定狀態的 baseline 要符合什麼條件，扣除後才維持期望梯度？', '不依賴這一次抽到的 action，更新 actor 時把它視為固定值', '數值必須恰好為零', '必須永遠大於所有可能 reward', '期望中的 baseline 項為 b∇Σa p(a)=0。baseline 可以依狀態變動，實作中用 detach 切開它的梯度。'), ('兩個樣本直接共用包含自己的 batch mean baseline，例題中的期望梯度會怎樣？', '縮為原本的一半', '恰好加倍', '只剩第三個 action 的分量', '列舉兩個獨立樣本可得 (1−1/N) 倍，在 N=2 時為一半；leave-one-out 排除自己的 reward 後回到原期望。'), ('跟做採用的 greedy baseline 如何得到？', '目前模型逐步 argmax 生成一句，再用同一 reward 函式評分', '把整個測試集平均分數設成每筆 baseline', '在每個 batch 抽一個常數當回答', '它比較 sampled 回答和目前模型平常 greedy 回答的分數；兩者使用相同輸入與參考答案。'), ('為什麼先做 S2S 預訓練，再接 RL？', '先讓抽樣策略生成較有結構的句子，讓 reward 差異更有用', 'S2S 預訓練會自動提供所有 critic 的正確 Q 值', 'RL 只能讀已排序的詞表', '隨機策略在大詞表中多半產生難以形成內容的序列；預訓練把取樣起點移到較像句子的區域。'), ('Ease of answering 的 p(s|a) 在算什麼？', '模型看到生成回答 a 後，下一輪回無聊句 s 的機率', '這次生成回答 a 本身恰好等於 s 的次數', '輸入句在電影資料中出現的次數', '將 a 當作下一輪輸入，評估無聊回答集合 S；這個方向可在原第 24 頁與 Li 論文的條件機率對照。'), ('無聊回答機率為 0.25、0.0625，長度分別 2、4，ease reward 是多少？', '約 0.693147', '約 −0.693147', '約 0.15625', '−[log(0.25)/2+log(0.0625)/4]/2，兩個長度正規化 log probability 都是 −0.693147。'), ('HW4 投影片與 Li 論文的 semantic coherence 有哪個具體差別？', '投影片列正向項，Li 論文還加上回答推回前句的反向項', '投影片有三個反向模型，論文完全不用模型', '兩者都是直接計算字串完全相同的比例', '原投影片使用 log p(a|歷史)/|a|；Li 論文 Eq.3 再加 log p_backward(q_i|a)/|q_i|。'), ('正向 log probability −6、回答長度 3，反向 log probability −8、輸入長度 4，雙向 coherence 是多少？', '−4', '−2', '−14', '正向 −6/3=−2，反向 −8/4=−2，相加為 −4。只用投影片正向式時得到 −2。'), ('Li 論文的 information flow 為何要看相鄰同方回覆的表示？', '鼓勵回覆帶入新資訊，減少連續重複', '強迫每一輪複製前一輪原句', '計算每個字在詞表中的字母順序', '原式使用相鄰回覆表示的 cosine，再取負 log。計算 log 時需有正值輸入；具體實作的數值處理由使用者明列。'), ('這個跟做的 BLEU-2 怎麼平滑？', 'unigram 和 bigram 都使用 (matched+1)/(total+1)', '只把最終平均加上 1', '所有句子的 BLEU 都固定加 0.5', 'core.py 明列兩個 n-gram precision 的加一平滑，再取幾何平均並乘 brevity penalty。'), ('參考為 today is very hot，只生成 today 時，此處 BLEU-2 約多少？', '0.049787', '1', '0.25', 'unigram 與平滑後 bigram precision 都為 1，但長度懲罰是 exp(1−4/1)=exp(−3)。'), ('用 policy gradient 訓練時，sample 與 greedy 在跟做中如何分工？', 'sample 產生更新的路徑，greedy 提供 baseline', 'greedy 提供隨機路徑，sample 只做排版', '兩者都用 argmax，名稱不同而已', 'Categorical sampling 給出符合 policy 的樣本與 log probability；greedy 回答用同一 reward 算比較基準。'), ('Monte Carlo rollout 對某個已生成前綴做什麼？', '從該前綴繼續抽樣多個句尾，平均整句 reward', '把前綴的詞表 ID 直接當作 reward', '只抄一份 reference，不再取樣', '固定目前前綴，用多個 continuation 估計從這裡接下去的期望表現，代價是需要更多生成與評分。'), ('五個目標位置、MIXER s=3 時，哪裡用哪個 loss？', '位置 1–3 用 XENT，4–5 用 REINFORCE', '位置 1–3 用 REINFORCE，4–5 用 XENT', '五個位置都只用平方誤差', 's 代表仍保留 teacher-forced 交叉熵的前綴長度，往後的取樣句尾接受序列 reward。'), ('原 MIXER Figure 4 / Algorithm 1 的 s=1 終點應如何讀？', '第一個預測位置仍有 XENT；若加全句 RL，另外列 s=0 階段', 's=1 只是在說 BOS，所有實際預測位置都已是 RL', 's=1 表示停止所有權重更新', '原圖第一個由 BOS 開始的預測步驟仍連到 XENT。論文正文有逐步走到整句 REINFORCE 的描述，講義把這個延伸另外標出。'), ('Q(s,a) 在這裡代表什麼？', '目前狀態選擇 a 後，接下來可期待的累積回饋', 'action a 在字典中的編號', '參考答案與輸入句的長度差', 'critic 對每個候選 action 估計未來表現，actor 可用它評估此刻該往哪個詞移動機率。'), ('原 actor-critic 論文讓 critic 在訓練時多看什麼？', '正確參考序列 Y', '測試階段未來使用者的問題', '其他模型的測試集得分排名', 'reference-conditioned critic 可用正確答案判斷目前前綴與候選詞；actor 在生成時仍從輸入和自己的前綴出發。'), ('原論文 actor 的 all-action gradient 用哪個式子？', 'Σa ∇π(a|s) Q(s,a)', 'Σa ∇log π(a|s) Q(s,a)，完全不乘 π', 'Σa Q(s,a)，不對 actor 微分', '全 action 求和式可寫為 Σπ∇logπQ，等於 Σ∇πQ；漏掉 π 會改變權重。'), ('actor π=(0.7,0.3)，Q=(0.3,0.9)，對 logits 的梯度是多少？', '(−0.126, +0.126)', '(+0.21, +0.27)', '(−0.6, +0.6)', 'V=0.7×0.3+0.3×0.9=0.48；π_i(Q_i−V) 得到 (−0.126,+0.126)。'), ('當下 r=0.1，下一步 π=(0.6,0.4)、Q=(0.8,0.2)，TD target 是多少？', '0.66', '0.10', '0.80', '有限長、未折扣的 target 為 0.1+0.6×0.8+0.4×0.2=0.66。'), ('目前 Q=0.45、target=0.66，平方誤差對 Q 的導數是多少？', '−0.42', '0.21', '0.0441', 'loss=(0.45−0.66)^2=0.0441，導數是 2×(0.45−0.66)=−0.42；梯度下降會提高 Q。'), ('走到終止位置時，TD target 的後續價值怎麼處理？', '後續價值為零，保留該步 reward', '再加上一個完整句子的任意 reward', '把最後一步 reward 也設成零', '終止之後沒有下一個 action 的 future return，所以 target 不再 bootstrap 下一個 Q。'), ('target 舊值 0.4、新訓練值 1.0，混合係數 0.1，soft update 得到多少？', '0.46', '0.90', '1.40', '0.9×0.4+0.1×1.0=0.46。target 用較慢的速度追上目前參數。'), ('原 actor-critic 的 target critic 與 delayed actor 為何用較慢更新？', '讓 TD target 與生成分布的變動較平穩', '把所有模型權重永遠固定在零', '讓 reference 不需要存在', '兩邊都快速改動時，critic 追逐的目標也在改；慢速版本提供較平穩的 bootstrap 與生成策略。'), ('rare-action Q variance penalty 想壓住什麼？', '少見 action 的 Q 值異常偏離其他候選', '所有 action 的 token ID', '輸入句的長度', '原式懲罰各 action Q 與該狀態平均 Q 的差距，降低稀少 action 值估計偏高後吸走 actor 機率的情況。'), ('前綴分數 0、0.2、0.15、0.6、0.7，shaping reward 是哪組？', '0.2、−0.05、0.45、0.1', '0.2、0.15、0.6、0.7', '0、0、0、1', '逐步取相鄰差；中間項相消後總和為 0.7，第二步使前綴分數下降所以回饋為負。'), ('前綴差分 reward 加總等於整句分數，此例使用什麼設定？', '折扣為 1，空前綴分數為 0', '任意折扣、任意空前綴分數都原封不動相等', '每個前綴都要有相同長度', '無折扣相鄰差會 telescoping 成 R(final)−R(empty)。空前綴為零時，才正好等於最終分數。'), ('原 actor-critic 的預訓練順序怎麼排？', 'XENT 預訓練 actor，再固定 actor 練 critic，然後聯合訓練', '先隨機 critic 決定所有句子，再移除 actor', '一開始只更新 target network，其他都不動', '先取得能生成句子的 actor，再讓 critic 對其前綴學值，最後依演算法交替更新並慢速更新 target/delayed 版本。'), ('原 Algorithm 1 的輔助項寫 ∇p(y_t)，若跟做使用交叉熵，應是哪個梯度？', '∇log p(y_t)', '∇p(y_t)^2', '一律把 p 設為 1 後不更新', '論文文字稱 log-likelihood，演算法印成機率梯度；講義把原印式與實際 XENT 寫法分開列出。'), ('Attention 要怎麼處理 PAD 位置？', 'softmax 前遮掉 PAD，讓其權重為零', '先給 PAD 最大分數', '在 softmax 後把所有權重加一', '跟做使用來源 mask，PAD score 設為很小的值；每個有效來源的 attention 列權重和約為 1。'), ('三個模型都集中讀來源 EOS，這個位置的 encoder state 含什麼？', '單向 GRU 走完整句後累積的來源表示', '完全沒有前詞資訊的空向量', '生成回答的唯一正確答案', '來源 EOS 是 encoder memory 的最後有效位置，已沿序列累積前面的詞；再搭配換題測試觀察輸入對回答的影響。'), ('S2S 與 RL 的 checkpoint 根據什麼選出？', '128 筆 development 的平均句級 BLEU-2', '挑 test 分數最高的輪次', '挑回覆最長的輪次', '本次選到 S2S 第 4 輪與 RL 第 275 步；test 留作所選權重的評估。'), ('S2S 第 30 輪 training loss 很低，該接著讀哪些資料？', 'development loss、不同回答數、測試逐句內容與 OOV', '只用 training loss 宣布所有回答正確', '直接刪掉所有不符合 reference 的測試句', '第 30 輪多樣性提高，但 dev loss 走高、test BLEU 下降；逐句看還會看到詞表與內容問題。'), ("固定回 i don't know. 的測試 BLEU-2 約多少？", '0.213536', '0', '1', '用相同 128 筆參考答案與同一評分函式重算，固定回覆得到 0.213536，高於所選 S2S 與 RL。'), ('所選 RL 在換題 control 中，有幾筆回答完全不變？', '110 / 128', '2 / 128', '128 / 128', '輸入循環位移 31 格、參考答案保持原位後，RL 有 110 筆生成句與原來完全相同。'), ('第 30 輪 S2S 換題後只有 2 / 128 筆回答不變，應接著看什麼？', '改出的實際句子是否回應新問題', '直接把它的內容品質設為滿分', '把其測試集當作新的訓練集而不記錄', '這個對照顯示回答對輸入更敏感；逐句內容才能指出是合理回應、詞表缺字，還是無關句。'), ('distinct-1 與 distinct-2 在跟做怎麼計算？', '所有生成 unigram/bigram 的不同種類數，除以各自總出現數', '每句字母的 ASCII 值平均', '只計最長句子的詞數', 'core.py 聚合測試輸出計算種類比例，並另外保留不同完整回答數與最常見回答次數。'), ('為何輸出的 <unk> 保留給讀者看？', '讓詞表造成的資訊損失能直接對照句子', '因為它是所有句子的正確句點', '因為將它藏起來會自動提升訓練 reward', '2004 詞的模型會把未收錄詞映到 UNK；看原句與 <unk> 位置，能知道小詞表影響在哪裡。'), ('跟做最多生成 13 步，EOS 如何計入？', 'EOS 也占一步，產生後該序列停止累加 log probability', '先生成 13 個一般詞，再固定補 13 個 EOS', 'EOS 不計 reward，也不進 log probability', '資料保留最多 12 個文字 token，另加 EOS；序列已結束後的補位不再貢獻路徑 log probability。'), ('原作業 run.sh 的三個參數是什麼？', '模式、輸入檔、輸出檔', '學習率、batch size、epoch', '電影 ID、角色 ID、檔案雜湊', '介面是 bash run.sh [S2S|RL|BEST] INPUT OUTPUT；輸入每行一句，輸出每行一個回答，順序相同。'), ('跟做的 BEST 模式從哪裡決定權重？', 'outputs/results.json 的 development selection', '臨時偷看輸入檔的參考答案', '永遠使用最後一個 epoch', '本次 selection 為 RL。generate.py 依這個值載入 s2s.pt 或 rl.pt。'), ('原作業的實作環境與本跟做如何對照？', '原作業為 Python / TensorFlow r1.0；跟做使用 PyTorch 並保留介面', '原作業指定 PyTorch 2.15', '原作業要求只能手算、禁止寫程式', '原 2017 規定與本次可執行環境都有明列，讀歷史作業時可以對照當年的設定與目前程式。'), ('原作業推論時間限制與報告頁數是什麼？', '十分鐘，報告最多四頁', '一小時，報告至少二十頁', '沒有時間限制，報告只能一頁', '原第 46–48 頁列出測試時間與報告格式；本次三模式各 8 行的實測約 1.4–1.5 秒。'), ('原 HW4 的 20% 學期配分怎麼組成？', '格式 1%、程式 4%、報告 10%、互評 5%', '格式 5%、程式 10%、報告 4%、互評 1%', '全部由 BLEU-2 自動分數決定', '程式 4% 又分 S2S 2%、RL 2%；報告按環境資料、模型 reward、改善、實驗觀察與分工配分。'), ('HW4 原投影片的前三名 bonus 是什麼？', '5%、3%、1%', '5%、3%、2%', '3%、2%、1%', '原第 49 頁寫 5%、3%、1%。第三名與 HW3 的數字不同，依各份原作業分別保留。')]
starts=[
'PAD、BOS、EOS','逐詞生成的 policy state','抽到第一個 action','跟做採用的 greedy baseline',
'為什麼先做 S2S','無聊回答機率','正向 log probability','Li 論文的 information flow',
'參考為 today','actor π=','目前 Q=','走到終止位置',
'前綴差分 reward','原 Algorithm 1','Attention 要怎麼',
'固定回 i don','所選 RL 在換題','跟做的 BEST','原 HW4 的 20%','HW4 原投影片的前三名'
]
added=[]
for i,start in enumerate(starts):
    matches=[item for item in proposed if item[0].startswith(start)]
    assert len(matches)==1,(start,len(matches))
    question,answer,b,c,explanation=matches[0]
    options=[answer,b,c];offset=i%3
    options=options[-offset:]+options[:-offset] if offset else options
    if not any(x['question']==question for x in d['exercises']):
        item={'question':question,'options':options,'answer':offset,'explanation':explanation}
        d['exercises'].append(item);added.append(question)
for item in d['sources']:
    if item['id']=='li2016-dialogue-rl':
        item['url']='https://arxiv.org/abs/1606.01541v3'
        item['pdf']='sources/papers/rl2016-dialogue-v3.pdf'
        item['title']='Deep Reinforcement Learning for Dialogue Generation — v3'
    if item['id']=='mixer2016-v7':
        item['read']='16 頁全文含附錄；以第 8 頁原圖核對 s=1 仍保留第一個預測位置的 XENT，另列第 7 頁文字所述的全句 REINFORCE 延伸。'
# Match the exact source details instead of attributing the native algorithm gap to BOS.
d['status']='ready'
# Add dimensions and keyboard scrolling access to all retained and new figures/code.
missing=[]
for item in d['sections']:
    def dimensions(m):
        tag=m.group(0);match=re.search(r'\bsrc="([^"]+)"',tag)
        if not match:return tag
        file=ROOT/html.unescape(match.group(1))
        if not file.exists():missing.append(str(file));return tag
        with Image.open(file) as im:w,h=im.size
        tag=re.sub(r'\s+(?:width|height)="[^"]*"','',tag)
        return tag[:-1]+f' width="{w}" height="{h}">'
    item['html']=re.sub(r'<img\b[^>]*>',dimensions,item['html'])
    item['html']=item['html'].replace('<pre>','<pre tabindex="0" role="region" aria-label="程式範例">')
    item['html']=re.sub(r'<th(?![a-z])(?![^>]*\bscope=)', '<th scope="col"',item['html'])


s['mixer-index']['html']+='<p>對照原 Figure 4，s=1 的第一個預測位置一邊計算 XENT，一邊抽出 w₂ᵍ，並把抽樣結果送到下一步。本跟做將 teacher_steps 定義為「先固定使用前 s 個正確 target token，再抽後綴」；例如 s=1 時，後綴接到的是第一個正確 target。這個固定前綴變體讓每段 loss 與 prefix 位置容易逐格查看；閱讀原圖時，接續輸入依圖中的 sampler 走。</p>'
for item in d['sections']:
    doc=BeautifulSoup(item['html'],'html.parser')
    for tab in doc.find_all('table'):
        if 'table-scroll' not in tab.parent.get('class',[]):
            wrap=doc.new_tag('div')
            wrap['class']=['table-scroll'];wrap['tabindex']='0';wrap['role']='region'
            cap=tab.find('caption');wrap['aria-label']=cap.get_text(' ',strip=True) if cap else item['title']
            tab.wrap(wrap)
    item['html']=str(doc)

target=ROOT/'sources/drafts/mlds2017-hw4-chatbot.json';target.parent.mkdir(parents=True,exist_ok=True)
target.write_text(json.dumps(lesson,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
original_pages=[6,8,9,10,11,12,14,15,17,23,24,26,27,32,34,36,37,39,40,41,42,43,44,46,48]
covered=sorted({n for pages in coverage.values() for n in pages})
reading={
'lesson_id':lesson['id'],'official_row_id':'mlds2017-spring-original-hw4',
'source_reading':sources,'slide_pages_read':list(range(1,52)),
'pptx_slides_read':51,'pptx_notes_read':51,
'contact_sheets_visually_reviewed':9,'adopted_original_pages_visually_reviewed':original_pages,
'original_figures':len(original_pages),'experiment_figures':11,'paper_figures':3,
'section_slide_coverage':coverage,'covered_pages':covered,
'paper_pages_read':{'vinyals2015v3':8,'mixer2016v7':16,'actorcritic2017v3':17,'li2016dialogue':11},
'notebook':json.loads((EXP/'outputs/notebook-execution.json').read_text(encoding='utf8')),
'training':{'s2s_epochs':30,'rl_steps':300,'selection':'dev sentence BLEU-2','selected_s2s_epoch':4,'selected_rl_step':275,'test_per_model':128},
'qa':{'native_figure_review':'25 original slides, 3 paper pages, and 11 experiment plots read individually','data_split':'movie-disjoint; no train/dev/test movie overlap','notebook_test_recomputation':'S2S and RL each 128 examples, exact BLEU match to saved result','zip_smoke':'recorded separately after archive creation'},
'notes':['Original assignment row links slides only; no invented video timestamps.','PDF pages 46–51 provide final assignment rules; PPTX notes 2 and 30 contain unrelated template residue.','Study implementation uses PyTorch CPU; original 2017 submission specifies TensorFlow r1.0.','No S2S/RL causal attribution is made from unmatched training continuation.']
}
reading['artifacts']={'draft':'sources/drafts/mlds2017-hw4-chatbot.json','notebook':'experiments/mlds2017-hw4-chatbot/follow-along.ipynb','zip':'experiments/mlds2017-hw4-follow-along.zip','experiment':'experiments/mlds2017-hw4-chatbot','author':'scripts/author_mlds2017_hw4_chatbot.py'}
for name,path in [('draft_validation','.qa/mlds2017-hw4-draft-validation.json'),('math_validation','.qa/mlds2017-hw4-math-validation.json'),('zip_smoke','.qa/mlds2017-hw4-package-smoke.json')]:
    if (ROOT/path).exists():reading['qa'][name]=json.loads((ROOT/path).read_text(encoding='utf8'))
ledger=ROOT/'sources/notes/20261121-mlds2017-hw4-complete-reading.json'
ledger.write_text(json.dumps(reading,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
print(json.dumps({'draft':str(target),'sections':len(sections),'exercises':len(exercises),'original_figures':len(original_pages),'experiment_figures':11,'paper_figures':3,'covered_slide_pages':len(covered),'missing_slide_pages':sorted(set(range(1,52))-set(covered))},ensure_ascii=False))
