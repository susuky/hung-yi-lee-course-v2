from copy import deepcopy
import random
from lesson_common import *
from worsewer_lesson import BODY,LID


def q(ids,question,correct,reason,wrong):
    return {'ids':ids.split(),'question':question,'correct':[correct,reason],'wrong':wrong}


SPECS=[
q('translation-keeps-the-meaning speech-to-text-in-another-language two-locations-two-metrics',
  '這篇 Fisher Spanish 實驗的輸入、輸出與兩個指標，哪個配對正確？',
  '輸入西班牙語語音、輸出英文文字；來源辨識看 WER，最終翻譯看 BLEU。',
  'ST 的目標是跨語言的語音到文字。來源 decoder 的西班牙語轉寫用 WER 評估，英文翻譯用 BLEU 評估。',
  [['輸入英文文字、輸出西班牙語語音；兩端都用 WER。','這描述了另一個方向與輸出模態；原研究是西班牙語語音到英文文字。'],
   ['輸入西班牙語語音、輸出西班牙語文字；最後只用 WER 選模型。','這是 ASR 的輸出方向。原研究的最後任務是英文翻譯，並用 dev BLEU 選 checkpoint。'],
   ['輸入西班牙語語音、輸出英文文字；BLEU 測來源辨識，WER 測英文翻譯。','兩個指標的位置對調了：WER 在來源辨識端，BLEU 在目標翻譯端。']]),
q('food-versus-foot wer-dynamic-program',
  '參考句有七字：the food in taiwan is really tasty。辨識 A＝the foot in taiwan is really tasty；B＝the food taiwan tasty。單位編輯成本下，兩句 WER 是多少？',
  'A＝1/7，B＝3/7。','A 只有 food→foot 一個替換；B 刪除 in、is、really 三字。分母都是七字參考。',
  [['A＝0，B＝3/7。','A 的原畫面是 foot，與參考 food 不同，所以有一個替換。'],
   ['A＝1/7，B＝3/4。','B 的辨識稿雖只有四字，WER 分母用七字參考。'],
   ['A＝1/6，B＝3/4。','分母不是剩下配對的字數，也不是辨識稿長度；兩者都用參考長度七。']]),
q('wer-dynamic-program worse-wer-better-bleu-table',
  '參考有四字，辨識稿保留四字正確順序、另外插入五字，沒有替換或刪除。WER 為何？',
  '5/4＝125%。','最小編輯成本是五個插入，分母是四字參考，因此 WER 可以超過 100%。',
  [['最多 100%，所以記成 100%。','WER 的定義直接除參考長度，這個值不做 100% 截斷。'],
   ['5/9≈55.56%。','9 是辨識稿長度；WER 使用參考長度 4。'],
   ['4/9≈44.44%。','這把正確字數除辨識稿長度，沒有計算編輯錯誤。']]),
q('ordinary-recognition-head embeddings-from-extra-text fixed-embedding-learned-projection',
  '原片明列固定預訓練詞向量。訓練 CS 版本時，哪個描述符合模型接線？',
  '固定詞向量表，更新來源 decoder 與投影層；翻譯端接收來源 hidden-state 序列。',
  '固定詞向量提供目標幾何，投影與來源 decoder 透過 CS 梯度學習；圖 1 的翻譯 attention 讀取連續來源狀態。',
  [['只更新詞向量表，來源 decoder 一直凍結。','原片指定凍結的是預訓練詞向量，來源 decoder 會學習。'],
   ['每次以英文翻譯答案重新訓練西班牙語 FastText 表。','詞向量由額外西班牙語單語文字預訓練，進入這個 ST 訓練後固定。'],
   ['先用 argmax 選出一個字，再把整數索引直接串到翻譯 attention。','圖 1 的第二條 attention 接來源狀態序列；argmax 出現在來源辨識結果的評估。']]),
q('cosine-distance-objective cosine-softmax-competition full-cosine-gradient why-cd-and-cs-diverge',
  '同一個預測向量 e，CD＝1−cos(e,E_y)，CS＝−ln softmax(cos(e,E_v)/τ)_y。兩個目標怎麼使用其他詞？',
  'CD 這一步直接拉近正解方向；CS 的分母包含整份詞表，其他詞會影響正解機率與梯度。',
  'CD 的 g_e＝−J_y；CS 的 g_e＝Σ_v[(p_v−1[v=y])/τ]J_v，所有候選都進入加總。',
  [['兩個 loss 都只依賴正解 cosine，其他詞完全不影響。','CS 的 softmax 分母加總所有詞，各詞的 cosine 會改變 p_y。'],
   ['CD 包含全部負例，CS 只看正解向量距離。','這正好倒過來：CD 的單步目標只有正解 cosine；CS 引入整份詞表競爭。'],
   ['兩個 loss 只差固定常數，梯度完全相同。','CS 梯度帶有全部詞的機率權重與 1/τ，通常與 −J_y 不同。']]),
q('temperature-and-bounded-logits cosine-softmax-competition',
  '固定 cosine 向量，唯一最高分是錯字 meal。把正溫度 τ 從 1 降為 0.1，會怎樣？',
  'meal 仍是第一名，分布更集中到它，正解 food 的機率可能更低。',
  '除以較小正數不改變排名，卻放大 logits 差距。現在最高分既然是 meal，它會取得更多機率。',
  [['food 一定變成第一名，因為小溫度會找出正解。','溫度只縮放現有分數，沒有讀取 gold label 來改變排名。'],
   ['所有字的機率更接近均勻。','正溫度下降會讓 softmax 更集中；溫度提高才會讓分布變平。'],
   ['所有機率保持不變。','正比例縮放 logits 會改變 softmax 機率；保持的是排序。']]),
q('temperature-and-bounded-logits fixed-embedding-learned-projection',
  '所有詞向量固定且非零。把非零預測 e 換成 3e，保持 τ 不變，cosine softmax 機率如何變？',
  '保持相同，因為 cosine 分子與分母都乘 3。',
  'cos(3e,E_v)＝3(e·E_v)/(3‖e‖‖E_v‖)，所以每個 logit 與機率都相同。',
  [['機率變成原本的三倍。','機率總和必須是 1；此處 cosine 實際上完全未變。'],
   ['等價於把 τ 除以 3，分布變尖。','e 的 norm 也同時放大，cosine 的 3 先相消，logits 沒有放大。'],
   ['第一名一定換成向量最長的詞。','cosine 對預測與詞向量都做長度正規化，不以詞向量長度決定第一名。']]),
q('triangle-source-decoder triangle-two-attention-paths source-state-receives-two-gradients',
  '三角模型在一個翻譯步驟中，目標 decoder 的兩條 attention 分別讀什麼？',
  'speech encoder 狀態與來源語言 decoder 狀態，兩路 context 再串接。',
  '原論文圖 1 的兩條實線分別從 H 與 ŝ 進入 attention，再以 concatenation 合併給 target decoder。',
  [['兩條都只讀固定 FastText 表。','固定詞表用於來源 CS 輸出頭；翻譯 attention 的兩個 memory 是 H 與 ŝ。'],
   ['只讀來源 argmax 轉寫，聲音 encoder 的路徑被刪除。','三角結構保留 encoder 到 target decoder 的直接 attention。'],
   ['一條讀訓練 loss，一條讀 dev BLEU。','loss 產生梯度，dev BLEU 用來選 checkpoint；兩者都不是 attention memory。']]),
q('replace-only-source-loss source-state-receives-two-gradients',
  '兩個來源步的 CS loss 和為 4，單一目標步 loss 為 1。按 L＝α/M×來源和＋β/Q×目標和，α＝0.4、β＝1、M＝2、Q＝1，L 是多少？',
  '1.8。','來源平均是 4/2＝2，乘 0.4 得 0.8；目標貢獻是 1，因此總和 1.8。',
  [['2.6。','這是 0.4×4＋1，漏掉來源長度 M＝2 的平均。'],
   ['1.0。','這漏掉來源 CS 的加權貢獻 0.8。'],
   ['2.5。','2.5＝(4＋1)/2，這既省略 α＝0.4，也把兩個任務共用分母；應分別算 0.4×(4/2)＋1。']]),
q('fisher-data-and-vocabularies architecture-and-training-settings all-translation-results',
  '原表 test BLEU：160h 的 ME/CS 為 35.49/36.32；40h 為 20.40/21.72。CS 相對 ME 的兩個差值為何？',
  '160h 多 0.83；40h 多 1.32。','直接各自相減：36.32−35.49＝0.83，21.72−20.40＝1.32。',
  [['160h 多 1.32；40h 多 0.83。','兩個差值對調；40h 的提升是 1.32。'],
   ['160h 多 0.98；40h 多 4.96。','這兩個值是 ME 相對 SE 的提升，題目問 CS 相對 ME。'],
   ['160h 少 1.84；40h 多 0.47。','這是 CD 相對 ME 的差值；題目指定 CS。']]),
q('worse-wer-better-bleu-table',
  '160h test 的來源 WER 從 ME 的 38.57% 變成 CS 的 44.43%。差值應如何報告？',
  '增加 5.86 個百分點；同一表的 BLEU 從 35.49 升到 36.32。',
  '44.43−38.57＝5.86 個百分點，對應翻譯 BLEU 增加 0.83；兩個變化都完整保留。',
  [['WER 相對增加 5.86%。','5.86 是百分點差；相對增加要再除以 38.57，約 15.19%。'],
   ['WER 下降 5.86 個百分點。','44.43 大於 38.57，方向是增加。'],
   ['WER 增加 0.83 個百分點。','0.83 是 BLEU 差值，WER 差值是 5.86 個百分點。']]),
q('average-one-word-over-many-recordings procrustes-fifty-anchors',
  '原研究的語意檢索分析挑出 500 個高頻詞。Procrustes 的訓練與檢索評估如何分工？',
  '最高頻 50 詞作已知 anchor，剩下 450 詞做檢索評估。',
  '原論文 PDF4 明列 50 詞訓練字典與剩餘 450 詞評估；同一個詞多次出現的預測向量先取平均。',
  [['500 詞全部學映射，再把同 500 詞稱為保留評估。','原流程把 50 anchor 與 450 評估詞分開。'],
   ['只用 450 個低頻詞學映射，50 高頻詞做評估。','訓練與評估的兩組對調了。'],
   ['完全沒有已知配對，這個分析直接從隨機映射開始。','這篇分析明確使用最高頻 50 詞的已知對應來做 Procrustes。']]),
q('csls-neighbor-correction retrieval-precision-all-results',
  'CSLS(x,y)＝2cos(x,y)−r_T(x)−r_S(y)。固定查詢 x，比較不同 target y 時，哪一項會依候選的鄰域密度調整排名？',
  'r_S(y)：target 越常與許多 source 很像，這個平均可能越大，扣分也越多。',
  'r_S(y) 取 target 到 K 個 source 近鄰的平均 cosine；固定 x 時 r_T(x) 對所有候選是同一個常數。',
  [['只有 r_T(x)，因為它對每個候選都不同。','查詢 x 固定時，r_T(x) 也固定，並不隨 y 改變。'],
   ['詞向量長度，CSLS 直接優先選最長的向量。','公式使用 cosine 與局部平均，沒有直接以長度加分。'],
   ['候選字在評估答案表中的索引，索引越小分數越高。','索引只可用於完全同分時的固定排序規則，不出現在 CSLS 分數公式。']]),
q('spectral-geometry-complete-table retrieval-precision-all-results why-cd-and-cs-diverge',
  '原 Table2 的幾何指標越小越接近。160h test：ME＝18.58、CD＝3.44、CS＝13.76；同設定 BLEU 分別 35.49、33.65、36.32。怎麼讀？',
  'CD 的幾何分數最接近，CS 的翻譯 BLEU 最高。',
  '3.44 是幾何表最小值；36.32 是翻譯表最大值。兩張表分別描述中間表示與最終輸出。',
  [['ME 的幾何最接近，因為 18.58 最大。','這張表明定越小越接近，不能用越大越好的方向讀。'],
   ['CD 的 BLEU 最高，因為它的幾何分數最小。','原 BLEU 數字 CD＝33.65，最高的是 CS＝36.32。'],
   ['三模型的幾何與 BLEU 排名完全相同。','幾何順序 CD、CS、ME；BLEU 順序 CS、ME、CD。']]),
q('wikipedia-versus-fisher-embeddings',
  'CS 用 Wikipedia 詞向量時 dev/test BLEU＝35.84/36.32，改用 Fisher train＋dev 詞向量後是 36.45/35.81。變化為何？',
  'dev 增加 0.61，test 減少 0.51。',
  '36.45−35.84＝0.61；35.81−36.32＝−0.51。這組換法在兩個 split 的方向相反。',
  [['dev 與 test 都增加 0.61。','test 實際從 36.32 降到 35.81。'],
   ['dev 增加 0.27，test 增加 0.15。','這是同張表 CD 換詞向量的差值，題目指定 CS。'],
   ['dev 減少 0.51，test 增加 0.61。','把兩個 split 的差值與方向對調了。']]),
q('bleu-clips-ngram-counts bleu-brevity-and-geometric-mean six-recomputable-walkthroughs',
  '無平滑 BLEU-4 的 p₁…p₄＝1、0.75、2/3、0.5，四階等權。候選總長 c＝10，有效參考總長 r＝12。百分制 BLEU 約多少？',
  '57.893。','四個 p 的乘積為 0.25，四次方根約 0.707107；BP＝exp(1−12/10)≈0.818731。兩者相乘再乘 100，約 57.893。',
  [['70.711。','這只取四階幾何平均，少乘 BP。'],
   ['81.873。','這是 BP 的百分制，少乘 n-gram 幾何平均。'],
   ['100。','p₂、p₃、p₄ 都小於 1，且候選偏短有 BP 懲罰。']]),
]

if __name__=='__main__':
    by_id={s['id']:s for s in BODY}
    rng=random.Random(2026112307)
    positions=list(range(4))*4
    rng.shuffle(positions)
    exercises=[]
    for i,(spec,pos) in enumerate(zip(SPECS,positions)):
        pairs=deepcopy(spec['wrong']);rng.shuffle(pairs);pairs.insert(pos,spec['correct'])
        refs=[]
        for sid in spec['ids']:
            for ref in by_id[sid]['source_refs']:
                if ref not in refs:refs.append(ref)
        exercises.append({'id':f'{LID}-q{i+1:02d}','question':spec['question'],
                          'options':[x[0] for x in pairs],'answer':pos,'explanation':spec['correct'][1],
                          'option_explanations':[x[1] for x in pairs],'section_id':spec['ids'][0],
                          'related_section_ids':spec['ids'],'source_refs':refs})
    save(f'sources/notes/{P}-worsewer-exercises.json',exercises)
    print(json.dumps({'questions':len(exercises),'option_reasons':sum(len(x['option_explanations']) for x in exercises),
                      'covered_sections':len({sid for x in exercises for sid in x['related_section_ids']})},ensure_ascii=False))
