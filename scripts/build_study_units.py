"""Build small reading sessions from complete, ordered lesson sections.

The complete lesson remains the source of truth. Long sections use existing HTML
block boundaries; displayed time preserves the lesson's existing estimate.
"""
from __future__ import annotations

import html
from html.parser import HTMLParser
import math
import re
from collections import Counter

LEVELS = {
    "beginner": "入門", "基礎": "入門", "入門實作": "入門",
    "實作": "中階", "入門至進階": "中階", "基礎至進階": "中階",
    "進階實作": "進階",
}

OBJECTIVES = {
    "ml-problem": ["依預測時點建立特徵與答案，辨認未來資訊洩漏。", "手算 MAE、MSE 與同一組舊參數上的梯度更新。", "用按時間切分的驗證比較單日與七日特徵模型。"],
    "neural-network-modeling": ["把輸入、隱藏單元與輸出寫成矩陣形狀。", "用分段線性函數解釋神經網路的表示能力。", "區分模型範圍、損失函數與參數搜尋。"],
    "backpropagation": ["沿計算圖逐步使用鏈鎖律求梯度。", "累加共享參數經不同路徑得到的梯度。", "以有限差分核對反向傳播結果。"],
    "gradient-optimization": ["從損失曲面判斷學習率過大、過小及梯度尺度。", "手算一次參數更新並比較更新前後的損失。", "由訓練曲線辨認最佳化問題。"],
    "adaptive-optimizers": ["追蹤梯度平方與動量的累積量。", "手算自適應學習率對各參數更新的影響。", "比較動量與自適應尺度解決的問題。"],
    "generalization-validation": ["依部署情境選擇資料切分單位。", "用訓練與驗證誤差判斷模型選擇。", "檢查反覆試驗造成的驗證集選擇偏差。"],
    "regularization-dropout": ["追蹤正則化項如何改變目標函數與梯度。", "計算 dropout 訓練與推論的縮放。", "用受控比較辨認正則化帶來的變化。"],
    "training-diagnosis": ["利用訓練與驗證曲線定位誤差來源。", "設計能區分表示能力與最佳化問題的實驗。", "依觀察結果選擇下一個可否證的修正。"],
    "pytorch-training-loop": ["串起資料、前向計算、loss、反向傳播與更新。", "區分 train/eval 模式與梯度累積。", "用小資料過擬合檢查訓練流程。"],
    "cnn": ["計算卷積輸出形狀、共享權重數與感受野。", "手算多通道卷積及 pooling 的輸出。", "用可視化與對照實驗檢查模型利用的影像線索。"],
    "attention-basics": ["追蹤 query、key、value 與 attention 矩陣形狀。", "手算縮放點積、softmax 權重與加權和。", "比較 self-attention、cross-attention 與多頭設計。"],
    "position-encoding": ["證明沒有位置資訊時 attention 的排列性質。", "手算正弦位置編碼與相對位移。", "比較 ALiBi、T5 相對偏置與 RoPE 的位置作用。"],
    "transformer-generation": ["逐層追蹤 encoder、decoder 與 cross-attention 的形狀。", "手算 causal mask、LayerNorm 與 teacher forcing。", "區分自迴歸與非自迴歸生成的條件依賴。"],
    "context-selection": ["列出工具迴圈每一步實際可見的上下文。", "計算記憶檢索與內容壓縮的成本及選擇。", "根據原實驗設定解讀長上下文與多代理結果。"],
    "rnn": ["展開 RNN 時間步並累加共享權重的 BPTT 梯度。", "追蹤 LSTM 閘門、cell state 與 hidden state。", "比較 CTC、seq2seq 與 attention 的對齊方式。"],
    "research-capstone": ["從錯誤成本與運算限制決定可行的部署方案。", "用能區分假設的實驗選擇下一步。", "提交可重現的驗收表、監測抽樣與決策紀錄。"],
}

OBJECTIVES.update({"vectors-matrices-products-2016":["根據向量與矩陣形狀判斷哪些乘積有定義。","把矩陣乘法寫成欄向量的線性組合，逐項核對結果。"],"span-linear-combinations-2016":["以線性組合判斷向量是否屬於一組向量的 span。","比較生成同一空間的不同向量集合。"],"solving-linear-equations-2016":["用消去法解線性方程，辨認無解、唯一解與自由變數。","把解集合寫成特解加齊次解。"],"basis-dimension-2016":["檢查一組向量是否同時滿足獨立性與生成性。","找出基底並以基底向量數量計算維度。"],"matrix-inverse-2016":["以列運算求反矩陣並乘回原矩陣核對。","從線性映射與方程解的唯一性說明可逆條件。"],"eigenvalues":["由 Av = λv 找出不改變方向的向量。","計算特徵多項式、特徵值與對應的特徵空間。"],"diagonalization":["以線性獨立的特徵向量組成換基矩陣。","檢查可對角化條件，利用對角形式計算矩陣冪。"],"orthogonal-projection":["從正交條件推導投影係數與最小平方解。","核對投影殘差與目標子空間正交。"],"pca":["先中心化資料，再用最大投影變異數決定主成分。","比較保留維度、解釋變異數與重建誤差。"],"svd-low-rank":["追蹤 U、Σ、V 的形狀與幾何作用。","以截斷奇異值建立低秩近似並計算重建誤差。"],"genai-principles-2025":["把文字生成拆成 token 機率與逐步取樣。","追蹤訓練資料、模型參數與提示如何影響輸出。"],"llm-pretraining-2024":["寫出語言模型預訓練的輸入、標籤與下一個 token 損失。","比較資料清理、模型規模與運算預算的選擇。"],"llm-instruction-tuning-2024":["把指令與回答資料轉成模型的監督訊號。","比較預訓練與指令微調對回答行為的影響。"],"kv-cache":["從 attention 計算找出可跨生成步驟重用的 K、V。","由層數、KV heads、context 與 batch 計算 cache 容量。"],"flash-attention":["追蹤 attention 分塊計算與線上 softmax 的累積量。","以記憶體搬移量分析分塊計算的效益。"],"long-context":["區分位置表示、注意力成本與可利用上下文的限制。","用檢索或長文任務設計不同 context 長度的比較。"],"linear-attention-mamba":["追蹤線性 attention 或狀態空間模型的狀態更新。","比較序列長度增加時的計算量、記憶體與資訊保留。"],"reasoning-scaling":["比較增加推論計算量的不同做法與成本。","用任務成功率、取樣次數和驗證成本評估推理策略。"],"compression":["追蹤量化精度、參數數量與記憶體用量的關係。","用同一評估集比較壓縮前後的品質與推論成本。"],"normalization":["指出 BatchNorm 與 LayerNorm 各自沿哪些維度計算統計量。","追蹤訓練、推論與小 batch 對正規化結果的影響。"],"training-transformer-workshop":["核對 token shift、causal mask 與 loss 張量形狀。","用小批資料檢查 Transformer 訓練流程與過擬合結果。"],"pretrain-alignment":["區分預訓練、監督微調與偏好最佳化使用的資料和目標。","追蹤獎勵或偏好訊號如何改變模型輸出。"],"finetuning-workshop":["核對微調前後可訓練參數與資料格式。","固定資料切分，比較微調設定的品質、記憶體與時間。"],"finetuning-forgetting":["同時量測新任務表現與舊能力保留。","以受控實驗比較減輕遺忘的方法及其代價。"],"multi-gpu-training":["追蹤資料、張量與 pipeline 平行的計算及通訊。","由模型、梯度和最佳化器狀態估算各裝置的記憶體需求。"],"agent-tool-loop":["追蹤模型呼叫、工具輸入、工具結果與下一步決策。","為工具迴圈設定可檢驗的停止條件與成功指標。"],"agent-principles-2024":["把 Agent 任務拆成規劃、行動、觀察與修正。","以具體例子檢查工具、記憶與回饋的作用。"],"rag-workshop":["將資料切片、檢索、上下文組合與回答接成流程。","分開量測檢索召回與回答對來源的支持程度。"],"context-memory":["依任務需求選擇保留、壓縮與檢索的資訊。","用上下文預算與後續決策品質比較記憶策略。"],"agent-runtime":["追蹤任務狀態、工具執行與觀察結果的生命週期。","檢查中斷後恢復執行時所需的狀態。"],"harness-feedback":["把執行結果轉成可用於下一輪修正的回饋。","以測試或外部觀察定位失敗，記錄修正前後的差異。"],"agent-planning-2025":["比較任務分解、計畫執行與根據觀察重新規劃。","用完整執行軌跡評估規劃步驟的效益和成本。"],"evaluation-agent":["由任務目標建立成功條件、測試案例與評分依據。","利用執行軌跡區分工具、規劃與回答造成的錯誤。"],"self-correction":["比較自我檢查與取得外部回饋後的修正結果。","追蹤每一輪修改是否改善同一組驗收指標。"],"llm-evaluation-pitfalls-2025":["辨認資料污染、評分偏差與重複選擇造成的假進步。","建立能重現提示、樣本與判分條件的模型比較。"],"autoencoder-2016":["追蹤 encoder、latent representation 與 decoder 的形狀。","用重建目標與瓶頸維度分析表示學習。"],"vae":["由潛在變數模型寫出重建項與 KL 項。","使用重參數化追蹤隨機取樣與梯度。"],"gan":["寫出生成器與判別器的對抗目標及交替更新。","從樣本多樣性與訓練訊號辨認模式崩潰。"],"gan-wasserstein":["用分布距離比較原始 GAN 與 Wasserstein 目標。","說明 Lipschitz 條件及其對 critic 訓練的影響。"],"diffusion-basics":["手算逐步加噪與任意時間步的封閉形式。","追蹤噪聲預測模型的輸入、標籤與生成流程。"],"diffusion-objective":["把去噪訓練目標寫成可取樣計算的損失。","比較預測噪聲、原始資料與其他參數化的關係。"],"diffusion-posterior":["從前向分布推導反向步驟所需的條件分布。","核對 posterior mean、variance 與噪聲預測的換算。"],"diffusion-sampling":["追蹤每一步的時間索引、預測值與取樣更新。","比較步數、隨機性與生成品質的取捨。"],"flow-matching":["寫出資料與噪聲之間的插值路徑及速度目標。","由學得的速度場逐步積分產生樣本。"],"diffusion-image-generation-workshop":["固定 seed 比較提示、guidance 與抽樣步數。","保存生成設定與結果，依任務要求評估輸出。"],"asr-overview-2020":["把語音辨識拆成聲學表示、對齊與文字解碼。","以錯誤率與例子定位插入、刪除及替換錯誤。"],"seq2seq-rnn-attention-2017":["追蹤 encoder state、decoder state 與 attention 權重。","比較 teacher forcing 訓練與逐步解碼的資訊差異。"],"hmm-foundations-ocw2016":["用 forward 與 Viterbi 遞迴分別計算總機率與最佳路徑。","追蹤隱藏狀態、轉移與觀察機率的關係。"],"asr-hmm-2020":["把語音訊框、音素狀態與轉移機率接成 HMM。","追蹤聲學模型與語言模型在解碼中的作用。"],"asr-listen-attend-spell-2020":["追蹤 Listen、Attend、Spell 的資料流與張量關係。","用對齊權重分析輸出文字如何使用聲音資訊。"],"asr-ctc-transducers-2020":["依 CTC 規則合併重複標籤並移除 blank。","區分最佳路徑、文字總機率與 transducer 的條件依賴。"],"speech-representation":["比較聲音表示的監督與自監督學習訊號。","以固定下游任務檢查表示保留的資訊。"],"speech-model-evolution":["追蹤不同語音模型的表示、訓練目標與輸出單位。","比較模型變化對辨識或生成流程的影響。"],"speech-generation":["把文字或語音條件接到聲學表示與聲音輸出。","分別檢查內容、說話者與韻律的控制方式。"],"speech-generation-workshop":["保存語音生成的輸入、參數與音訊結果。","依內容正確性、聲音品質與說話者特徵比較設定。"],"reinforcement-basics":["由狀態、動作、獎勵與折扣定義回報。","區分策略、狀態價值與動作價值。"],"policy-gradient-supplement-2018":["由軌跡機率推導 policy gradient 的估計式。","分析 baseline 對估計期望值與變異的影響。"],"q-learning-dqn-2018":["手算 TD target 與一次 Q 值更新。","解釋 replay buffer 與 target network 如何改變訓練。"],"q-learning-continuous-actions-2018":["指出連續動作下直接最大化 Q 值的困難。","追蹤可學策略與價值函數如何共同處理動作選擇。"],"actor-critic":["計算 TD error 或 advantage 並接到策略更新。","比較 actor 與 critic 各自的學習訊號。"],"reinforcement-learning-workshop":["記錄環境互動、訓練回合與政策評估的差別。","用多個 seed 比較回報與學習曲線。"],"imitation-learning":["以專家示範定義行為複製的資料與目標。","利用狀態分布改變分析模仿政策的錯誤累積。"],"sparse-reward-shaping":["辨認稀疏回報對探索與信用分配造成的困難。","追蹤新增獎勵如何影響原任務的政策偏好。"],"circuit-variables-laws-2014":["以一致方向標示電壓、電流與元件功率。","利用 KCL 與 KVL 建立並核對電路方程。"],"circuit-node-analysis-2014":["選定參考節點並由 KCL 寫出節點電壓方程。","求解後核對支路電流與功率平衡。"],"circuit-mesh-analysis-2014":["以網目電流表示共用支路的電流。","根據 KVL 建立線性方程並核對方向與單位。"],"circuit-equivalence-2014":["以端點電壓電流關係比較等效電路。","正確使用串並聯化簡與電源轉換。"],"circuit-superposition-2014":["逐一保留獨立源並將其他獨立源歸零。","以帶符號的電壓或電流加總各源貢獻。"],"circuit-thevenin-norton-2014":["由開路電壓與等效電阻建立戴維寧模型。","換算諾頓模型並預測不同負載的電流與功率。"],"circuit-controlled-sources-2014":["由控制量辨認四種受控源及增益單位。","把受控關係保留在節點或網目方程中。"],"circuit-controlled-analysis-2014":["聯立電路定律與受控源關係求解。","用測試源或端點關係核對含受控源的等效電阻。"]})

_STOP = set("一個 這個 什麼 如何 為什 什麼 可以 哪個 下列 本文 本篇 原課 以及 之後 之前 因為 所以 其中 時候 已經 相同 不同 完整 計算 答案 正確 錯誤 需要 使用 如果 我們 他們 這裡 那個 因此 才能 是否 對應 分別".split())


def normalize_level(lesson: dict) -> str:
    value = str(lesson.get("level") or "中階")
    return LEVELS.get(value, value if value in {"入門", "中階", "進階"} else "中階")


def plain_text(value: str) -> str:
    value = re.sub(r"<(?:script|style)\b[^>]*>[\s\S]*?</(?:script|style)>", " ", str(value or ""), flags=re.I)
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", value))).strip()


def learning_objectives(lesson: dict) -> list[str]:
    explicit = lesson.get("learning_objectives")
    if isinstance(explicit, list) and any(isinstance(x, str) and x.strip() for x in explicit):
        return [x for x in explicit if isinstance(x, str) and x.strip()]
    if lesson.get("id") in OBJECTIVES:
        return list(OBJECTIVES[lesson["id"]])
    sections = lesson.get("sections") or []
    candidates = [plain_text(s.get("title", "")) for s in sections
                  if s.get("title") and not re.search(r"^(來源|參考|閱讀範圍|原始來源|延伸閱讀|影片時間)", s.get("title", ""))]
    if not candidates:
        return [str(lesson.get("title", ""))] if lesson.get("title") else []
    indexes = list(dict.fromkeys([0, len(candidates) // 2, len(candidates) - 1]))
    # Section headings are used verbatim: no fabricated promise of mastery.
    return [candidates[i] for i in indexes]


def _tokens(value: str) -> set[str]:
    text = plain_text(value).casefold()
    words = set(re.findall(r"[a-z][a-z0-9_+-]{1,}|[0-9]+(?:\.[0-9]+)?", text))
    for run in re.findall(r"[\u3400-\u9fff]+", text):
        for n in (2, 3):
            words.update(run[i:i+n] for i in range(len(run)-n+1))
    return words - _STOP


def _section_weight(section: dict) -> float:
    source = section.get("html", "")
    text = plain_text(source)
    return max(160, len(text) + 180 * len(re.findall(r"<img\b", source, flags=re.I))
               + 80 * len(re.findall(r"<(?:pre|table)\b", source, flags=re.I)))


class _TopLevelNodes(HTMLParser):
    """Same index domain as template.childNodes filtered to elements/nonblank text."""
    VOID = {"area","base","br","col","embed","hr","img","input","link","meta","param","source","track","wbr"}
    def __init__(self, source):
        super().__init__(convert_charrefs=False)
        self.source=source
        self.offsets=[0]
        for line in source.splitlines(keepends=True):self.offsets.append(self.offsets[-1]+len(line))
        self.stack=[]
        self.nodes=[]
        self.start=0
        self.tag=""
        self.feed(source)
        if self.stack:self._finish(len(source))
        self.nodes=[node for node in self.nodes if node["tag"]!="#text" or html.unescape(node["html"]).strip()]
    def _pos(self):
        row,col=self.getpos()
        return self.offsets[row-1]+col
    def _finish(self,end):
        self.nodes.append({"html":self.source[self.start:end],"tag":self.tag,"start":self.start,"end":end})
        self.stack=[]
    def handle_starttag(self,tag,attrs):
        pos=self._pos()
        if not self.stack:
            self.start=pos
            self.tag=tag
        if tag in self.VOID:
            if not self.stack:self._finish(pos+len(self.get_starttag_text()))
        else:self.stack.append(tag)
    def handle_startendtag(self,tag,attrs):
        if not self.stack:
            self.start=self._pos();self.tag=tag
            self._finish(self.start+len(self.get_starttag_text()))
    def handle_endtag(self,tag):
        if tag in self.stack:
            self.stack=self.stack[:len(self.stack)-1-self.stack[::-1].index(tag)]
            if not self.stack:self._finish(self.source.find(">",self._pos())+1)
    def _text(self,start,end):
        if self.stack:return
        if self.nodes and self.nodes[-1]["tag"]=="#text" and self.nodes[-1]["end"]==start:
            self.nodes[-1]["end"]=end
            self.nodes[-1]["html"]+=self.source[start:end]
        else:self.nodes.append({"html":self.source[start:end],"tag":"#text","start":start,"end":end})
    def handle_data(self,data):
        self._text(self._pos(),self._pos()+len(data))
    def handle_entityref(self,name):
        self._text(self._pos(),self._pos()+len(name)+2)
    def handle_charref(self,name):
        self._text(self._pos(),self._pos()+len(name)+3)


def section_nodes(section: dict) -> list[dict]:
    return _TopLevelNodes(str(section.get("html") or "")).nodes


def _split_markup(markup: str, limit: float) -> list[dict]:
    """Split only existing blocks/rows; cloned wrapper headings supply context."""
    if _section_weight({"html":markup})<=limit:
        return [{"html":markup,"text":plain_text(markup)}]
    roots=section_nodes({"html":markup})
    opening=closing=header=""
    header_text=""
    children=roots
    if len(roots)==1 and roots[0]["tag"] not in {"#text","tr","td","th","img","svg","math","iframe"}:
        root=roots[0]
        match=re.match(r"<[^>]+>",root["html"])
        tail=re.search(r"</"+re.escape(root["tag"])+r"\s*>\s*$",root["html"],re.I)
        if match and tail:
            opening=root["html"][:match.end()]
            closing=root["html"][tail.start():]
            inside=root["html"][match.end():tail.start()]
            children=section_nodes({"html":inside})
            keep={"summary"} if root["tag"]=="details" else ({"thead","caption","colgroup"} if root["tag"]=="table" else set())
            contexts=[child for child in children if child["tag"] in keep]
            header="".join(child["html"] for child in contexts)
            header_text=" ".join(plain_text(child["html"]) for child in contexts)
            children=[child for child in children if child["tag"] not in keep]
    if not children or (len(children)==1 and children[0]["html"]==markup):
        return [{"html":markup,"text":plain_text(markup)}]
    # Long code/text blocks can be continued at line boundaries.
    if len(children)==1 and children[0]["tag"]=="#text":
        text=children[0]["html"]
        lines=text.splitlines(keepends=True)
        if len(lines)<2:
            return [{"html":markup,"text":plain_text(markup)}]
        children=[{"html":line,"tag":"#text"} for line in lines]
    pieces=[]
    for child in children:
        if _section_weight({"html":child["html"]})>limit and child["tag"]!="#text":
            split=_split_markup(child["html"],limit)
        else:split=[{"html":child["html"],"text":plain_text(child["html"])}]
        pieces.extend(split)
    if len(pieces)<2:
        return [{"html":opening+header+pieces[0]["html"]+closing,
                 "text":" ".join([header_text,pieces[0]["text"]])}] if pieces else [{"html":markup,"text":plain_text(markup)}]
    weights=[_section_weight({"html":piece["html"]}) for piece in pieces]
    target=sum(weights)/max(1,math.ceil(sum(weights)/max(160,limit)))
    groups=[];group=[];weight=0
    for piece,value in zip(pieces,weights):
        if group and (weight+value>limit or (weight>=target*0.7 and abs(weight-target)<=abs(weight+value-target))):
            groups.append(group);group=[];weight=0
        group.append(piece);weight+=value
    if group:groups.append(group)
    return [{"html":opening+header+"".join(piece["html"] for piece in group)+closing,
             "text":" ".join(([header_text] if index==0 else [])+[piece["text"] for piece in group])}
            for index,group in enumerate(groups)]



def _fragment_title(markup: str, fallback: str) -> str:
    match=re.search(r"<(?:summary|caption|h[1-6])\b[^>]*>([\s\S]*?)</(?:summary|caption|h[1-6])>",markup,re.I)
    return plain_text(match.group(1)) if match and plain_text(match.group(1)) else fallback


def _fragment_html(markup: str, suffix: str) -> str:
    # A worked example can occupy adjacent slices in one session. Namespace
    # copied IDs and their local references so captions still label one table.
    pattern=r"""(?<![\w:-])id=(["'])(.*?)\1"""
    names={match.group(2):match.group(2)+"--"+suffix for match in re.finditer(pattern,markup)}
    markup=re.sub(pattern,lambda m:"id="+m.group(1)+names[m.group(2)]+m.group(1),markup)
    refs=r"""\b(aria-labelledby|aria-describedby|aria-controls|headers|for)=(["'])(.*?)\2"""
    markup=re.sub(refs,lambda m:m.group(1)+"="+m.group(2)+" ".join(names.get(x,x) for x in m.group(3).split())+m.group(2),markup)
    markup=re.sub(r"""\bhref=(["'])#([^"']+)\1""",lambda m:"href="+m.group(1)+"#"+names.get(m.group(2),m.group(2))+m.group(1),markup)
    return markup


CAFFE_REFERENCE_MINUTES = {
    "compact-first-update-all-parameters": 25,
    "filler-actual-six-hundred-values": 20,
}


def _caffe_reference_task(lesson: dict, section_id: str) -> str:
    base="#/lesson/caffe-training-and-deployment-2015?section="
    bundle='<a href="downloads/caffe-reference-check.zip">下載核對程式與原表 CSV</a>'
    if section_id=="filler-actual-six-hundred-values":
        return (
            '<section class="unit-task"><h2>把初始化數字變成統計核對</h2>'
            '<p>20 分鐘完成：理論尺度 4 分鐘、七組統計 8 分鐘、FAN_IN/FAN_OUT 比較 4 分鐘、結論 4 分鐘。'
            '本例 seed=771，每組矩陣 30×20，共 600 格；完整七組初值保留在下方可展開表。</p>'
            '<ol><li>由 fan_in=20、fan_out=30、AVERAGE=25，先算 Xavier 方差 1/n 與邊界 √(3/n)，'
            '再算 MSRA 方差 2/n。Gaussian 的 std=.01，理論方差=.0001。</li>'
            '<li>'+bundle+'，執行下列命令。把七組平均、母體方差和理論值抄成一張比較表；母體方差的分母用 600。</li>'
            '<li>核對 Xavier FAN_IN 的方差約 .04980477541、MSRA FAN_IN 約 .1035553882。'
            '求 Xavier FAN_OUT/FAN_IN 方差比，和理論 20/30 比較；同時檢查 Xavier 的所有值是否落在各自均勻邊界內。</li>'
            '<li>交付七列統計表與兩句解釋：為何同一 seed 下不同 filler 的尺度不同；'
            '為何這次 600 格的平均與方差偏離分布的期望值。</li></ol>'
            '<pre><code>python caffe-reference-check.py --fillers</code></pre>'
            '<p><a href="'+base+'filler-fan-in-and-fan-out">回到 fan 與理論方差推導</a> · '
            '<a href="'+base+'filler-actual-six-hundred-values">原算例與完整初值</a></p></section>'
        )
    section=next(s for s in lesson["sections"] if s["id"]==section_id)
    markup=section["html"].split("<details",1)[1]
    rows=[]
    for row in re.findall(r"<tr\b[^>]*>([\s\S]*?)</tr>",markup,re.I):
        cells=[plain_text(x) for x in re.findall(r"<td\b[^>]*>([\s\S]*?)</td>",row,re.I)]
        if len(cells)==6 and re.fullmatch(r"(?:conv|ip)\d\.\d",cells[0]):rows.append(cells)
    first=next(r for r in rows if r[0]=="ip1.0" and r[1].replace(" ","")=="(15,96)")
    zero=max((r for r in rows if r[0].endswith(".0") and float(r[3])==0),key=lambda r:abs(float(r[2])))
    bias=next(r for r in rows if r[0]=="ip1.1")
    samples=[first,zero,bias]
    inputs="".join("<tr><td>"+html.escape(r[0]+" "+r[1])+"</td><td>"+html.escape(r[2])+
                   "</td><td>"+html.escape(r[3])+"</td></tr>" for r in samples)
    answers="".join("<tr><td>"+html.escape(r[0]+" "+r[1])+"</td><td>"+
                    format(.0005*float(r[2]),".12g")+"</td><td>"+html.escape(r[4])+
                    "</td><td>"+html.escape(r[5])+"</td></tr>" for r in samples)
    return (
        '<section class="unit-task"><h2>核對 SGD 首步：權重衰減與 bias 倍率</h2>'
        '<p>25 分鐘完成：重建更新規則 5 分鐘、手算三列 8 分鐘、全表程式核對 8 分鐘、對照實驗與紀錄 4 分鐘。'
        '下方完整參考表保留全部 5370 個座標，這次以抽查與程式驗算定位更新機制。</p>'
        '<p>實際 compact 設定：SGD、batch=64、第一步 t=0、base_lr=.01、momentum=.9、初始 history=0、'
        'L2 weight_decay=.0005。Weight 的 lr_mult=1，bias 的 lr_mult=2；'
        '<strong>這份 network 所有 blob 的 decay_mult 都是 1</strong>。Bias 初值為 0，因此首步 bias 的 L2 項為 0。</p>'
        '<p><code>g = g_raw + .0005 × θ₀</code>；'
        '<code>u = .9 × 0 + .01 × m × g</code>；<code>θ₁ = θ₀ − u</code>。'
        'm 對 weight 取 1、bias 取 2。raw 梯度已是這次 batch 反向傳播的結果，直接代入公式。</p>'
        '<ol><li>先手算下列三個座標的正則項、有效梯度、扣除量與更新後值。特別預測 raw=0 的 weight 是否仍會改變。</li>'
        '<li>'+bundle+'，執行基準命令，核對 5370 列及 zero_raw_gradient_but_changed。'
        '原計算使用 float32，表中小數經四捨五入；本題容許扣除量絕對誤差 1e-8、參數值 1e-7。</li>'
        '<li>分別關閉 weight decay、把 bias 的倍率改成 1。記錄每次 mismatches、受影響的 blob，'
        '並用第一個反例說明錯在公式哪一項。</li>'
        '<li>交付三列手算、三次程式結果與一段解釋。第二步若要延伸，保留第一步 history，加入 .9 倍舊 history，'
        '並使用 inv 排程在 t=1 的學習率。</li></ol>'
        '<div class="table-scroll"><table><caption>三列手算輸入</caption><thead><tr>'
        '<th scope="col">blob／座標</th><th scope="col">θ₀</th><th scope="col">raw 梯度</th>'
        '</tr></thead><tbody>'+inputs+'</tbody></table></div>'
        '<pre><code>python caffe-reference-check.py\n'
        'python caffe-reference-check.py --without-weight-decay\n'
        'python caffe-reference-check.py --bias-lr 1</code></pre>'
        '<details><summary>三列核對值</summary><div class="table-scroll"><table><thead><tr>'
        '<th scope="col">blob／座標</th><th scope="col">L2 梯度項</th><th scope="col">原表扣除量</th><th scope="col">原表更新後</th>'
        '</tr></thead><tbody>'+answers+'</tbody></table></div></details>'
        '<p><a href="'+base+'common-batches-and-update-budget">回到共同 batch 與原訓練算例</a> · '
        '<a href="'+base+'original-solver-prototxt">Solver 設定的逐行解讀</a> · '
        '<a href="assets/labs/caffe_fall_2015/training/compact/solver.prototxt">本次 solver.prototxt</a> · '
        '<a href="assets/labs/caffe_fall_2015/training/compact/network.prototxt">本次 network.prototxt</a></p></section>'
    )



def build_study_units(lesson: dict) -> list[dict]:
    # Authored units preserve teaching boundaries and saved unit IDs.
    if isinstance(lesson.get("units"), list):
        return lesson["units"]
    sections = lesson.get("sections") or []
    if not sections:return []
    weights = [_section_weight(s) for s in sections]
    estimated = lesson.get("minutes") or math.ceil(sum(weights)/350)
    total = max(1, int(round(float(estimated))))
    references=CAFFE_REFERENCE_MINUTES if lesson.get("id")=="caffe-training-and-deployment-2015" else {}
    if references:
        other=sum(w for section,w in zip(sections,weights) if section["id"] not in references)
        remaining=total-sum(references.values())
        weights=[references.get(section["id"],w/other*remaining) for section,w in zip(sections,weights)]
    overall_weight=sum(weights)
    atoms=[]
    # Ordinary sections stay intact. Very long sections use their existing
    # top-level HTML blocks, while headings travel with the next content block.
    for sindex,(section,weight) in enumerate(zip(sections,weights)):
        duration=total*weight/overall_weight
        nodes=section_nodes(section) if duration>30 else []
        if duration<=30 or len(nodes)<2:
            atoms.append({"section":sindex,"start":None,"end":None,"weight":weight,
                          "html":section.get("html",""),"title":plain_text(section.get("title",""))})
            continue
        blocks=[];i=0
        while i<len(nodes):
            start=i;i+=1
            if re.fullmatch(r"h[1-6]",nodes[start]["tag"]):
                while i<len(nodes) and re.fullmatch(r"h[1-6]",nodes[i]["tag"]):i+=1
                if i<len(nodes):i+=1
            markup="".join(node["html"] for node in nodes[start:i])
            blocks.append({"section":sindex,"start":start,"end":i,
                           "weight":_section_weight({"html":markup}),"html":markup,
                           "title":_fragment_title(markup,plain_text(section.get("title","")))})
        raw_total=sum(block["weight"] for block in blocks)
        expanded=[];fragmented=False
        for block in blocks:
            block_time=duration*block["weight"]/raw_total
            pieces=_split_markup(block["html"],block["weight"]*25/block_time) if block_time>30 else [{"html":block["html"],"text":plain_text(block["html"])}]
            if len(pieces)>1:fragmented=True
            for piece_index,piece in enumerate(pieces):
                base=_fragment_title(block["html"],block["title"])
                title=base+("（第 "+str(piece_index+1)+"/"+str(len(pieces))+" 段）" if len(pieces)>1 else "")
                expanded.append({**block,"html":piece["html"],"weight":_section_weight({"html":piece["html"]}),
                                 "title":title,"titleBase":base,"fragmentIndex":piece_index,"fragmentCount":len(pieces)})
        if fragmented:
            for part,block in enumerate(expanded):
                block["part"]=part;block["parts"]=len(expanded);block["fragmented"]=True
        factor=weight/sum(block["weight"] for block in expanded)
        for block in expanded:block["weight"]*=factor
        atoms.extend(expanded)
    target = total / max(1, math.ceil(total / 25))
    groups=[];current=[];duration=0.0
    for aindex,atom in enumerate(atoms):
        if sections[atom["section"]]["id"] in references:
            if current:groups.append(current);current=[];duration=0.0
            groups.append([aindex])
            continue
        time=total*atom["weight"]/overall_weight
        if current and (duration+time>30 or (duration>=15 and abs(duration-target)<=abs(duration+time-target))):
            groups.append(current);current=[];duration=0.0
        current.append(aindex);duration+=time
    if current:
        if groups and duration<10 and sum(total*atoms[i]["weight"]/overall_weight for i in groups[-1])+duration<=30:
            groups[-1].extend(current)
        else:groups.append(current)
    raw=[total*sum(atoms[i]["weight"] for i in group)/overall_weight for group in groups]
    minutes=[max(1,int(value)) for value in raw]
    remainder=total-sum(minutes)
    if remainder>=0:
        for i in sorted(range(len(raw)),key=lambda i:raw[i]-int(raw[i]),reverse=True)[:remainder]:minutes[i]+=1
    else:
        for i in sorted(range(len(raw)),key=lambda i:minutes[i]-raw[i],reverse=True):
            take=min(minutes[i]-1,-remainder);minutes[i]-=take;remainder+=take
            if remainder==0:break
    units=[];unit_text=[];unit_title=[]
    section_to_units={}
    for index,group in enumerate(groups):
        first=atoms[group[0]];first_section=sections[first["section"]]
        part=first.get("part",first["start"])
        uid=first_section["id"] if not part else first_section["id"]+"--part-"+str(part+1)
        ranges=[];section_ids=[]
        for ai in group:
            atom=atoms[ai];sid=sections[atom["section"]]["id"]
            if sid not in section_ids:section_ids.append(sid)
            if atom["start"] is not None and not atom.get("fragmented"):
                if ranges and ranges[-1]["sectionId"]==sid and ranges[-1]["end"]==atom["start"]:
                    ranges[-1]["end"]=atom["end"]
                else:ranges.append({"sectionId":sid,"start":atom["start"],"end":atom["end"]})
        titles=list(dict.fromkeys(atoms[i]["title"] for i in group if atoms[i]["title"]))
        title=titles[0] if titles else plain_text(first_section.get("title",""))
        if first.get("fragmentCount",1)>1:
            same=[atoms[i] for i in group if atoms[i]["section"]==first["section"] and atoms[i]["start"]==first["start"] and atoms[i]["end"]==first["end"]]
            start_part=first["fragmentIndex"]+1;end_part=same[-1]["fragmentIndex"]+1
            span=str(start_part) if start_part==end_part else str(start_part)+"–"+str(end_part)
            title=first["titleBase"]+"（第 "+span+"/"+str(first["fragmentCount"])+" 段）"
        elif first["start"] and title==plain_text(first_section.get("title","")):title+="（續）"
        unit={"id":uid,"title":title,"minutes":minutes[index],"sectionIds":section_ids,
              "exerciseIndices":[],"objectives":titles[:2]}
        if ranges:unit["sectionRanges"]=ranges
        fragment_sections=list(dict.fromkeys(atoms[i]["section"] for i in group if atoms[i].get("fragmented")))
        if fragment_sections:
            unit["sectionFragments"]=[];unit["sectionParts"]=[]
            for si in fragment_sections:
                parts=[atoms[i] for i in group if atoms[i]["section"]==si]
                unit["sectionFragments"].append({"sectionId":sections[si]["id"],"html":"".join(_fragment_html(a["html"],"study-"+sections[si]["id"]+"-"+str(a["part"]+1)) for a in parts)})
                unit["sectionParts"].append({"sectionId":sections[si]["id"],"start":parts[0]["part"],"end":parts[-1]["part"]+1,"total":parts[0]["parts"]})
        units.append(unit)
        unit_text.append(_tokens(" ".join(atoms[i]["html"] for i in group)))
        unit_title.append(_tokens(" ".join(titles)))
        for sid in section_ids:section_to_units.setdefault(sid,[]).append(index)
    frequency=Counter(token for bag in unit_text for token in bag)
    idf={token:math.log(1+len(units)/(1+n)) for token,n in frequency.items()}
    for qindex,exercise in enumerate(lesson.get("exercises") or []):
        qtokens=_tokens(" ".join([str(exercise.get("question","")),str(exercise.get("explanation","")),
                                 *map(str,exercise.get("options") or [])]))
        reference=exercise.get("section_id") or exercise.get("section")
        candidates=section_to_units.get(reference,list(range(len(units))))
        scores={i:sum(idf.get(t,1.0) for t in qtokens & unit_text[i])+
                  2.5*sum(idf.get(t,1.0) for t in qtokens & unit_title[i]) for i in candidates}
        best=max(candidates,key=scores.__getitem__)
        target_unit=best if scores[best]>0 else candidates[-1]
        units[target_unit]["exerciseIndices"].append(qindex)
    if references:
        for unit in units:
            if len(unit["sectionIds"])==1 and unit["sectionIds"][0] in references:
                sid=unit["sectionIds"][0]
                unit["taskHtml"]=_caffe_reference_task(lesson,sid)
                if sid=="compact-first-update-all-parameters":
                    unit["title"]="核對 SGD 首步：權重衰減與 bias 倍率"
                    unit["objectives"]=["手算三個座標的 L2 項與更新", "程式核對 5370 列並比較兩個錯誤設定"]
                else:
                    unit["title"]="初始化尺度：七組 600 格的統計核對"
                    unit["objectives"]=["由 fan 推導初始化尺度", "以 600 個原值核對平均與母體方差"]
    return units
