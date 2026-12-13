from html import escape


def paras(*items):
    return ''.join('<p>' + text + '</p>' for text in items)

def math(tex):
    return '<div class="math">\\[' + escape(tex, quote=False) + '\\]</div>'

def table(head, rows, label):
    return ('<div class="table-scroll" tabindex="0" role="region" aria-label="' + escape(label, quote=True)
            + '"><table><thead><tr>' + ''.join('<th scope="col">' + str(x) + '</th>' for x in head)
            + '</tr></thead><tbody>' + ''.join('<tr>' + ''.join(
                ('<th scope="row">' + str(x) + '</th>') if i == 0 else '<td>' + str(x) + '</td>'
                for i, x in enumerate(row)) + '</tr>' for row in rows) + '</tbody></table></div>')

def num(v):
    if isinstance(v, bool):
        return '是' if v else '否'
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return f'{v:.6f}'.rstrip('0').rstrip('.')
    return escape(str(v))

def vec(v):
    return '[' + ', '.join(num(x) for x in v) + ']'

def seq(v):
    return '　'.join(escape(str(x)) for x in v)

def values_table(x, labels, title):
    return table(['設定', '值'], [[label, vec(x[key]) if isinstance(x[key], list) else num(x[key])]
                               for key, label in labels], title)

def matrix(rows, title, row_names=None, columns=None):
    return table(['列'] + (columns or [str(j + 1) for j in range(len(rows[0]))]),
                 [[row_names[i] if row_names else str(i + 1)] + [num(v) for v in row]
                  for i, row in enumerate(rows)], title)

def render_v01(x, y):
    return values_table(x, [('sample_rate','取樣率（samples/s）'),('stride','總 stride（samples）'),
        ('codebooks','碼本數'),('vocabulary','每本碼本大小'),('pcm_bits','PCM 每 sample bits'),
        ('channels','聲道數'),('duration','長度（秒）')], '位元率輸入') + table(
        ['步驟', '計算', '結果'], [
         ['每秒幀數', f'{x["sample_rate"]} ÷ {x["stride"]}', num(y['frames_per_second'])+' frames/s'],
         ['一個索引', '⌈log₂（碼本大小）⌉', num(y['bits_per_index'])+' bits'],
         ['一幀', f'{x["codebooks"]} × {y["bits_per_index"]}', num(y['bits_per_frame'])+' bits'],
         ['一秒 codec payload', f'{num(y["frames_per_second"])} × {y["bits_per_frame"]}', num(y['codec_bits_per_second'])+' bit/s'],
         ['一秒 PCM', f'{x["sample_rate"]} × {x["pcm_bits"]} × {x["channels"]}', num(y['pcm_bits_per_second'])+' bit/s'],
         ['名義壓縮比', 'PCM bit/s ÷ codec bit/s', num(y['nominal_ratio'])],
         ['整段 codec payload', f'{num(y["codec_bits_per_second"])} × {x["duration"]}', num(y['codec_payload_bits'])+' bits'],
        ], '位元率逐步計算') + paras('此處採固定長度索引，只計代碼 payload。若要算實際檔案大小，依封裝格式再加檔頭與其他欄位。')

def render_v02(x, y):
    return table(['部分', '內容'], [
        ['原序列', seq(x['tokens'])],
        ['遮罩區間（從 1 起，含兩端）', '；'.join(f'{a}–{b}' for a,b in x['spans'])],
        ['先讀的 prefix', seq(y['prefix'])],
        *[[f'第 {i+1} 個生成片段',seq(target)] for i,target in enumerate(y['targets'])],
        ['完整模型順序', seq(y['reordered'])],
        ['將各片段放回空缺', seq(y['restored'])],
    ], 'Causal masking 重排與還原') + paras(
        f'一共遮住 {y["masked_frames"]} 個時間位置。未遮住部分加上各空缺標記與 EOU，prefix 長 {y["prefix_length"]}；再接各段的標記、答案與 EOS，整條長 {y["total_length"]}。',
        '還原時，讀到 M1 就放回第一段答案，讀到 M2 就放回第二段；EOU 與每段的 EOS 各自結束相應區域。回到原時間軸後，順序與最初序列一致。')

def render_v03(x, y):
    k, length = len(x['codebook_rows']), len(x['codebook_rows'][0])
    return paras('每個數字只是這個算例的代碼名稱；列代表碼本，欄代表原聲音時間。') \
        + matrix(x['codebook_rows'], '延遲前碼本格子') \
        + matrix(y['delayed_rows'], '延遲後完整格子', columns=[f'步 {i+1}' for i in range(y['steps_without_initial_empty'])]) \
        + paras(f'共有 L＝{length} 個時間點、K＝{k} 本碼本，所以從第一個有效 token 算起，需要 L＋K−1＝{y["steps_without_initial_empty"]} 步。若另外加入論文圖開頭的全空輸入欄，共 {y["steps_with_initial_empty"]} 欄。',
                f'有效 token 數仍是 L×K＝{y["valid_tokens"]}，排列補空共 K(K−1)＝{y["padding_tokens"]} 格。解開延遲時，第 k 列從第 k 欄開始連取 L 個 token。') \
        + matrix(y['restored_rows'], '取消延遲後的碼本格子')

def render_v04(x, y):
    rows, grads = [], []
    for row in y['positions']:
        k, t = row['book']-1, row['position']-1
        rows.append([str(k+1), str(t+1), x['position_roles'][t], vec(x['logits'][k][t]),
                     str(row['target']), vec(row['probabilities']), num(row['cross_entropy']),num(row['weighted_loss'])])
        grads.append([str(k+1), str(t+1), vec(row['gradient_logits']), vec(y['updated_logits'][k][t])])
    return paras('這個小例子用三個輸出類別，類別 2 代表 EOS。四個位置依序放真實 codec token、EOS、MASK、EMPTY。後兩個位置的 target 欄用 0 作程式佔位，valid＝0，所以 loss 與梯度都為 0。',
                 '各本碼本的權重 α＝'+vec(x['weights'])+'；學習率 η＝'+num(x['learning_rate'])+'。本題把每個 logit 當可直接更新的參數，方便看清 loss 的作用。') \
        + math(r'p_j=\frac{e^{z_j}}{\sum_c e^{z_c}},\quad \ell=-\log p_y,\quad \frac{\partial(\alpha\ell)}{\partial z_j}=\alpha(p_j-\mathbf1[j=y])') \
        + table(['碼本','位置','角色','logits','目標','softmax 機率','NLL','加權 NLL'], rows, '所有有效與排除位置的機率及 loss') \
        + table(['碼本','α','各有效位置 NLL 加總','加權小計'], [[str(k+1),num(w),num(v),num(w*v)] for k,(w,v) in enumerate(zip(x['weights'],y['book_losses']))], '各碼本 loss 加總') \
        + paras('加權總 loss＝'+num(y['weighted_total'])+'。依 z′＝z−η∇z 更新一次，所有 logit 的梯度與新值如下。') \
        + table(['碼本','位置','logit 梯度','更新後 logits'],grads,'完整 logit 梯度與一次更新') \
        + paras('重新計算 softmax 與相同有效位置的 loss，得到 '+num(y['loss_after_one_update'])+'。前兩個位置參與學習，MASK 與 EMPTY 對應列維持原值。')

def render_v05(x, y):
    return values_table(x,[('start','原修改起點（秒）'),('end','原修改終點（秒）'),('recording_duration','錄音總長（秒）'),
        ('frames_per_second','每秒 codec frames'),('remove_longest','排除最長候選數')],'編輯區間輸入') \
        + paras('margin 採論文的十種設定；候選生成長度是本題自訂資料。時間轉幀採「完整覆蓋區間」的規則：起點向下取整、終點向上取整，幀區間從 0 起算，含起點、不含終點。') \
        + math(r'a=\max(0,t_{\mathrm{start}}-\epsilon),\quad b=\min(T,t_{\mathrm{end}}+\epsilon)') \
        + math(r'[i,j)=[\lfloor af\rfloor,\lceil bf\rceil)') \
        + table(['候選','margin 秒','起點秒','終點秒','首幀 i','終止幀 j','生成長度秒'], [[num(r[k]) for k in ['candidate','margin_seconds','start_seconds','end_seconds','first_frame','stop_frame_exclusive','generated_seconds']] for r in y['candidates']], '十個 margin 與候選長度') \
        + paras('按生成長度由長到短排除候選 '+vec(y['removed_longest'])+'，留下 '+vec(y['remaining_candidates'])+'。最後在留下的候選中均勻隨機選一個，每個被選中的機率是 '+num(y['selection_probability_each'])+'。',
                '左右擴大的 margin 會改變需要重新生成的上下文；篩選使用的是實際生成長度，兩欄的用途可以從這張表直接對照。')

def render_v06(x, y):
    return table(['分組','插入次數','刪除次數','替換次數','案例數'],
        [[f'單段組 {i+1}',*map(str,row),num(y['one_span_group_cases'][i])] for i,row in enumerate(x['one_span_groups'])]
        + [['單段小計',*map(str,y['one_span_type_counts']),num(y['one_span_cases'])],
           ['雙段案例',*map(str,x['two_span_type_counts']),num(y['two_span_cases'])],
           ['全部',*map(str,y['total_type_counts']),num(y['total_cases'])]], '編輯次數與案例數完整對照') \
        + paras(f'雙段那列的三種編輯合計 {y["two_span_edits"]} 次，每個案例含兩次，所以案例數為 {y["two_span_edits"]}÷2＝{num(y["two_span_cases"])}。',
                f'全部案例＝{y["one_span_cases"]}＋{num(y["two_span_cases"])}＝{num(y["total_cases"])}；全部編輯＝{y["one_span_cases"]}＋{y["two_span_edits"]}＝{y["total_edits"]}。')

def render_v07(x, y):
    return table(['聽者選擇','原顯示比例'],[['VoiceCraft 較好',num(x['win'])],['平手',num(x['tie'])],['比較對象較好',num(x['lose'])]],'偏好評分輸入') \
        + table(['想回答的問題','計算','結果'],[
            ['VoiceCraft 較好或平手','win＋tie',num(y['win_plus_tie'])+'%'],
            ['只看有分出高下的比較','win ÷ (win＋lose)',num(100*y['wins_among_decisive'])+'%'],
            ['三個顯示值加總','win＋tie＋lose',num(y['displayed_sum'])],
        ],'平手的兩種處理') \
        + paras('第二列的分母是 '+num(y['decisive_denominator'])+'。預設例來自原圖的一位小數比例，加總為 100.1，是保留圖上顯示值後的結果；論文所說的約 48% 可由排除平手後的比例讀出。自訂例則直接使用新輸入。')

RENDER = {'V01':render_v01,'V02':render_v02,'V03':render_v03,'V04':render_v04,
          'V05':render_v05,'V06':render_v06,'V07':render_v07}

def render_h01(x, y):
    return matrix(x['centers'],'固定的兩維分群中心',columns=['維度 1','維度 2']) \
        + math(r'u_t=\underset{j}{\operatorname{argmin}}\;\lVert h_t-c_j\rVert_2^2') \
        + table(['幀','輸入向量']+[f'到中心 {i+1} 的平方距離' for i in range(len(x['centers']))]+['選到的 unit'],
            [[str(t+1),vec(point),*map(num,y['squared_distances'][t]),str(y['frame_unit_ids'][t])] for t,point in enumerate(x['features'])],
            '每幀到全部中心的距離') \
        + table(['步驟','結果'],[
            ['逐幀單元',vec(y['frame_unit_ids'])],['折疊連續相同值',vec(y['collapsed_units'])],
            ['每段原本重複幾次',vec(y['run_lengths'])],['依長度展開',vec(y['expanded_units'])]],'單元與連續重複長度') \
        + paras('兩個很接近、但數字不同的聲學向量，可以被分到同一個中心。單元編號因此讓模型處理較穩定的離散序列；中心的編號由這個碼本決定。',
                '連續重複折疊後，順序留下來、持續長度另外存成 run lengths。本題明列長度，因而能完整展回原來六幀；實際生成系統要按自己的 duration／vocoder 設定處理時間。')

def render_h02(x, y):
    return table(['對照組','起點','終點','增加的 BLEU 點','(終點−起點) ÷ 起點'],
        [[r['label'],num(r['from']),num(r['to']),num(r['bleu_point_difference']),num(r['relative_change'])]
         for r in y['comparisons']], '原結果表的不同比較') \
        + paras('先把比較起點寫完整，再做減法。例如預設例中，12.5−8.1＝4.4 比的是同資料條件下的 single-pass 與 UnitY；12.5−10.5＝2.0 比的是 UnitY 與 two-stage。',
                '倒數第二欄的單位是 BLEU 點。最後一欄另外算相對變化，除以很小的起點時數字會放大；閱讀結果表時，保留起終分數與資料條件最容易看懂改善來自哪裡。')

def render_h03(x, y):
    body = paras('本題已經拿到 ASR 輸出的候選文字，固定用小寫、空白切 token，算單句、四階、無平滑 BLEU。這是講義自訂的計算題；每個 n-gram 與裁切計數都攤開。') \
        + table(['角色','token 序列','長度'],[['參考答案',seq(x['reference']),str(y['reference_length'])],
                                                ['ASR 候選',seq(x['candidate']),str(y['candidate_length'])]],'BLEU 輸入文字')
    for item in y['ngrams']:
        body += table(['候選 n-gram','候選次數','參考次數','裁切後符合次數'],
                      [[' '.join(r['tokens']),str(r['count']),str(r['reference_count']),str(r['clipped'])]
                       for r in item['candidate_ngrams']], f'{item["order"]}-gram 全部計數')
    body += table(['階數 n','符合數','候選總數','pₙ'],[[str(r['order']),str(r['matches']),str(r['total']),num(r['precision'])] for r in y['ngrams']], '各階 modified precision')
    body += math(r'\mathrm{BP}=\min(1,e^{1-r/c}),\qquad \mathrm{BLEU}=100\,\mathrm{BP}\exp\left(\frac14\sum_{n=1}^4\log p_n\right)')
    body += table(['項目','結果'],[['參考長 r',str(y['reference_length'])],['候選長 c',str(y['candidate_length'])],
        ['長度懲罰 BP',num(y['brevity_penalty'])],['四階 precision 幾何平均',num(y['geometric_mean'])],['BLEU（0–100）',num(y['bleu_0_to_100'])]],'BLEU 最後計算')
    body += paras('翻譯聲音先經過 ASR，這些 token 再與參考文字比較，所以最後分數同時會受到生成內容與 ASR 讀出結果影響。要對照論文的全資料集成績，使用論文指定的資料、文字正規化與 corpus 評分設定。')
    return body

def render_s01(x, y):
    return paras('這題固定三層、每層兩維的表示。層權重用 softmax(a) 參數化，再接一個線性下游；loss 選半平方誤差，方便把整條梯度手算到底。') \
        + matrix(x['layers'],'固定上游層向量',columns=['維度 1','維度 2']) \
        + values_table(x,[('mixture_logits','混合 logits a'),('head','下游向量 v'),('bias','偏差 b'),('target','目標 y'),('learning_rate','學習率 η')],'層混合的初始參數') \
        + math(r'w=\operatorname{softmax}(a),\quad z=\sum_\ell w_\ell h^{(\ell)},\quad \hat y=v^\top z+b,\quad L=\tfrac12(\hat y-y)^2') \
        + table(['前向步驟','結果'],[['權重 w',vec(y['weights'])],['混合向量 z',vec(y['mixed_vector'])],
            ['預測 ŷ',num(y['prediction'])],['殘差 δ＝ŷ−y',num(y['residual'])],['loss',num(y['half_squared_loss'])]],'層混合完整前向') \
        + math(r'\frac{\partial L}{\partial v}=\delta z,\quad \frac{\partial L}{\partial b}=\delta,\quad g_\ell=\frac{\partial L}{\partial w_\ell}=\delta\,v^\top h^{(\ell)}') \
        + math(r'\frac{\partial L}{\partial a_\ell}=w_\ell\left(g_\ell-\sum_jw_jg_j\right)') \
        + table(['參數','梯度','更新後'],[
            ['直接對 w 的梯度 g',vec(y['gradient_weights']),'先透過 softmax 鏈式法則轉成 a 的梯度'],
            ['a',vec(y['gradient_mixture_logits']),vec(y['updated']['mixture_logits'])],
            ['v',vec(y['gradient_head']),vec(y['updated']['head'])],
            ['b',num(y['gradient_bias']),num(y['updated']['bias'])]],'層權重與下游一次更新') \
        + table(['重新前向','結果'],[['新權重',vec(y['new_weights'])],['新混合向量',vec(y['new_mixed_vector'])],
            ['新預測',num(y['new_prediction'])],['新 loss',num(y['new_loss'])]],'更新後再算一次') \
        + paras('更新發生在 a、v、b。三個 h 向量沿用上表數字，這就對應「固定上游，學取層方式與下游」的分工。')

def render_s02(x, y):
    return table(['配對類型','分數'],[['同一人 genuine',vec(x['genuine_scores'])],['不同人 impostor',vec(x['impostor_scores'])]],'說話人配對分數') \
        + paras('本題採 score ≥ threshold 就接受「同一人」。每一類各有 '+str(len(x['genuine_scores']))+' 對；先數錯誤，再除以該類的配對數。') \
        + math(r'\mathrm{FAR}(\tau)=\frac{\#\{s_{\mathrm{imp}}\ge\tau\}}{N_{\mathrm{imp}}},\qquad \mathrm{FRR}(\tau)=\frac{\#\{s_{\mathrm{gen}}<\tau\}}{N_{\mathrm{gen}}}') \
        + table(['門檻','誤接受數','誤拒絕數','FAR','FRR'],[[num(r[k]) for k in ['threshold','false_accepts','false_rejects','far','frr']] for r in y['rows']],'全部門檻與錯誤率') \
        + paras('在門檻 '+', '.join(num(r['threshold']) for r in y['equal_points'])+' 時，FAR 與 FRR 相等；本題 EER＝'+num(100*y['eer'])+'%。')

def render_s03(x, y):
    rows = [str(v) for v in x['query']]
    cols = [f'{j+1}: {v}' for j,v in enumerate(x['document'])]
    return paras('本題用一維特徵，固定從兩條序列的第一點走到最後一點，先把完整 DTW 的計算看清楚。局部距離取絕對差；同樣便宜的路徑依序選左上、上、左，讓範例的回溯結果固定。') \
        + table(['序列','數值'],[['query',vec(x['query'])],['document',vec(x['document'])]],'DTW 輸入') \
        + math(r'C_{ij}=|q_i-d_j|,\qquad D_{ij}=C_{ij}+\min(D_{i-1,j-1},D_{i-1,j},D_{i,j-1})') \
        + paras('邊界設定 D₀,₀＝0，其餘第 0 列與第 0 欄是 ∞。下表省略這一列一欄，只顯示實際的比較位置。') \
        + matrix(y['local_costs'],'DTW 局部成本',row_names=rows,columns=cols) \
        + matrix(y['accumulated_costs'],'DTW 累積最小成本',row_names=rows,columns=cols) \
        + table(['步驟','query 索引','document 索引','query 值','document 值','局部成本'],
            [[str(t+1),str(i),str(j),num(x['query'][i-1]),num(x['document'][j-1]),num(cost)]
             for t,((i,j),cost) in enumerate(zip(y['optimal_path_1based'],y['path_local_costs']))], 'DTW 最佳路徑逐步回溯') \
        + paras('總成本＝'+num(y['total_cost'])+'；沿這條路徑平均每對成本＝'+num(y['path_mean_cost'])+'。同一個 query 點可以對到多個 document 點，因此快慢不同的重複區段仍能對齊。',
                'SUPERB 的 QbE 把表示交給這類時間對齊與距離比較，再對查詢與口語文件產生匹配分數。此處的固定兩端、絕對距離，是為了逐格手算而明定的算例條件。')

def render_s04(x, y):
    labels=['PR','KS','ASR','QbE','SID','ASV','SD','IC','SF','ER']
    body=table(['任務','較好方向','FBANK'],[[labels[j],'越小越好' if direction=='down' else '越大越好',x['baseline'][j]] for j,direction in enumerate(x['directions'])],'逐欄比較的共同基準')
    rows=[]
    for (name, values), result in zip(x['models'],y['comparisons']):
        cells=[]
        for value, baseline, win, tie in zip(values,x['baseline'],result['strict_wins'],result['ties']):
            cells.append(value+'／'+baseline+'：'+('勝' if win else '平' if tie else '負'))
        rows.append([name,*cells,str(result['win_count'])])
    body+=table(['模型']+labels+['勝出項數'],rows,'模型數字與 FBANK 的十欄逐格比較')
    body+=paras('十項都嚴格優於基準的模型，共 '+str(len(y['all_rounders']))+' 個：'+ '、'.join(y['all_rounders'])+'。這裡把相等列為平手，勝出項數只計嚴格改善。')
    return body

RENDER.update({'H01':render_h01,'H02':render_h02,'H03':render_h03,
               'S01':render_s01,'S02':render_s02,'S03':render_s03,'S04':render_s04})
