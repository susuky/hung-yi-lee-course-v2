from pathlib import Path
import nbformat as nbf

ROOT=Path(__file__).resolve().parent
md=nbf.v4.new_markdown_cell; code=nbf.v4.new_code_cell
cells=[
md("""# 當年的模型怎麼把顏色畫進臉裡？
這本 Notebook 重現 [thtang 的 2017 Fall A4 公開作業](https://github.com/thtang/ADLxMLDS2017/tree/master/hw4)，讀取原始 `_100`、`_200` 權重，親手改文字與雜訊。你會得到四組對照圖、原類別與新版 CPU 寫法的數值比較，以及依題號輸出的 20 張 JPEG。

主訓練與 matched／mismatch 實驗在同資料夾的另一份 Notebook。這裡使用的權重由原作者公開；本次實際重跑的是推論與對照實驗。"""),
md("""## 先認識兩個輸入
條件向量由 **12 維髮色 one-hot + 11 維眼色 one-hot** 組成，所以長度是 23，恰有兩個位置為 1。`blue hair red eyes` 對應髮色索引 3 與眼色索引 9，串接後是第 3、21 格（從 0 起算）。

另有 100 維標準常態雜訊。固定文字、改雜訊，模型能畫出不同人物；固定雜訊、改文字，方便觀察顏色與其他外觀怎麼一起改變。"""),
code("""from pathlib import Path
import json, sys, subprocess
import numpy as np
import torch
from PIL import Image
from IPython.display import display
ROOT=Path.cwd()
if not (ROOT/'historical_reference.py').exists():
    ROOT=Path('experiments/mlds2017-fall-a4-comics').resolve()
sys.path.insert(0,str(ROOT))
torch.set_num_threads(4)
from historical_reference import load_generator, condition_vector, parse_complete_condition
from historical_materials import run as run_reference
print('Python:',sys.version.split()[0], 'PyTorch:',torch.__version__, 'threads:',torch.get_num_threads())
"""),
code("""hair, eyes=parse_complete_condition('blue hair red eyes')
condition=condition_vector(hair,eyes)
print('condition shape:',tuple(condition.shape))
print('nonzero indices:',torch.nonzero(condition[:,0,0]).flatten().tolist())
print('sum:',condition.sum().item())
assert condition[:,0,0].nonzero().flatten().tolist()==[3,21]
"""),
md("""## 從 1×1 長成 64×64
原模型把雜訊與條件直接接成 123×1×1。第一層轉置卷積產生 512×4×4，接下來每層把寬、高加倍。前四層是 BatchNorm 加 LeakyReLU，最後的 `tanh(x)/2+0.5` 讓輸出落在 0～1。"""),
code("""model=load_generator(100)
seen=[]
handles=[]
for name,module in model.named_modules():
    if name.startswith('deconv') and '_bn' not in name:
        handles.append(module.register_forward_hook(
            lambda m,inp,out,name=name:seen.append((name,tuple(out.shape)))))
rng=torch.Generator().manual_seed(20171214)
noise=torch.randn(1,100,1,1,generator=rng)
with torch.inference_mode():
    first=model(noise,condition.unsqueeze(0))
for handle in handles:handle.remove()
print('parameters:',sum(p.numel() for p in model.parameters()))
for row in seen:print(row)
print('output range:',float(first.min()),float(first.max()))
display(Image.fromarray(np.rint(first[0].numpy().transpose(1,2,0)*255).astype('uint8')).resize((256,256),Image.Resampling.NEAREST))
"""),
md("""## 先把比較方式固定
四列使用官方範例文字：藍髮藍眼、藍髮綠眼、藍髮紅眼、綠髮藍眼。每欄使用同一份雜訊，兩個 checkpoint 也共用這五份雜訊。這樣同一欄往下看，就是改文字造成的差異。

下格會重新產生圖與 JPEG，並從附帶的原 `generate.py` 擷取已讀過的 generator 類別，和 CPU port 對相同輸入逐值比較。"""),
code("""results=run_reference()
print('原類別與 CPU port 最大差：',results['original_class_max_difference'])
print('交件格式 JPEG：',results['samples_created'])
assert results['original_class_max_difference']==0.0
"""),
code("""display(Image.open(ROOT/'figures/historical-01-checkpoint-100.png'))
"""),
md("""看 `_100` 第一欄：改眼色時，瞳孔由藍、綠轉為紅紫，頭髮大致保持藍色；第四列把髮色改成綠，原先的臉部方向仍相近。再橫向看：不同雜訊帶來不同的瀏海、臉部角度與眼睛大小。第四欄的眼部被頭髮遮住，這類遮擋會讓眼色判讀更難。"""),
code("""display(Image.open(ROOT/'figures/historical-02-checkpoint-200.png'))
"""),
md("""`_200` 在這批輸入上呈現另一組人物與髮絲。檔名的 100／200 是原始權重名稱；原報告寫 250 epochs、偏好 D:G=1:3，公開 `train.py` 則寫 300 epochs、每次 D 更新後做 5 次 G 更新。講義依實際檔名追蹤權重，並分列兩份來源的設定。

挑模型時，把同一套文字、雜訊都列出來，分別記錄臉部結構、髮色、眼色與同條件多樣性，閱讀兩張完整格子後再做選擇。"""),
md("""## 九個組合只用一份雜訊
下面三列固定髮色、三欄固定眼色。這個排列能快速檢查：改眼色時頭髮是否跟著大變；改髮色時眼色是否保留；人物結構是否在某些組合特別不穩。"""),
code("""display(Image.open(ROOT/'figures/historical-03-color-grid.png'))
"""),
md("""## 插值：一次只移動一種輸入
上列把雜訊從 z₁ 線性移到 z₂，文字固定為藍髮紅眼。下列固定雜訊，讓髮色條件由藍髮 one-hot 逐步變成綠髮 one-hot。

下列中間的條件向量有兩種髮色的分數，例如 t=0.5 時藍、綠各 0.5；眼色的紅仍是 1。這是在已訓練模型上檢查輸入空間，Reed 等人的 GAN-INT 則把插值條件也加入訓練目標。"""),
code("""display(Image.open(ROOT/'figures/historical-04-interpolation.png'))
"""),
md("""## 用數字記錄「變了多少」
每個差異值都是兩張 RGB 圖的平均絕對像素差，像素範圍 0～1。改眼色的數值通常較小，因為眼睛只佔畫面一小塊；改雜訊會改動更多位置。是否畫對指定顏色，直接對照上面的瞳孔與髮色。

主實驗的原始張量使用 −1～1；若要把它的像素差與此表並排，先把主實驗影像轉成 `(image+1)/2`，或把其差值除以 2。"""),
code("""for name,record in results['checkpoints'].items():
    print(name, {key:round(record[key],6) for key in
        ['same_text_noise_l1','same_z_eye_change_l1','same_z_hair_change_l1']})
    print('同輸入重跑差：',record['repeat_max_difference'],
          '整批與逐張推論差：',record['batch_vs_single_max_difference'])
"""),
md("""## 讓檔案真的進入產圖流程
官方範例檔有四行，一行是「題號,描述」。以下以真正的命令列入口讀檔，每題產生五張 `sample_題號_序號.jpg`。程式保留題號，五個序號與雜訊欄位一一對應。"""),
code("""completed=subprocess.run([
    sys.executable,str(ROOT/'historical_reference.py'),
    str(ROOT/'sample_testing_text.txt'),
    '--output',str(ROOT/'reference_outputs/notebook-cli-samples'),
    '--checkpoint','100','--seed','20171214'],
    cwd=ROOT,check=True,capture_output=True,text=True)
report=json.loads(completed.stdout)
print('images:',report['images'])
print('first:',report['records'][0])
print('last:',report['records'][-1])
files=sorted((ROOT/'reference_outputs/notebook-cli-samples').glob('*.jpg'))
print('sizes:',sorted({Image.open(p).size for p in files}))
assert report['images']==20
assert {Image.open(p).size for p in files}=={(64,64)}
"""),
md("""## 可以自己做的三個小實驗
1. 把第一題改成 `aqua eyes purple hair`，確認詞序改變後仍能找到髮色與眼色。
2. 固定一份雜訊，輪流嘗試 12 種髮色，記錄哪些色最容易與灰、白、藍混淆。
3. 換一組 seed，保留四題與兩個 checkpoint。比較「較喜歡哪個 checkpoint」是否仍一致。

需要完整重訓時，使用主實驗的 `train.py`。這裡的 `historical_reference.py` 保留公開權重的模型結構，適合查看當年作業的實際生成結果。"""),
md("""## 來源
- [2017 Fall 官方 A4](https://www.csie.ntu.edu.tw/~yvchen/f106-adl/A4.html)：任務與執行介面。
- [thtang／ADLxMLDS2017](https://github.com/thtang/ADLxMLDS2017/tree/master/hw4)：原 generator、兩份權重、encoder 順序與五頁報告。Apache-2.0 授權全文附於 `reference_assets/LICENSE-thtang.txt`。
- [Reed et al., 2016, v2](https://arxiv.org/pdf/1605.05396v2)：第 4 頁圖 2 與 matching-aware discriminator、第 5 頁插值訓練、第 8 頁文字／雜訊插值圖。
- 本次數值：`reference_outputs/results.json`；重做四張圖：`python historical_materials.py`。""")
]

# Reproduced original partial-attribute inference and useful small numerical experiments.
cells[18:18]=[
md("""## 只寫「red hair」時，原程式會怎麼補？
原版 generate.py 會讀取訓練資料的顏色搭配次數，選最常見的另一個條件。紅髮配紅眼有 223 筆，紅髮配藍眼有 112 筆，因此 red hair 補成 red hair red eyes。只寫 black eyes 時，黑髮的 141 筆最多。

這個規則在產圖前就把文字變成完整的兩個顏色；同一份雜訊配上補齊前後的文字，影像逐值相同。第三列改用 aqua eyes purple hair，順便檢查眼色放在前面的寫法。"""),
code("""from partial_condition_materials import run as run_partial
partial=run_partial()
for record in partial['records']:print(record)
assert all(r['partial_vs_explicit_max_difference']==0 for r in partial['records'])
display(Image.open(ROOT/'figures/historical-05-partial-conditions.png'))
"""),
md("""## 凍結 D，梯度還怎麼走到 G？
先用三個數理解：G 的參數 θ=2、雜訊 z=0.5，所以生成值 x=1；D 的固定權重是 0.3，分數便是 0.3。G 要最小化 ½(D(x)−1)²，因此梯度沿著分數→圖片→G 參數往回走：

∂L/∂θ = (0.3−1) × 0.3 × 0.5 = −0.105。

D 的權重保持固定，對 x 的微分仍參與計算。G 更新時可把 D 參數設為 requires_grad_(False)；要讓梯度流過 D，就照常執行它的 forward。

下格也列出 logistic GAN 的另一個算例：當 D(G(z))=0.01，non-saturating 的 −log D 對 logit 的梯度是 −0.99；原 minimax 的 log(1−D) 則是 −0.01。"""),
code("""from conditional_math import calculations, plot
math_results=calculations()
print(json.dumps(math_results['frozen_discriminator_example'],indent=2))
print(json.dumps(math_results['logistic_generator_example'],indent=2))
assert abs(math_results['frozen_discriminator_example']['theta_G_gradient']+.105)<1e-12
assert math_results['frozen_discriminator_example']['theta_D_gradient'] is None
"""),
md("""## 錯配負例的權重，會移動分數的平衡位置
假設生成圖與真圖的正確配對分布已相同，錯配文字又能被 D 分開辨認、給 0 分。這時 matched 設定在正確配對上的損失是 ½(s−1)²+½s²，最低點在 s=½。

mismatch 設定把假圖權重改成 ¼，另 ¼ 給錯配例；在上述假設下，正確配對上的損失變成 ½(s−1)²+¼s²，最低點是 s=⅔。讀 D 分數時，要連同真例、假例與錯配例的權重一起看。圖上的最低點可直接對照右圖導數的零點。"""),
code("""plot()
print(json.dumps(math_results['score_weighting_ideal'],indent=2))
display(Image.open(ROOT/'figures/theory-01-negative-weighting.png'))
""")
]

nb=nbf.v4.new_notebook(cells=cells,metadata={"kernelspec":{"name":"python3","display_name":"Python 3","language":"python"},"language_info":{"name":"python","version":"3.12"}})
nbf.write(nb,ROOT/'historical-reference.ipynb')
print("cells",len(cells),"code",sum(c.cell_type=="code" for c in cells))
