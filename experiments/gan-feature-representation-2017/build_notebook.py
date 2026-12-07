from pathlib import Path
import nbformat as nbf
ROOT=Path(__file__).resolve().parent
md=nbf.v4.new_markdown_cell
code=nbf.v4.new_code_cell
cells=[
md(r"""# 把照片放進 GAN：2017 Feature Representation 實作
你會先把一張 MNIST 圖片編成 100 維向量，再用幾步最佳化把重建拉近，最後沿著「8 減 3」的方向與等長隨機方向編輯。後半把 InfoGAN 的互資訊、BiGAN 的聯合分布與 VAE-GAN 的梯度各算一次。

這本使用已完成的 2,400-step DCGAN 與 2,000-step Encoder，預設執行會重算結果、重畫 15 張圖、做一個 Encoder 更新、跑四張圖的新 latent 最佳化，以及真正的命令列入口。完整重訓指令在後段。

原課：[MLDS 2017 Spring，GAN Feature v3](https://speech.ee.ntu.edu.tw/~tlkagk/courses/MLDS_2017/Lecture/GAN%20feature%20(v3).pdf)。詳細圖片講義另附在網站；此 Notebook 的資料、權重與程式都在同一份解壓資料夾。"""),
md(r"""## 環境
從這本 Notebook 所在資料夾啟動 Jupyter，或執行 `python run_notebook.py`。所需套件列於 `requirements.txt`；圖與新的輸出會寫入 `figures/`、`outputs/`。"""),
code("""from pathlib import Path
import sys, json, math, subprocess, contextlib, io
import numpy as np
import torch
from IPython.display import display, Image as DisplayImage
ROOT=Path.cwd()
if not (ROOT/'core.py').exists():
    ROOT=Path('experiments/gan-feature-representation-2017').resolve()
sys.path.insert(0,str(ROOT))
from core import load_trained, tensor, pixel_mse, invert, information_example, joint_example, gradient_example
torch.set_num_threads(2)
OUT=ROOT/'outputs/notebook-run'
OUT.mkdir(parents=True,exist_ok=True)
print('Python',sys.version.split()[0], 'PyTorch',torch.__version__, 'NumPy',np.__version__)
print('Lab folder:',ROOT.name)
"""),
md(r"""## 先看資料怎麼選
訓練集與驗證集來自原 MNIST training split：用 seed 20170421 排列，前 8,000 張訓練、接著 800 張驗證。Generator 與 Encoder 使用同一批 8,000 張。

測試集從原 test split 每個數字取來源順序最前面的 20 張，共 200 張。標籤只用於這個平衡抽樣和後面的屬性方向；G/E 的重建訓練不讀標籤。先固定來源索引，再看模型輸出。"""),
code("""raw=np.load(ROOT/'data/mnist-subset.npz')
saved=np.load(ROOT/'results/arrays.npz')
record=json.loads((ROOT/'results/results.json').read_text(encoding='utf-8'))
provenance=json.loads((ROOT/'data/provenance.json').read_text(encoding='utf-8'))
print({k:raw[k].shape for k in ['x_train','x_valid','x_test']})
print('train/valid overlap:',len(set(raw['train_source_indices']) & set(raw['valid_source_indices'])))
print('test counts:',np.bincount(raw['y_test']).tolist())
assert len(set(raw['train_source_indices']) & set(raw['valid_source_indices']))==0
assert np.bincount(raw['y_test']).tolist()==[20]*10
"""),
md(r"""### 固定十張展示圖
每一類取上述測試子集的第一張，所以十張圖的子集索引是 0、20、40、…、180。後面重建圖與兩種方向圖都用這十張；看見變形或失敗的樣本，也保留在同一張表裡。"""),
code("""display_indices=np.arange(0,200,20)
print('digit | bundled row | official test row')
for i in display_indices:
    print(int(raw['y_test'][i]),'|',int(i),'|',int(raw['test_source_indices'][i]))
print('train counts:',np.bincount(raw['y_train']).tolist())
"""),
md(r"""## 模型：G 固定，E 學習反向路徑
G 的空間大小是 1→7→14→28，輸入 100 維 Gaussian code；E 的空間大小是 28→14→7→1，最後輸出 100 維向量。

E 初始化時複製原 Discriminator 前兩個卷積與 BatchNorm，另外建立 100 維輸出頭。載入 `encoder-best.pt` 後，就是依 800 張驗證圖選出的第 2,000 步模型。"""),
code("""g,e=load_trained()
print('G parameters:',sum(p.numel() for p in g.parameters()))
print('E parameters:',sum(p.numel() for p in e.parameters()))
print('G trainable parameters:',sum(p.numel() for p in g.parameters() if p.requires_grad))
print('G training flag:',g.training,'E training flag:',e.training)
with torch.no_grad():
    h=torch.zeros(1,100,1,1)
    for layer in g.net:
        h=layer(h)
        print('G',layer.__class__.__name__,tuple(h.shape))
    h=torch.zeros(1,1,28,28)
    for layer in e.net:
        h=layer(h)
        print('E',layer.__class__.__name__,tuple(h.shape))
"""),
md(r"""## 真的更新一次 Encoder
G 設為 `eval()` 且參數不需要梯度，仍然照常 forward；如此梯度才能穿過 G 回到 E。這裡固定 E/G 的 BatchNorm running statistics，用前 16 張訓練圖與 SGD 0.001，只更新 E 參數。

原主訓練用 Adam 0.001、batch 64；這個小步驟刻意把更新拆小，方便觀察。所有影像 MSE 都先轉成 0～1 尺度：在 −1～1 張量上寫 `((prediction-target)/2)**2`。"""),
code("""g_before={k:v.clone() for k,v in g.state_dict().items()}
e_before={k:v.clone() for k,v in e.state_dict().items()}
batch=tensor(raw['x_train'][:16])
optimizer=torch.optim.SGD(e.parameters(),lr=.001)
before=pixel_mse(g,e(batch),batch).mean()
optimizer.zero_grad(set_to_none=True)
before.backward()
e_grad=float(torch.sqrt(sum(p.grad.square().sum() for p in e.parameters() if p.grad is not None)))
g_grad_count=sum(p.grad is not None for p in g.parameters())
optimizer.step()
with torch.no_grad():
    after=float(pixel_mse(g,e(batch),batch).mean())
fresh_encoder={'before':float(before.detach()),'after':after,'encoder_gradient_l2':e_grad,
    'generator_gradient_count':g_grad_count,
    'generator_max_change':max(float((g.state_dict()[k]-v).abs().max()) for k,v in g_before.items()),
    'encoder_max_change':max(float((e.state_dict()[k]-v).abs().max()) for k,v in e_before.items())}
print(json.dumps(fresh_encoder,indent=2))
assert fresh_encoder['generator_max_change']==0
assert fresh_encoder['generator_gradient_count']==0
assert fresh_encoder['encoder_max_change']>0
g,e=load_trained()
"""),
md(r"""## 重畫完成訓練的比較圖
下格依保存的每張圖結果重畫 15 張圖。驗證 MSE 從約 0.10215 降到 0.009893，依最小驗證值選中第 2,000 步。曲線中仍有起伏，可以比較第 500/600、900/1000、1600/1700 步的變化。"""),
code("""import make_figures
with contextlib.redirect_stdout(io.StringIO()):
    make_figures.main()
figure_record=json.loads((ROOT/'results/figure-manifest.json').read_text())
print('Regenerated figures:',len(figure_record))
print('Selected step:',record['best_step'],'validation MSE:',record['best_validation_mse'])
display(DisplayImage(filename=str(ROOT/'figures/encoder-validation.png')))
"""),
md(r"""## 200 張測試圖：用載入的 G 重算誤差
三條路使用同一批測試圖：

- Encoder only：一次 E forward。
- Random + 100：每張一個隨機起點，Adam 100 次，只更新 z。
- Encoder + 100：E 的輸出當起點，同樣 Adam 100 次。

原 100-step 最佳化已完成；現在將保存的 z 送進 G，逐張重算 200 個誤差。反推沒有加入 prior penalty、latent projection 或 multiple restarts。"""),
code("""target=tensor(raw['x_test'])
recomputed={}
for name,key,saved_key in [
    ('encoder','encoder_z','test_encoder_mse'),
    ('random100','random_fit_z','test_random_mse'),
    ('hybrid100','hybrid_fit_z','test_hybrid_mse')]:
    z=torch.from_numpy(saved[key])
    with torch.no_grad():
        errors=torch.cat([pixel_mse(g,z[i:i+50],target[i:i+50]) for i in range(0,200,50)]).numpy()
    np.testing.assert_allclose(errors,saved[saved_key],rtol=2e-5,atol=2e-7)
    recomputed[name]=errors
    print(name,'mean:',float(errors.mean()),'count:',len(errors))
print('hybrid better than encoder:',int((recomputed['hybrid100']<recomputed['encoder']).sum()))
print('hybrid better than random:',int((recomputed['hybrid100']<recomputed['random100']).sum()))
"""),
md(r"""### 固定十張原圖
每列從左到右看原圖、E、隨機起點加 100 步、E 起點加 100 步。數字 4 的隨機起點結果接近 9；數字 6 的隨機結果漏掉了大半筆畫。混合方法能補回許多輪廓，但數字 3 的上半圈仍與原圖有差異。每格下方標的是這張圖自己的 MSE。"""),
code("""for name in ['reconstruction-0-4','reconstruction-5-9']:
    display(DisplayImage(filename=str(ROOT/'figures'/f'{name}.png')))
"""),
md(r"""### 同樣 100 步，起點差在哪裡
看曲線時把橫軸讀成 z 的更新次數，G/E 都固定。下方再按數字類別比較，每一類 20 張。這批實測的 hybrid 在 200/200 張上都低於 E only 與 random + 100；這是此模型、此資料與此預算的逐張結果。"""),
code("""for name in ['inversion-curves','per-class-errors']:
    display(DisplayImage(filename=str(ROOT/'figures'/f'{name}.png')))
print('per-class MSE')
for row in record['test']['per_class']:
    print(row)
"""),
md(r"""## 改參數：重新反推四張圖
可以改下面的 `STEPS`、`LEARNING_RATE` 或 `INDICES`。預設用 20 步、學習率 0.03，比原比較的 100 步／0.05 少。這一格會重新最佳化，後面直接畫新結果。"""),
code("""INDICES=[0,60,120,180]
STEPS=20
LEARNING_RATE=.03
small_target=tensor(raw['x_test'][INDICES])
with torch.no_grad():
    small_start=e(small_target)
small_z,small_history,small_images=invert(
    g,small_target,small_start,steps=STEPS,lr=LEARNING_RATE,
    keep=tuple(sorted({0,1,STEPS})))
print('configuration:',{'indices':INDICES,'steps':STEPS,'lr':LEARNING_RATE})
for row in small_history:
    print('step',row['step'],'mean MSE',row['mean_mse'],'per image',row['per_mse'])
"""),
code("""import matplotlib.pyplot as plt
fig,axes=plt.subplots(len(INDICES),3,figsize=(6.4,2.1*len(INDICES)),squeeze=False)
for row,index in enumerate(INDICES):
    images=[small_target[row,0].numpy(),small_images['0'][row,0],small_images[str(STEPS)][row,0]]
    for col,img in enumerate(images):
        axes[row,col].imshow(img,cmap='gray',vmin=-1,vmax=1,interpolation='nearest')
        axes[row,col].set_xticks([]);axes[row,col].set_yticks([])
        if row==0:axes[row,col].set_title(['Target','Encoder start',str(STEPS)+' updates'][col])
        if col==0:axes[row,col].set_ylabel('Digit '+str(int(raw['y_test'][index])))
fig.tight_layout()
fig.savefig(OUT/'new-latent-update.png',dpi=150,bbox_inches='tight')
plt.close(fig)
display(DisplayImage(filename=str(OUT/'new-latent-update.png')))
"""),
md(r"""## 屬性方向：用標籤做一次事後平均
把訓練圖送進已訓練 E，對標籤 8 的 769 個 code 取平均，再減掉標籤 3 的 848 個平均：

\[
d=\operatorname{mean}_{y=8}E(x)-\operatorname{mean}_{y=3}E(x).
\]

這個方向使用了數字標籤；前面的無標籤 G/E 訓練和這一步各有不同的輸入。下面使用保存的 8,000 個 code 重算 d，並與等長隨機方向比較。"""),
code("""codes=saved['train_codes']
direction=codes[raw['y_train']==8].mean(0)-codes[raw['y_train']==3].mean(0)
np.testing.assert_allclose(direction,saved['direction_8_minus_3'],rtol=2e-4,atol=2e-6)
print('counts:',int((raw['y_train']==8).sum()),int((raw['y_train']==3).sum()))
print('attribute norm:',float(np.linalg.norm(direction)))
print('random-control norm:',float(np.linalg.norm(saved['control_direction'])))
print('alpha:',saved['alpha'].tolist())
print('mean E-code norm:',float(np.linalg.norm(saved['encoder_z'],axis=1).mean()))
print('mean fitted-code norm:',float(np.linalg.norm(saved['hybrid_fit_z'],axis=1).mean()))
"""),
md(r"""### 看完整十個起點
正方向在某些起點會合起環、改變下半部形狀，也會產生斷筆與變形；數字 7 的變化較小。等長隨機方向也能改變筆畫，因此一起保留。每一列固定起點，每一欄固定 α，方便分辨同一方向在不同圖上的效果。"""),
code("""for name in ['attribute-0-4','attribute-5-9','random-control-0-4','random-control-5-9']:
    display(DisplayImage(filename=str(ROOT/'figures'/f'{name}.png')))
"""),
md(r"""## 已知 z 的圖片：圖片和向量分開評分
抽 20 個已知的 Gaussian z，先用 G 產生目標圖，再跑 E + 100 步。像素 MSE 約 0.000588，潛在座標 MSE 約 1.8380，平均 cosine 約 0.2665。

這些數字顯示此次最佳化找到了相近的圖片，但找回的向量與起始向量仍有距離。若要展示一個確定不唯一的映射，可以用簡單算例 G(a,b)=a+b：輸入 (1,0) 和 (0,1) 都產生 1。實測本身則保留圖片誤差與 code 誤差兩種結果。"""),
code("""known_z=torch.from_numpy(saved['generated_z'])
fit_z=torch.from_numpy(saved['generated_fit'])
with torch.no_grad():
    known_images=g(known_z)
    fit_images=g(fit_z)
np.testing.assert_allclose(known_images.numpy(),saved['generated_x'],rtol=2e-5,atol=2e-6)
generated_metrics={
    'pixel_mse':float(((fit_images-known_images)/2).square().mean()),
    'latent_mse':float((fit_z-known_z).square().mean()),
    'latent_cosine':float(torch.nn.functional.cosine_similarity(fit_z,known_z).mean())}
print(generated_metrics)
for name in ['generated-targets-0-9','generated-targets-10-19']:
    display(DisplayImage(filename=str(ROOT/'figures'/f'{name}.png')))
"""),
code("""display(DisplayImage(filename=str(ROOT/'figures/image-versus-latent-error.png')))
"""),
md(r"""## InfoGAN：互資訊下界
對固定先驗的控制碼，\(L_I=H(c)+E\log Q(c|G(c,z'))\)。十類均勻 c 的 entropy 是 ln10。把交叉熵從 ln10 降到 0，下界便從 0 升到 ln10。

實際 batch 要先對每筆取 log 再平均。下面也比較「0.1 和 0.9 的平均 log-loss」與「平均機率 0.5 的 log-loss」。"""),
code("""info=information_example()
for p,ce,bound in zip(info['p_correct'],info['CE_nats'],info['lower_bound_nats']):
    print('p=',p,'CE=',ce,'lower bound=',bound)
print('mean of losses:',float(-np.log([.1,.9]).mean()))
print('loss of mean:',float(-np.log(np.mean([.1,.9]))))
display(DisplayImage(filename=str(ROOT/'figures/information-bound.png')))
"""),
md(r"""## XOR：互資訊最大時，輸出因素仍可交錯
令 x=(c₁ XOR c₂,c₂)。四種 c 對應四種 x，所以可以完全回推 c；第一個輸出卻同時依賴兩個輸入。下格枚舉 joint，直接計算 2 bits 的互資訊。"""),
code("""from collections import Counter
pairs=[((a,b),(a^b,b)) for a in (0,1) for b in (0,1)]
pc=Counter(c for c,x in pairs);px=Counter(x for c,x in pairs);pcx=Counter(pairs)
mi=0.
for (c,x),n in pcx.items():
    prob=n/len(pairs)
    mi+=prob*math.log2(prob/((pc[c]/len(pairs))*(px[x]/len(pairs))))
for c,x in pairs:
    decoded=(x[0]^x[1],x[1])
    print('c',c,'x',x,'decoded',decoded)
    assert decoded==c
print('mutual information:',mi,'bits')
"""),
md(r"""## BiGAN：相同邊際，不同配對
P 喜歡 x=z，Q 喜歡 x≠z；各自看 x 或 z 都是均勻分布。最佳配對判別器是 P/(P+Q)，其目標值是 −ln4 + 2JS。"""),
code("""joint=joint_example()
p=np.array(joint['P']);q=np.array(joint['Q'])
print('x marginals:',p.sum(1),q.sum(1))
print('z marginals:',p.sum(0),q.sum(0))
print('D*:',np.array(joint['D_star']))
print('JS:',joint['JS_nats'],'V*:',joint['V_star'])
assert abs(joint['V_star']-joint['minus_log4_plus_2JS'])<1e-12
display(DisplayImage(filename=str(ROOT/'figures/joint-distributions.png')))
"""),
md(r"""### 隨機 ALI 的往返
讓 E 和 G 都忽略輸入、各抽均勻 bit。兩個 joint 都是四格 0.25，但往返後回到原 x 的機率是 0.5。下格把所有 x→z→x′ 路徑列入加總。"""),
code("""roundtrip=0.
for x in (0,1):
    for z in (0,1):
        for xp in (0,1):
            probability=.5*.5*.5
            if xp==x:roundtrip+=probability
print('P=Q=',np.full((2,2),.25))
print('round-trip equality probability:',roundtrip)
assert roundtrip==.5
"""),
md(r"""## VAE-GAN：把梯度路徑拆開
固定 ε=0.25、μ=0.5、logvar=0、G(z)=0.8z、目標 x=1。特徵 φ(x)=(x,2x)，這個算例採不含 1/2 的平方差總和 F，因此 F=0.8、KL=0.125。

E 最小化 F+KL；G 最小化 F+0.1×non-saturating adversarial loss。D 的 logit 是 1.2×重建−0.3。用同一組舊參數計算兩組梯度，再各走一次學習率 0.01 的更新。"""),
code("""vae=gradient_example()
print(json.dumps(vae,indent=2))
np.testing.assert_allclose(vae['encoder_grads'],[-2.7,-.4],atol=1e-6)
np.testing.assert_allclose(vae['encoder_after_step'],[.527,.004],atol=1e-6)
assert abs(vae['decoder_grad']-(-3.0356863))<1e-6
"""),
md(r"""## IAN 的局部混合
原圖 X、原重建 X̂、編輯後重建 Xₑ，差量 Δ=Xₑ−X̂。用 mask M 選擇修改強度：

\[
Y=\hat X+M\Delta+(1-M)(X-\hat X)
  =M X_e+(1-M)X.
\]

M=0 保留原圖，M=1 使用編輯後重建。實際 IAN 由差量幅度建立平滑 mask；這裡固定三個像素的 mask，逐格算結果。"""),
code("""original=np.array([.1,.8,.4]);recon=np.array([.2,.7,.3])
edited=np.array([.2,.2,.9]);mask=np.array([0.,.5,1.])
delta=edited-recon
y1=recon+mask*delta+(1-mask)*(original-recon)
y2=mask*edited+(1-mask)*original
np.testing.assert_allclose(y1,y2)
print('output:',y1.tolist())
display(DisplayImage(filename=str(ROOT/'figures/masked-blending.png')))
"""),
md(r"""## 真正的命令列入口
以下換一張測試圖、改為 9 步、學習率 0.03，最後沿等長隨機方向移動 −0.5 倍。`comparison.png` 會依序放目標、初始重建、反推結果與編輯結果；各張 28×28 PNG 也會另存。

也可使用 `--image my-digit.png` 讀自己的白字黑底圖。程式轉為灰階，尺寸不合時縮成 28×28。"""),
code("""completed=subprocess.run([
    sys.executable,str(ROOT/'invert_image.py'),
    '--test-index','101','--steps','9','--lr','0.03',
    '--init','encoder','--seed','20170517','--alpha','-0.5',
    '--direction','random','--output-dir',str(OUT/'cli')],
    cwd=ROOT,check=True,capture_output=True,text=True)
cli=json.loads(completed.stdout)
print('source:',cli['source'])
print('configuration:',cli['configuration'])
print('MSE:',cli['initial_mse'],'->',cli['final_mse'])
display(DisplayImage(filename=str(OUT/'cli/comparison.png')))
"""),
md(r"""## 想重訓時，從這兩行開始
資料與 G 權重已隨包附上。在本資料夾執行：

~~~bash
python train_encoder.py --steps 2000 --seed 20170512
python make_figures.py
~~~

這會重寫 `weights/encoder-best.pt`、`encoder-last.pt` 和 `results/`，並重新做 200 張圖的兩種 100-step 反推。原本完成的一輪在本次 CPU 環境約 174 秒，時間依硬體與套件而變。

要由完整 MNIST 檔重建相同子集，執行：

~~~bash
python prepare_data.py --data path/to/mnist.npz
~~~

原完整資料 URL 記錄在 `data/provenance.json`；已附的 G 是前一個 DCGAN 實驗完成的 2,400-step 權重。選新的 G 時，也要把它的訓練資料、架構與 normalization 一起記錄。"""),
md(r"""## 把新的實驗留成可讀的紀錄
最後一格保存這次 E 單步、四張圖的新反推、命令列參數與數學算例。比較下一次結果時，先對齊資料索引、起點、更新次數、學習率和像素尺度，再看差異。"""),
code("""run_record={'encoder_one_step':fresh_encoder,
 'recomputed_test_mean_mse':{k:float(v.mean()) for k,v in recomputed.items()},
 'new_inversion':{'indices':INDICES,'steps':STEPS,'lr':LEARNING_RATE,'history':small_history},
 'generated_targets':generated_metrics,'cli':cli,
 'xor_mutual_information_bits':mi,'stochastic_roundtrip':roundtrip,
 'joint':joint,'vae_gradient':vae,'masked_blending':y1.tolist()}
(OUT/'run-record.json').write_text(json.dumps(run_record,ensure_ascii=False,indent=2),encoding='utf-8')
print('Saved:',OUT/'run-record.json')
print('New inversion MSE:',small_history[0]['mean_mse'],'->',small_history[-1]['mean_mse'])
"""),
md(r"""## 原始來源
- [課程 GAN Feature v3，共 42 頁](https://speech.ee.ntu.edu.tw/~tlkagk/courses/MLDS_2017/Lecture/GAN%20feature%20(v3).pdf)：固定 G 的 Encoder、三種 inversion、InfoGAN、BiGAN 與 energy-based model 引子。
- [iGAN，2016 v2](https://arxiv.org/pdf/1609.03552v2)：最佳化／Encoder／混合投影、三種筆刷、生成編輯轉回原圖。
- [IAN，2017 v3](https://arxiv.org/pdf/1609.07093v3)：三分類、局部混合與編輯器。
- [VAE-GAN，ICML 2016](https://proceedings.mlr.press/v48/larsen16.pdf)：特徵重建與三個網路的梯度分配。
- [InfoGAN，2016 v1](https://arxiv.org/pdf/1606.03657v1)：互資訊下界與離散／連續控制碼。
- [BiGAN，2017 v7](https://arxiv.org/pdf/1605.09782v7)、[ALI，2017 v3](https://arxiv.org/pdf/1606.00704v3)：聯合分布、互逆條件與隨機推論。
- 完成訓練紀錄：`results/results.json`；逐張 code 與圖陣列：`results/arrays.npz`；G 原始訓練：`weights/dcgan-training-record.json`。
""")
]
nb=nbf.v4.new_notebook(cells=cells,metadata={"kernelspec":{"name":"python3","display_name":"Python 3","language":"python"},"language_info":{"name":"python","version":"3.12"}})
path=ROOT/"gan-feature-representation-2017.ipynb"
nbf.write(nb,path)
print({"notebook":path.name,"cells":len(cells),"code_cells":sum(c.cell_type=="code" for c in cells)})
