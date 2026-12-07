"""Notebook presentation for the historical Caffe experiments."""
from pathlib import Path
import html, json, math, os, re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from IPython.display import display, HTML, Markdown, Image
import caffe_runtime as runtime

TITLES = {
1:("一張照片，三種通道與一串記憶體","先追一個像素：HWC 的 RGB 先換成 CHW 的 BGR，再乘 raw_scale、扣各通道平均、乘 input_scale。下面的 roundtrip 把同一組數字轉回去。"),
2:("Reshape 改的是觀看方式","把四維資料攤成兩列，元素順序沿用原來的連續記憶體。對照每個座標，再看反傳如何放回原位置。"),
3:("LeNet 每一層有多大","從 28×28 輸入一路數到十個分數。參數表把 bias 算進去，MAC 表逐層數乘加次數；它們回答的是儲存量與單張運算量。"),
4:("六個參數，完整跑完一次分類","Caffe 的 InnerProduct 權重用 [輸出,輸入] 排列，因此每列樣本乘 W 的轉置。先看 scores 和機率，再沿 dL/dscores、dL/dW、dL/dx 往回走。"),
5:("卷積的每個乘法都留得下來","這組有兩個輸入通道、兩個輸出通道。輸入、16 個卷積權重、padding、stride、上游梯度全部明列；表裡能找到每個輸出與回傳到各像素的梯度。"),
6:("Max pooling 遇到邊界與同分","2015 Caffe 用 ceil 算 pooling 大小，再處理邊界。相同最大值的梯度流向掃描時先遇到的位置；用原輸入的重複數字追一次就很清楚。"),
7:("Average pooling 的分母也要算","視窗碰到 padding 時，先確認哪些位置進入分母。把每個上游梯度除以該窗大小，再加回重疊的輸入位置。"),
8:("飽和時，輸出與梯度一起看","六個輸入涵蓋負值、零、正值及 ±60。表與圖同時列出 ReLU、BNLL、sigmoid、tanh 的輸出和 dL/dx，能直接看見哪個區域幾乎傳不回梯度。"),
9:("BatchNorm 留下的三個數值槽","連續餵兩批資料，再切到 TEST。bn.0、bn.1、bn.2 分別保存累積平均、累積變異數和累積權重；TEST 會用累積權重換算統計量。"),
10:("切開再接回去，梯度跟著位置走","三個通道按指定順序拼接。先在輸出找到原通道，再看反傳如何把 dL/dy 放回原本的位置。"),
11:("同一個輸入分成兩條路","先各算一條分支對 x 的貢獻，回到共同輸入時相加。表裡的 Split blob 讓每條路的數字都看得見。"),
12:("兩個任務共用前半段","兩個分類頭各有自己的標籤和 loss 權重。共同幹線收到兩個加權梯度的總和；把 both、head_a_only、head_b_only 並排就能逐格核算。"),
13:("分類與回歸同時拉同一個分數","同一個 score 同時接 softmax CE 與 Euclidean loss。先算各自的 loss，再乘 loss_weight；共享參數收到兩條路加總後的梯度。"),
14:("相似的一對拉近，不相似的一對推開","label=1 表示相似。對不相似且距離小於 margin 的配對，2015 Caffe 的反傳分母使用 D+0.0001。表中另外列出數學公式梯度與 legacy_version=true 的舊式 loss，方便逐項對照。"),
15:("Siamese 的兩支網路共用一份權重","兩邊先各自產生向量，再比較距離。看 left 和 right 的參數內容、共享資料狀態，以及最後累積到同一份參數的梯度。"),
16:("PERMISSIVE sharing 依平坦順序對上","一邊把六個權重看成 2×3，另一邊看成 3×2。底層六個位置逐一共用；圖形上的列、欄位置因此會改變。"),
17:("舊版 prototxt 怎麼被讀進來","這組用舊式 layers 與 enum 語法建同一個分類器。開啟本組 prototxt，再對照載入後的 layer_names、前傳和梯度。"),
18:("MemoryData.reset 後真正吃進去的值","逐批看 MemoryData 輸出的 x。直接 set_input_arrays/reset 送入的陣列會沿用給定數值；本例也保存宣告的 transform 參數供對照。"),
19:("LMDB 與 HDF5 餵出同一組數字","LMDB 由 transform_param 處理輸入；HDF5 放入事先處理好的數值。三個 batch 的內容與標籤逐一並列，第三批會回到開頭。"),
20:("test_iter 可能讓某筆資料出現兩次","三筆資料、batch=2、test_iter=2，總共評了四個位置。把各批內容攤開，就能解釋 batch 平均 accuracy 與三筆各評一次為何不同。"),
21:("SGD：梯度加上上一回的方向","每一步保留更新前參數、原始梯度、實際要扣掉的 update、更新後參數與 solver history。照 before − actual_update = after 讀。"),
22:("Nesterov：多看一段動量","沿同一組資料逐步看新舊 history 怎麼組成這次 update。下面的 before、raw_gradient、actual_update、after 可逐格對回原版 solver。"),
23:("AdaGrad：哪些座標累積得比較快","history 累積各座標梯度平方，更新量再除以對應尺度。觀察三個參數的歷史值，會比只看一條 loss 曲線更清楚。"),
24:("RMSProp：用移動平均記梯度平方","本組把 momentum 設為此版 RMSProp 所需的零，使用 rms_decay 更新平方梯度平均。每個分母與實際 update 都留在結果裡。"),
25:("AdaDelta：兩份歷史一起決定尺度","追蹤梯度平方與更新平方兩份移動平均。delta 放在開平方的式子內，實際 update 也受到本次 base_lr 影響。"),
26:("Adam：兩份動量與偏差修正","先看一階、二階 history，再追第幾步的偏差修正。下方比較圖把六種 solver 的三個參數放在同一組起點。"),
27:("七種 learning-rate policy 真正走出的步幅","這組令梯度固定為 1，所以 actual update 直接讀出當步學習率。比較 fixed、step、exp、inv、multistep、poly、sigmoid 的轉折。"),
28:("累積、裁切、平均、正則化的先後","2015 solver 先累積 microbatch 梯度，對總梯度裁切，再除 iter_size，最後加入 L1 或 L2。每一站的向量都列出來，順序改了就會得到另一個更新。"),
29:("四筆一次更新，或拆成兩批","這組用相同四筆資料比較 batch=4 與 batch=2、iter_size=2。逐項比較 actual_update 與 after，就能追到梯度平均的作用。"),
30:("接續訓練，要一起接回 solver 狀態","同一個中途狀態分三條路：持續訓練、還原 solverstate、只讀權重。後兩步的參數表會顯示 momentum history 與 iteration 如何影響結果。"),
31:("lr_mult=0 後，舊 momentum 還會推一下","fresh solver 的 history 從零開始；還原舊 solverstate 會帶回非零 history。這組直接保存兩種情況的 before、update、after。"),
32:("保留特徵層，換掉分類頭","copy_from 依 layer name 對應權重。先看新網路的初值，再看同名 feature 層被載入、改名 new_head 保留新初值的結果。"),
33:("TRAIN 與 TEST 各跑哪些 layer","include phase 決定網路裡有哪些層；Dropout 在 TRAIN 保留的值除以保留機率，在 TEST 直接通過。這次實際抽到的 mask 也列出來。"),
34:("部署時，把 batch 從二筆換成五筆","重設輸入 blob shape 後呼叫 net.reshape，再讀 features 和 prob。前兩筆相同輸入可直接對照前後輸出。"),
35:("拿中間向量找最近的例子","把四筆輸入送進共享 embedding，再算全部配對距離、單位向量與 cosine similarity。圖上的箭頭指向歐氏距離最近的另一筆。"),
36:("softmax 的軸與 loss 的分母","每個位置沿 axis=1 分類，ignore_label 的位置跳過。FULL、VALID、BATCH_SIZE、NONE 對同一批分數使用不同分母，下面連全部標籤被忽略的情況也一起列出。"),
37:("初始化的 fan_in、fan_out 要看哪一邊","同樣的矩陣形狀，改用輸入數、輸出數或平均值來決定尺度。全部抽樣權重和實際變異數都列出，圖中再與理論變異數並排。"),
38:("回到原課的 Inception 與語音多任務網路","先算通道串接與各分支參數，再比較 3×3 前加 1×1 降維的用量。MAT 幹線與原論文 16 個 head 逐項列出；原簡報的 head 數保留在輸入欄。"),
39:("分數完全一樣時，Caffe 選哪一類","此版 Accuracy 與 ArgMax 的同分排序偏向較大的類別索引。把原分數、label、top-1、top-2 和 NumPy 第一個最大值放一起讀。"),
40:("原 solver 的一萬次更新，實際看了多少資料","用 batch、test_iter、test_interval 與 max_iter 展開所有評估時間點。初始與最後一次評估也算進去；原始預設 enum 與 delta 同時保留。")
}
GRAPH_GROUPS=list(range(1,21))+[35,38]
TRAIN_GROUPS=list(range(21,35))+[36,37,39,40]
COLORS=['#176b8c','#d66b35','#387c59','#8b65ad','#b64969','#72777e','#b79b32']

class Session:
    def __init__(self,lab,out,bookdir):
        self.lab=Path(lab).resolve();self.out=Path(out).resolve();self.bookdir=Path(bookdir).resolve()
        self.out.mkdir(parents=True,exist_ok=True)
        self.csv=self.out/'tables';self.csv.mkdir(exist_ok=True)
        self.figdir=self.out/'figures';self.figdir.mkdir(exist_ok=True)
        self.tables=[];self.figures=[];self.serial=0
        plt.rcParams.update({'figure.dpi':120,'savefig.dpi':160,'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold'})
    def link(self,p):return Path(os.path.relpath(Path(p).resolve(),self.bookdir)).as_posix()
    def table_html(self,name,frame):
        frame=pd.DataFrame(frame);self.serial+=1
        slug=f'{self.serial:04d}-'+re.sub('[^a-zA-Z0-9_-]+','-',name).strip('-')[:90]
        path=self.csv/(slug+'.csv');frame.to_csv(path,index=False,encoding='utf-8-sig',float_format='%.17g')
        self.tables.append({'title':name,'csv':self.link(path),'rows':len(frame),'columns':len(frame.columns),'cells':int(frame.size)})
        table=frame.to_html(index=False,max_rows=None,max_cols=None,float_format=lambda x:format(x,'.9g'),escape=True,border=0)
        return '<h4>'+html.escape(name)+'</h4><p><a href="'+html.escape(self.link(path),quote=True)+'">CSV</a></p><div style="overflow-x:auto">'+table+'</div>'
    def table(self,name,frame):display(HTML(self.table_html(name,frame)))
    def tree(self,value,name):
        if isinstance(value,dict):
            scalars={k:v for k,v in value.items() if not isinstance(v,(dict,list,np.ndarray))}
            out=self.table_html(name,[{'field':k,'value':v} for k,v in scalars.items()]) if scalars else ''
            for k,v in value.items():
                if k not in scalars:out+=self.tree(v,name+'/'+str(k))
            return out
        if isinstance(value,(list,np.ndarray)):
            try:a=np.asarray(value)
            except ValueError:a=np.array(value,dtype=object)
            if a.dtype.kind in 'biufUS' and a.ndim>0:
                if not a.size:return self.table_html(name,[{'value':'[]'}])
                if a.ndim==1:
                    frame=pd.DataFrame({'index':np.arange(len(a)),'value':a})
                else:
                    matrix=a.reshape(-1,a.shape[-1]);coords=list(np.ndindex(a.shape[:-1]))
                    frame=pd.DataFrame(matrix,columns=[str(i) for i in range(a.shape[-1])])
                    frame.insert(0,'row axes '+str(list(a.shape[:-1])),[','.join(map(str,c)) for c in coords])
                return self.table_html(name+' shape='+str(list(a.shape)),frame)
            return ''.join(self.tree(v,name+'/'+str(i)) for i,v in enumerate(value))
        return self.table_html(name,[{'value':value}])
    def run_fixed(self,data):
        p=self.out/'input.json';p.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        r=runtime.run('caffe_examples.py',['--data',str(p),'--out',str(self.out/'fixed')],threads=1,capture_output=True,text=True,encoding='utf-8')
        (self.out/'fixed-run.log').write_text(r.stdout+'\n'+r.stderr,encoding='utf-8')
        self.result=json.loads((self.out/'fixed/results.json').read_text(encoding='utf-8'))
        self.g=self.result['groups']
        display(Markdown(f"已用 Caffe 2015-12-14 CPU 執行 {len(self.g)} 組。\n\n[本次輸入]({self.link(p)}) · [完整結果]({self.link(self.out/'fixed/results.json')})"))
        return self.result
    def group(self,number,heading=True):
        g=self.g[str(number)];title,desc=TITLES[number]
        if heading:display(Markdown(f"## {number:02d}　{title}\n\n{desc}"))
        display(HTML(self.tree(g['inputs'],f'g{number:02d}/inputs')+self.tree(g['outputs'],f'g{number:02d}/outputs')))
        if g['artifacts']:
            links=[]
            for f in g['artifacts']:
                p=self.lab/f
                links.append('<a href="'+html.escape(self.link(p),quote=True)+'">'+html.escape(p.name)+'</a>')
            display(HTML('<p>'+' · '.join(links)+'</p>'))
        self.plot_group(number)
    def figure(self,fig,slug,caption):
        for ax in fig.axes:
            if ax.get_title():ax.set_title(ax.get_title(),y=1.02,pad=8,fontsize=ax.title.get_fontsize())
        fig.tight_layout(h_pad=3.0 if any('\n' in ax.get_title() for ax in fig.axes) else 1.5);p=self.figdir/(slug+'.png')
        fig.savefig(p,bbox_inches='tight',facecolor='white');plt.close(fig)
        display(Image(filename=str(p)));display(Markdown(caption))
        self.figures.append({'path':self.link(p),'caption':caption})
    def heat(self,ax,array,title,annotate=True,vmin=None,vmax=None):
        a=np.asarray(array,float)
        if a.ndim==0:a=a.reshape(1,1)
        elif a.ndim==1:a=a.reshape(1,-1)
        elif a.ndim>2:a=a.reshape(-1,a.shape[-1])
        m=ax.imshow(a,aspect='auto',cmap='RdBu_r',vmin=vmin,vmax=vmax)
        ax.set_title(title,fontsize=10,y=1.02,pad=8);ax.set_xticks(range(a.shape[1]));ax.set_yticks(range(a.shape[0]))
        if annotate and a.size<=64:
            for i,j in np.ndindex(a.shape):ax.text(j,i,f'{a[i,j]:.3g}',ha='center',va='center',fontsize=8,
                color='white' if abs(m.norm(a[i,j])-.5)>.32 else '#17212b')
        return m
    def panels(self,items,slug,caption,cols=3,common_scale=False):
        rows=math.ceil(len(items)/cols);fig,axes=plt.subplots(rows,cols,figsize=(cols*3.6,rows*2.9),squeeze=False)
        vmax=max(float(np.max(np.abs(np.asarray(a,float)))) for _,a in items) if common_scale else None
        vmin=-vmax if common_scale else None
        for ax,(name,a) in zip(axes.ravel(),items):self.heat(ax,a,name,vmin=vmin,vmax=vmax)
        for ax in axes.ravel()[len(items):]:ax.axis('off')
        self.figure(fig,slug,caption)
    def finish(self):
        report={'groups_displayed':getattr(self,'displayed_groups',[]),'fixed_groups_executed':len(self.g),
                'tables':self.tables,'figures':self.figures,'table_count':len(self.tables),
                'table_rows':sum(x['rows'] for x in self.tables),'table_cells':sum(x['cells'] for x in self.tables),
                'figure_count':len(self.figures)}
        p=self.out/'notebook-output-index.json';p.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        display(Markdown(f"本次留下 {len(self.tables)} 份完整 CSV、{len(self.figures)} 張圖。\n\n[輸出目錄與圖表說明]({self.link(p)})"))
        return report

    def plot_group(self,n):
        g=self.g[str(n)];q=g['inputs'];o=g['outputs'];slug=f'g{n:02d}'
        if n==1:
            fig,axes=plt.subplots(1,4,figsize=(12,3))
            axes[0].imshow(np.asarray(q['image_hwc']));axes[0].set_title('Original RGB (HWC)')
            for ax,k,name in zip(axes[1:],range(3),['B','G','R']):self.heat(ax,np.asarray(o['prepared_chw'])[k],name+' after preprocessing')
            self.figure(fig,slug,'左邊是原 RGB 影像，右邊逐通道顯示預處理後的實際數字。顏色通道順序與減去的平均值都能在上表對回。')
        elif n==2:
            self.panels([(k,v) for k,v in o['blobs'].items()],slug,'同一串元素換成不同形狀。每張圖的列按原座標順序展開；完整 shape 與座標見上表。')
        elif n==3:
            p=o['parameters'];fig,axes=plt.subplots(1,2,figsize=(10,3.5))
            for ax,key,title in [(axes[0],'total','Parameters (bias included)'),(axes[1],'mac_per_image','MAC per image')]:
                vals=[r[key] for r in p];ax.bar([r['layer'] for r in p],vals,color=COLORS[:len(p)]);ax.set_yscale('log');ax.set_title(title);ax.set_ylim(1,max(vals)*4)
                for i,v in enumerate(vals):ax.text(i,v*1.15,f'{v:,}',ha='center',fontsize=9)
            self.figure(fig,slug,f"四層合計 {o['total_parameters']:,} 個參數、每張 {o['mac_per_image']:,} 次乘加。縱軸採對數，柱頂保留確切數量。")
        elif n==4:
            self.panels([('scores',o['blobs']['scores']),('probability',o['blobs']['prob']),
                         ('dL/dscores',o['blob_gradients']['scores']),('dL/dx',o['blob_gradients']['x']),
                         ('dL/dW',o['parameter_gradients']['linear.0']),('dL/db',o['parameter_gradients']['linear.1'])],
                        slug,'前兩格是分類分數與機率，後四格沿同一次 forward 往回追梯度。每個權重的 row 是輸出類別，column 是輸入特徵。')
        elif n==5:
            self.panels([('x [N,C,H rows; W columns]',q['x']),('W [O,I,H rows; W columns]',q['w']),
                         ('convolution y',o['blobs']['y']),('dL/dx',o['blob_gradients']['x']),
                         ('dL/dW',o['parameter_gradients']['conv.0']),('dL/db',o['parameter_gradients']['conv.1'])],
                        slug,'所有輸入、卷積權重、輸出與梯度都畫在這裡。多維陣列保留最後一軸為欄，其餘座標依序攤成列。')
        elif n in [6,7,10]:
            self.panels([('input x',o['blobs']['x']),('output y',o['blobs']['y']),
                         ('upstream dL/dy',o['blob_gradients']['y']),('returned dL/dx',o['blob_gradients']['x'])],
                        slug,'先用左上輸入追右上輸出，再從上游梯度走回每個輸入位置。圖內數值來自同一次實際執行。',cols=2)
        elif n==8:
            names=list(o);fig,axes=plt.subplots(2,1,figsize=(10,5))
            for ax,key,title in [(axes[0],'blobs','Output y'),(axes[1],'blob_gradients','Returned dL/dx')]:
                arr=np.vstack([np.asarray(o[k][key]['y' if key=='blobs' else 'x']).ravel() for k in names])
                self.heat(ax,arr,title);ax.set_yticklabels([('ReLU (slope='+str(q['negative_slope'])+')') if k=='ReLU' else k for k in names]);ax.set_xticklabels([str(v) for v in np.asarray(q['x']).ravel()])
                ax.set_xlabel('Input value')
            self.figure(fig,slug,'每一欄是同一個輸入值。上圖看輸出是否飽和，下圖看給定上游梯度後實際傳回多少。')
        elif n==9:
            self.panels([(k,o[k]['blobs']['y']) for k in ['train_batch1','train_batch2','test']],
                        slug,'三張圖分別是第一批 TRAIN、第二批 TRAIN，以及用累積統計量處理第一批輸入的 TEST。請配合上方 bn.0、bn.1、bn.2 讀取。')
        elif n==11:
            grad=o['blob_gradients'];branches=[k for k in grad if k.startswith('x_input_0_split_')]
            fig,ax=plt.subplots(figsize=(8,3.5));x=np.arange(np.asarray(q['x']).size)
            for i,k in enumerate(branches):
                v=np.asarray(grad[k]).ravel();ax.bar(x+(i-(len(branches)-1)/2)*.32,v,width=.30,color=COLORS[i],label=k)
            ax.plot(x,np.asarray(grad['x']).ravel(),'ko',label='sum at x');ax.axhline(0,color='#777',lw=.8)
            ax.set_xticks(x);ax.set_xlabel('Input coordinate');ax.set_ylabel('dL/dx contribution');ax.legend(fontsize=8)
            self.figure(fig,slug,'每個座標的兩根柱分別顯示各分支梯度；黑點是相加後共同輸入 x 收到的梯度。正負貢獻各自從零起畫，方便看見抵銷。')
        elif n==12:
            a=np.asarray(o['head_a_only']['parameter_gradients']['trunk.0'])
            b=np.asarray(o['head_b_only']['parameter_gradients']['trunk.0'])
            both=np.asarray(o['both']['parameter_gradients']['trunk.0'])
            self.panels([('head A contribution',a),('head B contribution',b),('both heads',both),('both - A - B',both-a-b)],
                        slug,'兩個 head 的 loss 權重已納入各自梯度，四格使用同一組對稱色階。右下的差值約為 float32 捨入尺度，完整數字直接標在格內。',cols=2,common_scale=True)
        elif n==14:
            fig,axes=plt.subplots(1,2,figsize=(10,3.5));dist=np.asarray(o['distance'])
            axes[0].bar(np.arange(len(dist)),dist,color=COLORS[0]);axes[0].axhline(q['margin'],color=COLORS[1],ls='--',label='margin')
            axes[0].set_xticks(range(len(dist)));axes[0].set_xlabel('Pair');axes[0].set_ylabel('Euclidean distance');axes[0].legend()
            vals=np.stack([np.asarray(o[k]['blob_gradients']['a']).reshape(len(dist),-1)[:,0] for k in ['false','true']])
            for i,label in enumerate(['legacy=false','legacy=true']):axes[1].bar(np.arange(len(dist))+(i-.5)*.3,vals[i],width=.3,label=label,color=COLORS[i])
            axes[1].set_xticks(range(len(dist)));axes[1].set_xlabel('Pair');axes[1].set_ylabel('dL/da, coordinate 0');axes[1].legend()
            self.figure(fig,slug,'左圖把三對樣本的距離和 margin 並排；右圖比較兩種版本對 a 的第一個座標傳回的梯度。兩個座標的完整值見表。')
        elif n in [15,16]:
            self.panels([(k+' gradient',v) for k,v in o['parameter_gradients'].items()],slug,
                        '依每個 layer 的參數形狀顯示反傳結果，各格共用對稱色階。共享資料、共享梯度儲存狀態與完整參數另列在上表，方便追到實際累積的位置。',cols=2,common_scale=True)
        elif n==18:
            self.panels([('batch '+str(v['batch']),np.asarray(v['x']).reshape(len(v['x']),-1)) for v in o['batches']],
                        slug,'三批實際輸入並排。讀到資料尾端後回到開頭，值沿用送進 MemoryData 的陣列。')
        elif n==20:
            fig,ax=plt.subplots(figsize=(7,3.3));vals=[o['mean_of_batch_accuracy'],o['distinct_three_accuracy']]
            ax.bar(['2 batches / 4 positions','3 distinct examples'],vals,color=COLORS[:2]);ax.set_ylim(0,1);ax.set_ylabel('Accuracy')
            for i,v in enumerate(vals):ax.text(i,v+.025,f'{v:.6f}',ha='center')
            self.figure(fig,slug,'兩種平均方式的分母不同。上表列出的第二批會重複第一筆，圖中數值直接由各批輸出彙整。')
        elif n==26:
            fig,axes=plt.subplots(2,2,figsize=(11,7))
            for i,num in enumerate(range(21,27)):
                rows=self.g[str(num)]['outputs']['trace'];method=self.g[str(num)]['inputs']['method']
                steps=[r['step'] for r in rows];vectors=np.array([flat(r['after']) for r in rows])
                axes[0,0].plot(steps,[r['loss_before'] for r in rows],marker='o',color=COLORS[i],label=method)
                for j,ax in enumerate([axes[0,1],axes[1,0],axes[1,1]]):ax.plot(steps,vectors[:,j],marker='o',color=COLORS[i])
            for ax,title in zip(axes.ravel(),['Loss before update','Weight 0 after update','Weight 1 after update','Bias after update']):
                ax.set_title(title);ax.set_xlabel('Update');ax.grid(alpha=.2)
            axes[0,0].legend(fontsize=8,ncol=2);self.figure(fig,'g21-26','六個 solver 使用相同資料與初值。左上看更新前 loss，其餘三格追更新後的每個參數；完整 history 在各組表內。')
        elif n==27:
            fig,ax=plt.subplots(figsize=(10,4))
            for i,(name,rows) in enumerate(o.items()):ax.plot([r['iter_used'] for r in rows],[r['update'] for r in rows],marker='o',label=name,color=COLORS[i],drawstyle='steps-post' if name in ['step','multistep'] else 'default')
            ax.set_xlabel('Iteration used');ax.set_ylabel('Actual update (gradient = 1)');ax.legend(ncol=4,fontsize=9);ax.grid(alpha=.2)
            self.figure(fig,slug,'梯度固定為 1，曲線直接顯示當步 learning rate。橫軸從 solver 的 iteration=0 開始；step 與 multistep 以階梯線標出切換。')
        elif n==28:
            fig,axes=plt.subplots(1,2,figsize=(11,4));keys=['summed_raw','after_clip','after_normalize','effective_gradient']
            for ax,kind in zip(axes,['L1','L2']):
                values=np.array([flat(o[kind][k]) for k in keys])
                for j,label in enumerate(['W0','W1','bias']):ax.plot(range(4),values[:,j],marker='o',label=label,color=COLORS[j])
                ax.set_xticks(range(4),['sum','clip','average','add regularizer']);ax.set_title(kind);ax.set_ylabel('Gradient');ax.legend();ax.axhline(0,color='#999',lw=.7)
            self.figure(fig,slug,'同一組梯度依原版 solver 順序經過四站。最後一站才加入正則化項，因此裁切後的範數和實際送進更新器的範數可能不同。')
        elif n==30:
            fig,axes=plt.subplots(1,3,figsize=(12,3.5))
            for i,name in enumerate(['uninterrupted','restored_solverstate','weights_only']):
                vals=np.vstack([flat(o['at_snapshot'])]+[flat(r['weights']) for r in o[name]])
                for j,ax in enumerate(axes):ax.plot(range(len(vals)),vals[:,j],marker=['o','x','s'][i],ls=['-','--',':'][i],label=name,color=COLORS[i])
            for j,ax in enumerate(axes):ax.set_title(['W0','W1','bias'][j]);ax.set_xlabel('Updates after checkpoint');ax.grid(alpha=.2)
            axes[0].legend(fontsize=8);self.figure(fig,slug,'三條路從同一組權重出發。持續訓練與還原 solverstate 的點重疊；只讀權重的路徑重新開始累積 history。')
        elif n==31:
            fig,ax=plt.subplots(figsize=(8,3.5));x=np.arange(3)
            for i,name in enumerate(['fresh_frozen_solver','restored_momentum_frozen_solver']):
                drift=flat(o[name]['after'])-flat(o[name]['before']);ax.bar(x+(i-.5)*.32,drift,.32,label=name,color=COLORS[i])
            ax.set_xticks(x,['W0','W1','bias']);ax.set_ylabel('Parameter after - before');ax.legend(fontsize=8);ax.axhline(0,color='#777',lw=.7)
            self.figure(fig,slug,'兩種情況的 lr_mult 都是 0。還原非零 momentum history 的 solver 仍有位移，從零 history 開始的 solver 保持原值。')
        elif n==33:
            f=np.vstack([np.asarray(q['x']).ravel(),np.asarray(o['train']['blobs']['y']).ravel(),np.asarray(o['test']['blobs']['y']).ravel()])
            b=np.vstack([np.asarray(o['train']['blob_gradients']['x']).ravel(),np.asarray(o['test']['blob_gradients']['x']).ravel()])
            fig,axes=plt.subplots(2,1,figsize=(10,5));self.heat(axes[0],f,'Dropout forward');axes[0].set_yticklabels(['input','TRAIN','TEST'])
            self.heat(axes[1],b,'Returned dL/dx');axes[1].set_yticklabels(['TRAIN','TEST'])
            self.figure(fig,slug,'上圖是同一組輸入的 TRAIN 與 TEST 輸出，下圖是傳回輸入的梯度。抽到的零位置與保留值縮放都能對回 mask 表。')
        elif n==35:
            z=np.asarray(o['blobs']['z']);fig,axes=plt.subplots(1,2,figsize=(10,4));axes[0].scatter(z[:,0],z[:,1],s=70,color=COLORS[0])
            for i,(point,target) in enumerate(zip(z,o['nearest_other'])):
                axes[0].annotate(str(i),point,xytext=(5,6),textcoords='offset points')
                axes[0].annotate('',z[target],xytext=point,arrowprops={'arrowstyle':'->','color':COLORS[1],'alpha':.6})
            extent=max(np.ptp(z,axis=0))*1.25;center=(z.min(axis=0)+z.max(axis=0))/2
            axes[0].set_xlim(center[0]-extent/2,center[0]+extent/2);axes[0].set_ylim(center[1]-extent/2,center[1]+extent/2)
            axes[0].set_aspect('equal',adjustable='box')
            axes[0].set_xlabel('Embedding coordinate 0');axes[0].set_ylabel('Embedding coordinate 1');axes[0].set_title('Nearest other example')
            self.heat(axes[1],o['pairwise_euclidean'],'All pairwise distances')
            self.figure(fig,slug,'左圖是四個實際 embedding，兩軸每單位長度相同；箭頭連到距離最近的另一筆。右圖列出全部兩兩距離，對角線是自己到自己的零距離。')
        elif n==36:
            names=['FULL','VALID','BATCH_SIZE','NONE'];fig,axes=plt.subplots(1,2,figsize=(10,3.5))
            for ax,vals,title in [(axes[0],[o[k]['blobs']['loss'] for k in names],'Loss'),
                                  (axes[1],[np.linalg.norm(o[k]['blob_gradients']['score']) for k in names],'Norm of dL/dscore')]:
                ax.bar(names,vals,color=COLORS[:4]);ax.set_title(title);ax.tick_params(axis='x',rotation=15)
                for i,v in enumerate(vals):ax.text(i,v,f'{v:.4g}',ha='center',va='bottom',fontsize=9)
                ax.margins(y=.2)
            self.figure(fig,slug,'同一批分數只改 normalization，loss 與梯度尺度一起改變。被忽略位置的梯度及全忽略案例保存在上表。')
        elif n==37:
            names=list(o);x=np.arange(len(names));fig,ax=plt.subplots(figsize=(12,4))
            ax.bar(x-.18,[o[k]['theoretical_variance'] for k in names],.36,label='Theoretical',color=COLORS[0])
            ax.bar(x+.18,[o[k]['population_variance'] for k in names],.36,label='Observed full sample',color=COLORS[1])
            ax.set_yscale('log');ax.set_xticks(x,names,rotation=20,ha='right');ax.set_ylabel('Variance (log scale)');ax.legend()
            self.figure(fig,slug,'每個柱子的實際變異數使用該矩陣全部權重計算。理論值由本組的 fan_in、fan_out、Gaussian 標準差決定。')
        elif n==38:
            fig,axes=plt.subplots(1,2,figsize=(10,3.5));vals=[o['direct_3x3_weights'],o['reduced_3x3_weights']]
            axes[0].bar(['Direct 3x3','1x1 + 3x3'],vals,color=COLORS[:2]);axes[0].set_title('Weights in the 3x3 branch')
            for i,v in enumerate(vals):axes[0].text(i,v,f'{v:,}',ha='center',va='bottom')
            names=['b1','b3','b5','bp'];channels=[o['inception_blob_shapes'][k][1] for k in names]
            axes[1].bar(['1x1','3x3','5x5','pool + 1x1'],channels,color=COLORS[:4]);axes[1].set_title('Channels before concatenation')
            for i,v in enumerate(channels):axes[1].text(i,v,str(v),ha='center',va='bottom')
            for ax in axes:ax.margins(y=.2)
            self.figure(fig,slug,'左圖把降維層自己的權重也算進去；右圖各分支的空間尺寸相同，串接後通道數等於四根柱子相加。')

def flat(p):
    return np.concatenate([np.asarray(v,float).ravel() for v in p.values()])

def csv_only(s,name,frame):
    frame=pd.DataFrame(frame);s.serial+=1
    slug=f'{s.serial:04d}-'+re.sub('[^a-zA-Z0-9_-]+','-',name).strip('-')[:90]
    path=s.csv/(slug+'.csv');frame.to_csv(path,index=False,encoding='utf-8-sig',float_format='%.17g')
    s.tables.append({'title':name,'csv':s.link(path),'rows':len(frame),'columns':len(frame.columns),
                     'cells':int(frame.size),'display':'linked-full-csv'})
    return s.link(path)

def training_curves(s,folder,tag):
    r=json.loads((Path(folder)/'results.json').read_text(encoding='utf-8'))['models']
    fig,axes=plt.subplots(2,2,figsize=(11,7))
    for col,name in enumerate(['original','compact']):
        model=r[name];curve=model['curve'];step=[p['step'] for p in curve]
        for row,metric in enumerate(['ce','accuracy']):
            ax=axes[row,col]
            ax.plot(step,[p['train_'+metric] for p in curve],marker='o',label='Train monitor',color=COLORS[0])
            ax.plot(step,[p['validation_'+metric] for p in curve],marker='s',label='Validation',color=COLORS[1])
            selected=next(p for p in curve if p['step']==model['selected_step'])
            ax.scatter([selected['step']],[selected['validation_'+metric]],s=130,facecolors='none',edgecolors='#111',zorder=5,label='Selected by validation CE')
            ax.set_title(name+' / '+metric);ax.set_xlabel('Update');ax.grid(alpha=.2)
            if row==0:ax.set_yscale('log');ax.set_ylabel('Cross-entropy (log scale)')
            if row==1:ax.set_ylim(0,1.02)
    axes[0,0].legend(fontsize=8)
    s.figure(fig,tag+'-source-curves','原架構與小架構各用自己的更新步數作橫軸；CE 使用對數縱軸，方便追到後段的小幅變化。訓練曲線評估固定前 1,024 筆（資料較少時使用全部），方形是 validation，黑圈標出 validation CE 選到的模型。')
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for i,name in enumerate(['transfer_head','transfer_all','target_scratch']):
        model=r[name];curve=model['curve']
        for ax,metric in zip(axes,['validation_ce','validation_accuracy']):
            ax.plot([p['step'] for p in curve],[p[metric] for p in curve],marker='o',label=name,color=COLORS[i])
            selected=next(p for p in curve if p['step']==model['selected_step'])
            ax.scatter([selected['step']],[selected[metric]],s=85,facecolors='none',edgecolors=COLORS[i])
    for ax,title in zip(axes,['Target validation CE','Target validation accuracy']):
        ax.set_title(title);ax.set_xlabel('Update');ax.grid(alpha=.2);ax.legend(fontsize=8)
    axes[1].set_ylim(0,1.02)
    s.figure(fig,tag+'-target-curves','三條路使用同一組平移後的數字與奇偶標籤、同一組 batch 和新 head 初值。比較只動 head、全網路微調、從頭開始三種訓練；空心圈標出各自以 validation CE 選到的 checkpoint，左右兩圖標記同一步。')

def show_training(s,folder,tag,trace_local_index=0):
    folder=Path(folder);r=json.loads((folder/'results.json').read_text(encoding='utf-8'))
    desc=json.loads((folder/'data-description.json').read_text(encoding='utf-8'))
    display(Markdown('## '+('完整保存的五個模型' if tag=='saved' else '這次重新訓練的五個模型')))
    display(HTML(s.tree(r['config'],tag+'/configuration')+s.tree(desc,tag+'/data-description')))
    models=[];metrics=[];layouts=[]
    for name,m in r['models'].items():
        selected=next(p for p in m['curve'] if p['step']==m['selected_step'])
        prefix='target' if m['classes']==2 else 'source'
        test=m['evaluation']['best'][prefix+'_test']
        models.append({'model':name,'parameters':m['parameter_count'],'trainable':m['trainable_parameter_count'],
                       'updates':m['steps'],'selected_step':m['selected_step'],'validation_CE':selected['validation_ce'],
                       'test_accuracy':test['accuracy'],'test_errors':test['errors'],'test_count':test['count'],
                       'full_gradient_steps':m['full_gradient_update_trace_steps']})
        for stage,splits in m['evaluation'].items():
            for split,v in splits.items():metrics.append({'model':name,'stage':stage,'split':split,**v})
        layout=json.loads((folder/name/'parameter-layout.json').read_text(encoding='utf-8'))
        for key,shape in layout['shapes'].items():
            begin,end=layout['slices'][key];layouts.append({'model':name,'parameter':key,'shape':str(shape),'flat_start':begin,'flat_end_exclusive':end,'count':end-begin})
    s.table(tag+'/model-selection-and-test',models);s.table(tag+'/all-initial-best-last-evaluations',metrics)
    s.table(tag+'/all-parameter-layouts',layouts)
    for name,m in r['models'].items():s.table(tag+'/'+name+'/all-checkpoints',m['curve'])
    training_curves(s,folder,tag)
    display(Markdown('### 一個卷積權重與一個分類頭權重，逐步怎麼變\n\n每列保留更新前值、原始梯度、實際扣除量和更新後值。TRACE_LOCAL_INDEX 可改成該參數區塊內的其他位置；完整陣列保存在各模型的 updates.npz。'))
    links=[];trace_rows=[]
    for name,m in r['models'].items():
        base=folder/name;layout=json.loads((base/'parameter-layout.json').read_text(encoding='utf-8'))
        head='parity.0' if m['classes']==2 else 'ip2.0'
        selected_keys=['conv1.0',head]
        positions=[layout['slices'][k][0]+trace_local_index for k in selected_keys]
        for k in selected_keys:
            assert trace_local_index < layout['slices'][k][1]-layout['slices'][k][0]
        with np.load(base/'updates.npz') as z:
            steps=z['steps'];before=z['theta_before'][:,positions];grad=z['raw_gradient'][:,positions]
            update=z['actual_update'][:,positions];after=z['theta_after'][:,positions]
            for i,stepno in enumerate(steps):
                for j,key in enumerate(selected_keys):
                    trace_rows.append({'model':name,'step':int(stepno),'parameter':key,'local_index':trace_local_index,
                                       'flat_index':positions[j],'before':float(before[i,j]),'raw_gradient':float(grad[i,j]),
                                       'actual_update':float(update[i,j]),'after':float(after[i,j])})
            frame=pd.DataFrame({'step':np.arange(1,len(z['all_step_loss'])+1),'loss':z['all_step_loss']})
            for j,coord in enumerate(z['probe_coordinates']):
                frame['theta_'+str(coord)]=z['all_probe_theta'][:,j];frame['update_'+str(coord)]=z['all_probe_update'][:,j]
            href=csv_only(s,tag+'/'+name+'/every-step-and-24-coordinates',frame)
            links.append(f"[{name} 每一步 loss、24 座標與更新量]({href}) · [完整更新陣列]({s.link(base/'updates.npz')})")
        for stage,splits in m['evaluation'].items():
            for split in splits:
                with np.load(base/(stage+'-'+split+'-predictions.npz')) as z:
                    frame=pd.DataFrame({'row':np.arange(len(z['label'])),'label':z['label'],'prediction':z['pred'],'CE':z['per_sample_ce']})
                    for j in range(z['prob'].shape[1]):frame['p_'+str(j)]=z['prob'][:,j]
                csv_only(s,tag+'/'+name+'/'+stage+'-'+split+'-all-predictions',frame)
    s.table(tag+'/all-saved-steps-for-selected-parameters',trace_rows)
    display(Markdown('\n\n'.join(links)))
    s.table(tag+'/prediction-file-index',[{'CSV':x['csv'],'rows':x['rows']} for x in s.tables if x['title'].startswith(tag+'/') and x['title'].endswith('all-predictions')])
    return r

def dataset_pictures(s,folder,tag):
    folder=Path(folder);cfg=json.loads((folder/'config.json').read_text(encoding='utf-8'))
    with np.load(folder/'data.npz') as z:
        x=z['source_test_X'][:8].copy();y=z['source_test_y'][:8].copy();shift=z['target_test_X'][:8].copy();parity=z['target_test_y'][:8].copy()
    predictions={}
    for name in ['original','compact']:
        with np.load(folder/name/'best-source_test-predictions.npz') as z:predictions[name]=z['pred'][:8].copy()
    fig,axes=plt.subplots(2,4,figsize=(10,5.4))
    for i,ax in enumerate(axes.ravel()):
        ax.imshow(x[i,0],cmap='gray',vmin=0,vmax=255);ax.axis('off')
        ax.set_title(f'ID {i}: true {int(y[i])}\noriginal {predictions["original"][i]}, compact {predictions["compact"][i]}',fontsize=10)
    s.figure(fig,tag+'-eight-test-images','測試集前八張原圖，標出真實數字與兩個選定模型的預測。對應完整十類機率與每筆 CE 可在 CSV 查到。')
    fig,axes=plt.subplots(4,4,figsize=(10,10))
    for i in range(8):
        a=axes[i//2,(i%2)*2];b=axes[i//2,(i%2)*2+1]
        a.imshow(x[i,0],cmap='gray',vmin=0,vmax=255);b.imshow(shift[i,0],cmap='gray',vmin=0,vmax=255)
        a.set_title(f'ID {i}: digit {y[i]}',fontsize=10);b.set_title(f'Shifted: parity {parity[i]}',fontsize=10);a.axis('off');b.axis('off')
    s.figure(fig,tag+'-shifted-parity-images',f"每對左邊是原圖、右邊是平移後輸入。本次 dx={cfg['shift_xy'][0]}、dy={cfg['shift_xy'][1]}；移出邊界的像素丟棄，空出的位置補零。目標改成 digit % 2，0 為偶數、1 為奇數。")

def feature_pictures(s,folder,tag,sample=0):
    folder=Path(folder);model='compact';p=folder/model/'probes.npz'
    with np.load(p) as z:
        values={k:z['best_'+str(sample)+'__'+k].copy() for k in ['data','conv1','pool1','conv2','pool2','ip1','scores','prob']}
    items=[]
    for key in ['data','conv1','pool1','conv2','pool2']:
        a=values[key][0]
        for channel in range(a.shape[0]):items.append((f'{key} / c{channel}',a[channel]))
    cols=5;rows=math.ceil(len(items)/cols);fig,axes=plt.subplots(rows,cols,figsize=(12,rows*2.25),squeeze=False)
    for ax,(name,a) in zip(axes.ravel(),items):
        ax.imshow(a,cmap='gray' if name.startswith('data') else 'RdBu_r');ax.set_title(name,fontsize=9);ax.axis('off')
    for ax in axes.ravel()[len(items):]:ax.axis('off')
    s.figure(fig,tag+'-compact-all-spatial-channels',f"小模型 best 狀態、測試圖 ID {sample}。依序顯示輸入及 conv1、pool1、conv2、pool2 的全部通道；每格依自身範圍上色，用來讀空間形狀，實際大小另由完整數值表比較。")
    for key,value in values.items():display(HTML(s.tree(value,tag+'/probe-'+str(sample)+'/'+key)))
    fig,axes=plt.subplots(1,3,figsize=(12,3.3))
    for ax,key in zip(axes,['ip1','scores','prob']):
        a=values[key].ravel();ax.bar(np.arange(len(a)),a,color=COLORS[0]);ax.set_title(key);ax.set_xlabel('Coordinate / class')
        if len(a)<=10:ax.set_xticks(range(len(a)))
    s.figure(fig,tag+'-compact-feature-to-probability',f"同一張 ID {sample} 經過 ip1、十類 scores 與 softmax 機率。前一張空間特徵圖與這裡的長向量，來自同一次 best 模型前傳。")

def confusion_pictures(s,folder,tag):
    folder=Path(folder);fig,axes=plt.subplots(1,2,figsize=(11,4.5))
    for ax,name in zip(axes,['original','compact']):
        with np.load(folder/name/'best-source_test-predictions.npz') as z:
            cm=np.zeros((10,10),int);np.add.at(cm,(z['label'].astype(int),z['pred'].astype(int)),1)
        im=ax.imshow(cm,cmap='Blues');ax.set_xticks(range(10));ax.set_yticks(range(10));ax.set_xlabel('Predicted digit');ax.set_ylabel('True digit');ax.set_title(name)
        for i,j in np.ndindex(cm.shape):
            if cm[i,j]:ax.text(j,i,str(cm[i,j]),ha='center',va='center',fontsize=7,color='white' if cm[i,j]>cm.max()*.55 else '#15202b')
        s.table(tag+'/'+name+'/test-confusion',pd.DataFrame(cm,columns=[str(i) for i in range(10)]).reset_index(names='true'))
    s.figure(fig,tag+'-test-confusion','每一列是真實類別、每一欄是預測類別。格內是筆數，對角線以外保留實際錯誤分布。')

def error_pictures(s,folder,tag,model='compact',count=12):
    folder=Path(folder);r=json.loads((folder/model/'results.json').read_text(encoding='utf-8'))
    prefix='target' if r['classes']==2 else 'source'
    with np.load(folder/model/('best-'+prefix+'_test-predictions.npz')) as z:
        label=z['label'].copy();pred=z['pred'].copy();prob=z['prob'].copy();ce=z['per_sample_ce'].copy()
    ids=np.flatnonzero(label!=pred)
    rows=[{'test_id':int(i),'label':int(label[i]),'prediction':int(pred[i]),'predicted_probability':float(prob[i,pred[i]]),'CE':float(ce[i])} for i in ids]
    href=csv_only(s,tag+'/'+model+'/all-test-errors',pd.DataFrame(rows))
    display(Markdown(f"### {model} 的實際錯例\n\n錯誤 {len(ids)}／{len(label)} 筆。[全部錯例]({href})"))
    chosen=ids[:count]
    if not len(chosen):
        display(Markdown('本次選定模型在這份測試集的每筆預測均與標籤相同。'));return
    with np.load(folder/'data.npz') as z:images=z[prefix+'_test_X'][chosen].copy()
    cols=4;nr=math.ceil(len(chosen)/cols);fig,axes=plt.subplots(nr,cols,figsize=(10,nr*2.6),squeeze=False)
    for ax,i,img in zip(axes.ravel(),chosen,images):
        ax.imshow(img[0],cmap='gray',vmin=0,vmax=255);ax.axis('off')
        ax.set_title(f'ID {i}: true {label[i]}, pred {pred[i]}\np(pred)={prob[i,pred[i]]:.3f}',fontsize=10)
    for ax in axes.ravel()[len(chosen):]:ax.axis('off')
    s.figure(fig,tag+'-'+model+'-test-errors',f'依測試集 ID 順序顯示前 {len(chosen)} 個錯例。標題列出真實標籤、預測類別及該預測的機率；完整錯例清單保留全部錯誤 ID。')

def fresh_training(s,config):
    p=s.out/'training-config.json';p.write_text(json.dumps(config,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    out=s.out/'training'
    r=runtime.run('caffe_training.py',['--config',str(p),'--out',str(out)],threads=1,capture_output=True,text=True,encoding='utf-8')
    (s.out/'training-run.log').write_text(r.stdout+'\n'+r.stderr,encoding='utf-8')
    data=json.loads((out/'results.json').read_text(encoding='utf-8'))
    display(Markdown(f"這次已重新執行 {sum(v['steps'] for v in data['models'].values())} 次 Caffe 更新。\n\n[完整執行紀錄]({s.link(s.out/'training-run.log')}) · [本次模型與結果]({s.link(out/'results.json')})"))
    return out
