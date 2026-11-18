"""Figures for fixed operator-diagonalization calculations."""
from pathlib import Path
from fractions import Fraction
import argparse,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch
from PIL import Image

FONT=Path('C:/Windows/Fonts/msjh.ttc')
if FONT.exists():
    font_manager.fontManager.addfont(str(FONT))
    plt.rcParams['font.family']=[font_manager.FontProperties(fname=str(FONT)).get_name(),'DejaVu Sans']
plt.rcParams.update({'font.size':13,'axes.titlesize':16,'axes.labelsize':13,
 'axes.unicode_minus':False,'mathtext.fontset':'dejavusans','figure.facecolor':'white',
 'axes.spines.top':False,'axes.spines.right':False,'savefig.facecolor':'white'})
C=['#17699a','#d97920','#239077','#b5485d']
def finish(fig):
    for ax in fig.axes:
        if ax.get_yscale() in ('log','symlog'):
            for tick in ax.get_yticklabels(which='both'):tick.set_fontfamily('DejaVu Sans')
        if ax.get_xscale() in ('log','symlog'):
            for tick in ax.get_xticklabels(which='both'):tick.set_fontfamily('DejaVu Sans')
    fig.tight_layout(pad=1.4)

def exact(z):return str(Fraction(str(z)))
def table(ax,a,title='',rows=None,cols=None,fontsize=14):
    ax.axis('off');a=np.asarray(a)
    txt=[[str(x) for x in row] for row in a]
    tab=ax.table(cellText=txt,rowLabels=rows,colLabels=cols,loc='center',cellLoc='center')
    tab.auto_set_font_size(False);tab.set_fontsize(fontsize);tab.scale(1,1.9)
    for (r,c),cell in tab.get_celld().items():
        cell.set_edgecolor('#c7d4df')
        cell.set_facecolor('#eff5f8' if (cols and r==0) else 'white')
    ax.set_title(title,pad=16);return tab
def axes3(ax,lim=3):
    ax.set(xlim=(-lim,lim),ylim=(-lim,lim),zlim=(-lim,lim),xlabel='x',ylabel='y',zlabel='z')
    ax.view_init(24,35);ax.set_box_aspect((1,1,.8))
def vector3(ax,v,label,color,offset=(.1,.1,.1)):
    ax.quiver(0,0,0,*v,color=color,linewidth=2.3,arrow_length_ratio=.1)
    p=np.asarray(v)+offset;ax.text(*p,label,color=color,fontsize=12,
        bbox={'facecolor':'white','alpha':.8,'edgecolor':'none','pad':1})
def draw_graph(ax,h):
    pos={0:(0,1),1:(0,0),2:(1,1),3:(1,0)}
    ax.set(xlim=(-.3,1.3),ylim=(-.35,1.35),aspect='equal');ax.axis('off')
    for j in range(4):
        for i in range(4):
            if h[i,j]==0:continue
            pair=tuple(sorted((i,j)));rad=.15 if h[j,i]!=0 else 0
            ar=FancyArrowPatch(pos[j],pos[i],arrowstyle='-|>',mutation_scale=16,
                connectionstyle=f'arc3,rad={rad}',shrinkA=22,shrinkB=22,
                lw=1.6,color='#657b8c')
            ax.add_patch(ar)
    for i,p in pos.items():
        ax.scatter(*p,s=1000,color=C[i],zorder=3)
        ax.text(*p,str(i+1),ha='center',va='center',color='white',fontsize=18,zorder=4)

def make_figures(data,out,only=None):
    data=Path(data);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    r=json.loads((data/'results.json').read_text(encoding='utf-8'))
    z=np.load(data/'arrays.npz');manifest=[]
    old=out/'manifest.json'
    if old.exists():manifest=json.loads(old.read_text(encoding='utf-8'))['figures']
    def ex(key):
        q=r['exact_arrays'][key]
        return np.array(q['values'],dtype=object).reshape(q['shape'])
    def want(n):return only is None or n in only
    def save(fig,n,key,title,alt,caption,keys):
        finish(fig)
        path=out/f'{n:02d}-{key}.png';fig.savefig(path,dpi=150,bbox_inches='tight');plt.close(fig)
        with Image.open(path) as im:w,h=im.size
        item={'number':n,'key':key,'path':path.as_posix(),'width':w,'height':h,
              'title':title,'alt':alt,'caption':caption,'data_keys':keys}
        nonlocal manifest
        manifest=[x for x in manifest if x['number']!=n]+[item]
    if want(1):
        fig,axs=plt.subplots(1,2,figsize=(11,4.3))
        table(axs[0],ex('source_A_matrix'),'標準矩陣 A：每欄是 T(eⱼ)',
              rows=['x 分量','y 分量','z 分量'],cols=['T(e₁)','T(e₂)','T(e₃)'])
        xx=np.arange(3);a=z['source_A_matrix']
        for j in range(3):axs[1].bar(xx+(j-1)*.24,a[:,j],.24,color=C[j],label=f'T(e{j+1})')
        axs[1].set(xticks=xx,xticklabels=['x','y','z'],ylabel='輸出分量',title='三個標準基底各自送到哪裡')
        axs[1].axhline(0,color='#7b8790',lw=.8);axs[1].legend(loc='upper center',bbox_to_anchor=(.5,-.13),ncol=3)
        save(fig,1,'operator-columns','從 T 讀出 A','左表列出 A 的三欄；右圖比較三個標準基底的輸出分量。','把 e₁、e₂、e₃ 分別代入 T，得到的三個向量依序放在 A 的三欄。',['source_A_matrix'])
    if want(2):
        fig,axs=plt.subplots(1,2,figsize=(11,4.6))
        table(axs[0],ex('source_A_eig0_rref'),'A + I 的 RREF：一個主元')
        table(axs[1],ex('source_A_eig1_rref'),'A − 2I 的 RREF：兩個主元')
        save(fig,2,'two-eigenspace-rrefs','從列運算找到兩個特徵空間','左表 A+I 的 RREF 只剩一個非零列；右表 A−2I 的 RREF 有兩個主元。','λ=−1 時留下兩個自由變數；λ=2 時留下一個自由變數，兩個特徵空間的維度分別是 2 與 1。',['source_A_eig0_rref','source_A_eig1_rref'])
    if want(3):
        fig=plt.figure(figsize=(11.5,5));ax=fig.add_subplot(121,projection='3d')
        s,t=np.meshgrid(np.linspace(-2,2,8),np.linspace(-2,2,8))
        ax.plot_surface(s,-s,t,color='#9dcbe1',alpha=.32)
        p=z['source_P'];vector3(ax,p[:,0],'p₁',C[0],(-.3,.2,.1));vector3(ax,p[:,1],'p₂',C[1],(.2,.1,.1))
        vector3(ax,p[:,2],'p₃',C[2],(.1,-.2,.1));axes3(ax,3.5);ax.set_title('兩個平面內方向，加上一個平面外方向')
        ax2=fig.add_subplot(122);table(ax2,ex('source_P'),'P 的欄向量',cols=['p₁，λ=−1','p₂，λ=−1','p₃，λ=2'])
        save(fig,3,'eigenbasis-geometry','三個方向組成基底','左圖藍色平面為 x+y=0，p₁與p₂在平面內，p₃離開該平面；右表列P。','E₋₁ 是平面 x+y=0；p₃=(3,−2,1) 的前兩分量和為 1，因此替這個平面補上第三個方向。',['source_P'])
    if want(4):
        fig,ax=plt.subplots(figsize=(11.5,4.5))
        a=np.column_stack([ex('source_v')[:,0],ex('source_coordinates')[:,0],
                           ex('source_scaled_coordinates')[:,0],ex('source_image')[:,0]])
        table(ax,a,'同一個輸入，走完 P⁻¹ → D → P',
              cols=['標準座標 v','基底座標 c','作用後座標 Dc','標準座標 Av'],rows=['第1分量','第2分量','第3分量'],fontsize=16)
        save(fig,4,'four-coordinate-stages','把四個節點填入數字','表格依序列出(1,2,4)、(8,1,3)、(−8,−1,6)與(26,−20,5)。','P⁻¹ 將 v 換成基底座標；D 分別乘上 −1、−1、2；P 再把結果組回標準座標。',['source_v','source_coordinates','source_scaled_coordinates','source_image'])
    if want(5):
        fig,axs=plt.subplots(1,2,figsize=(11,4.4))
        table(axs[0],ex('source_AP'),'逐欄計算 A pⱼ',cols=['A p₁','A p₂','A p₃'])
        table(axs[1],ex('source_PD'),'逐欄計算 λⱼ pⱼ',cols=['−p₁','−p₂','2p₃'])
        save(fig,5,'ap-equals-pd','AP 與 PD 逐欄相同','兩張表各有三欄，左為 AP、右為 PD，九個分量逐項相同。','AP=PD 的每一欄都是特徵向量方程。P 可逆時，右乘 P⁻¹ 就得到 A=PDP⁻¹。',['source_AP','source_PD'])
    if want(6):
        fig,axs=plt.subplots(1,3,figsize=(13,4.3))
        for ax,key,title in zip(axs,['scaled','within_repeated_space','across_eigenspaces'],
             ['縮放各基底向量','混合相同特徵值的方向','混合不同特徵值的方向']):
            table(ax,ex(key+'_representation'),title)
        save(fig,6,'change-an-eigenbasis','哪些換基底仍保留對角形式','三張表依序為縮放基底、混合同一特徵空間、混合不同特徵空間後的表示矩陣；第三張右上有−3。','前兩種改法保留對角矩陣；第三種仍是一組基底，但新座標中的第一與第三分量出現耦合。',['scaled_representation','within_repeated_space_representation','across_eigenspaces_representation'])
    if want(7):
        fig,axs=plt.subplots(1,2,figsize=(11,4.5))
        table(axs[0],ex('wrong_operator'),'P 不動，只把 D 的順序改錯')
        vals=np.column_stack([z['source_image'][:,0],z['wrong_output'][:,0]])
        x=np.arange(3)
        for j,name in enumerate(['正確 Av','錯配後的輸出']):axs[1].bar(x+(j-.5)*.34,vals[:,j],.34,color=C[j],label=name)
        axs[1].set(xticks=x,xticklabels=['x','y','z'],ylabel='輸出分量',title='同一個 v 得到不同結果')
        axs[1].axhline(0,color='#7b8790',lw=.8);axs[1].legend()
        save(fig,7,'match-columns-and-values','特徵向量與特徵值要一起換順序','左表顯示只交換D而保留P所得的另一個矩陣；右圖比較它和A對v的輸出。','換 P 的欄順序時，D 的對角元素也要跟著換。只動一邊，表示的算子就會改變。',['wrong_operator','source_image','wrong_output'])
    if want(8):
        fig,axs=plt.subplots(1,2,figsize=(11.4,4.6))
        a=np.column_stack([ex('minus_component')[:,0],ex('two_component')[:,0],ex('source_v')[:,0]])
        table(axs[0],a,'沿兩個特徵空間拆開 v',cols=['E₋₁v','E₂v','相加得到 v'])
        vals=[float(np.sum(z['minus_component']**2)),float(np.sum(z['two_component']**2)),
              float(np.sum(z['source_v']**2))]
        axs[1].bar(['‖E₋₁v‖²','‖E₂v‖²','‖v‖²'],vals,color=C[:3])
        for i,val in enumerate(vals):axs[1].text(i,val+3,str(int(val)),ha='center')
        axs[1].set(ylim=(0,max(vals)*1.2),ylabel='長度平方',title='這裡的兩個投影方向不是正交的')
        save(fig,8,'oblique-components','拆開後的兩部分會互相抵消','左表兩分量為(−8,8,1)與(9,−6,3)，相加為(1,2,4)；右圖長度平方為129、126、21。','兩個分量的內積為 −117。長度平方還包含內積項：129+126+2(−117)=21。',['minus_component','two_component','source_v'])
    if want(9):
        fig,axs=plt.subplots(1,2,figsize=(11.5,4.7));k=z['A_power_indices'];im=z['A_power_images'];sel=(k>=0)&(k<=8)
        for j in range(3):axs[0].plot(k[sel],im[sel,j],marker='o',color=C[j],label=['x','y','z'][j])
        axs[0].set(xlabel='作用次數 k',ylabel='標準座標分量',title='Aᵏv：2ᵏ 的部分逐漸放大');axs[0].legend(ncol=3)
        kn=z['A_normalized_power_indices'];norm=z['A_normalized_images']
        for j in range(3):
            axs[1].plot(kn,norm[:,j],color=C[j],label=['x','y','z'][j])
            axs[1].axhline(z['two_component'][j,0],color=C[j],ls='--',alpha=.6)
        axs[1].set(xlabel='作用次數 k',ylabel='Aᵏv / 2ᵏ 的分量',title='除以 2ᵏ 後，留下 E₂v');axs[1].legend(ncol=3)
        save(fig,9,'powers-and-normalization','反覆作用時的兩種倍率','左圖三個分量隨k成長；右圖除以2的k次方後，分別靠近9、−6、3。','Aᵏv=(−1)ᵏE₋₁v+2ᵏE₂v。右圖虛線是 E₂v=(9,−6,3)，其餘部分的倍率為(−1/2)ᵏ。',['A_power_indices','A_power_images','A_normalized_power_indices','A_normalized_images','two_component'])
    if want(10):
        fig,axs=plt.subplots(1,2,figsize=(11.5,4.6));k=z['A_normalized_power_indices'];x=z['A_minus_only_images']
        for j in range(3):axs[0].plot(k[:9],x[:9,j],'-o',color=C[j],label=['x','y','z'][j])
        axs[0].set(xlabel='k',ylabel='分量',title='輸入只在 E₋₁：每步翻轉一次');axs[0].legend(loc='upper center',bbox_to_anchor=(.5,-.16),ncol=3)
        unit=x/np.linalg.norm(x,axis=1,keepdims=True)
        for j in range(3):axs[1].plot(k[:9],unit[:9,j],'-o',color=C[j],label=['x','y','z'][j])
        axs[1].set(xlabel='k',ylabel='除以正的向量長度後',title='正規化長度後仍然交替');axs[1].legend(loc='upper center',bbox_to_anchor=(.5,-.16),ncol=3)
        save(fig,10,'negative-eigenvalue-orbit','負特徵值讓方向來回翻轉','左右兩圖都呈現奇數與偶數步交替，右圖將每個向量除以其正的長度。','當輸入位於 λ=−1 的特徵空間，每次作用都乘 −1；除以正的向量長度會保留這個符號交替。',['A_normalized_power_indices','A_minus_only_images'])
    if want(11):
        fig=plt.figure(figsize=(11.5,5));ax=fig.add_subplot(121,projection='3d')
        s,t=np.meshgrid(np.linspace(-1.6,1.6,6),np.linspace(-1.6,1.6,6))
        ax.plot_surface(s,t,np.zeros_like(s),color='#a3c8e4',alpha=.35)
        vector3(ax,z['defective_u'][:,0],'u：λ=−2',C[0],(-.3,.15,.12))
        vector3(ax,z['defective_z'][:,0],'z：λ=0',C[1],(.1,.1,.1))
        vector3(ax,z['defective_w'][:,0],'w',C[3],(.1,.1,.1))
        axes3(ax,2);ax.view_init(24,-55);ax.set_title('全部特徵向量都留在 z=0 平面')
        ax2=fig.add_subplot(122);table(ax2,[['−2','1','1'],['0','2','1']],'兩個特徵空間只提供兩個方向',
             cols=['特徵值','代數重數','幾何重數'])
        save(fig,11,'missing-third-direction','第二例缺少第三個特徵方向','左圖兩條特徵直線在z=0平面，w=(1,0,1)離開平面；右表幾何重數總和為2。','u 與 z 可以張成所有特徵向量所在的平面。要表示 w，基底還得加入平面外的向量，而這個新向量會帶來非對角項。',['defective_u','defective_z','defective_w'])
    if want(12):
        fig,ax=plt.subplots(figsize=(11.2,4.2))
        table(ax,np.column_stack([ex('defective_w')[:,0],ex('defective_Bw')[:,0],ex('defective_B2w')[:,0]]),
              'w → Bw → B²w',cols=['w','Bw = z','B²w = 0'],rows=['x','y','z'],fontsize=17)
        save(fig,12,'short-vector-chain','補進來的方向先走到零特徵空間','三欄分別為(1,0,1)、(1,1,0)、(0,0,0)。','w 第一次作用後走到 z；z 第二次作用後變成零。這條兩步鏈說明第三個方向與零特徵方向之間的耦合。',['defective_w','defective_Bw','defective_B2w'])
    if want(13):
        fig,axs=plt.subplots(1,2,figsize=(11.5,4.6))
        table(axs[0],ex('defective_Q'),'用 u、z、w 組成 Q',cols=['u','z','w'])
        table(axs[1],ex('defective_J'),'Q⁻¹BQ：第三座標送進第二座標')
        save(fig,13,'coupled-coordinate-matrix','基底補齊後留下的那個 1','左表是可逆基底矩陣Q；右表對角為−2、0、0，第二列第三欄為1。','新座標 (c₁,c₂,c₃) 經過 B 後變成 (−2c₁,c₃,0)。右上小區塊的 1 正好記錄 Bw=z。',['defective_Q','defective_J'])
    if want(14):
        fig,axs=plt.subplots(1,2,figsize=(11.5,4.6));k=z['B_power_indices']
        axs[0].step(k,z['B_power_ranks'],where='mid',color=C[0],linewidth=2)
        axs[0].scatter(k,z['B_power_ranks'],color=C[0])
        axs[0].set(xticks=k,yticks=[0,1,2,3],ylim=(-.2,3.4),xlabel='k',ylabel='rank(Bᵏ)',title='I → B → B²：3 → 2 → 1')
        for j in range(3):axs[1].plot(k,z['B_power_images'][:,j],'-o',color=C[j],label=['x','y','z'][j])
        axs[1].set(xlabel='k',ylabel='Bᵏv 的分量',title='兩步後只剩 λ=−2 的方向')
        axs[1].set_yscale('symlog',linthresh=2);axs[1].legend(ncol=3)
        save(fig,14,'defective-powers','兩步之後短鏈消失','左圖秩由3降為2再降為1，之後維持1；右圖x與y以交替符號放大，z在第一次後為0。','B 的零特徵值短鏈在兩步後消失。從 k=2 起，Bᵏ 只保留一個方向，倍率是 (−2)ᵏ。',['B_power_indices','B_power_ranks','B_power_images'])
    if want(15):
        fig,axs=plt.subplots(1,2,figsize=(11,4.4))
        p=z['source_P'];pi=z['source_P_inverse']
        table(axs[0],np.rint(pi@z['E_two']@p).astype(int),'投影 E₂ 的基底表示')
        table(axs[1],ex('reflection_in_eigenbasis'),'反射 2E₂−I 的基底表示')
        save(fig,15,'projection-and-reflection','投影和反射在適合的基底下','左表對角0、0、1；右表對角−1、−1、1。','投影保留 E₂ 的方向，消去 E₋₁ 的方向；2E₂−I 保留前者、翻轉後者。這個投影是沿另一個特徵空間做的斜投影。',['E_two','reflection_in_eigenbasis'])
    if want(16):
        fig,ax=plt.subplots(figsize=(11.4,6.2))
        rows=[]
        for c in r['fresh_cases']:
            n=z[c['matrix']].shape[0]
            eig='；'.join(f"{e['lambda']}：{e['geometric_multiplicity']}/{e['algebraic_multiplicity']}" for e in c['eigenspaces'])
            rows.append([c['id'].replace('fresh',''),str(n),eig,str(c['combined_rank']),'可對角化' if c['diagonalizable'] else '缺少特徵方向'])
        table(ax,rows,f"新例：seed {r['seed']} 的十二個算子",
              cols=['題號','維度','λ：幾何／代數重數','獨立特徵方向','判定'],fontsize=12)
        save(fig,16,'fresh-exact-operators','同時練習成功與失敗的換座標','十二列依序列出維度、各特徵值重數、獨立方向總數和對角化判定。','每題都保存生成基底與原矩陣。可以先從矩陣自行求特徵空間，再拿保存的座標路徑檢查輸出。',[c['matrix'] for c in r['fresh_cases']])
    if want(17):
        fig,axs=plt.subplots(1,2,figsize=(11.5,5))
        draw_graph(axs[0],z['web4_raw_H']);axs[0].set_title('Bryan–Leise 的四頁連結圖')
        table(axs[1],ex('web4_raw_H'),'Hᵢⱼ：從第 j 頁送到第 i 頁',
              rows=['收1','收2','收3','收4'],cols=['送1','送2','送3','送4'])
        save(fig,17,'four-page-link-matrix','把連結變成欄隨機矩陣','左圖顯示四頁的八條有向連結；右表每欄加總為1，第三欄的1全送到第一頁。','第1頁把分數平均分成三份，第3頁只有一個連結，因此把分數全部送到第1頁。來源為 Bryan–Leise 圖1與式(2)。',['web4_raw_H'])
    if want(18):
        fig,axs=plt.subplots(1,2,figsize=(11.5,4.7));xx=np.arange(4)
        for k,(name,label) in enumerate([('web4_raw','沿連結 α=1'),('web4_a85','加入跳轉 α=0.85')]):
            axs[0].bar(xx+(k-.5)*.34,z[name+'_stationary'][:,0],.34,color=C[k],label=label)
        axs[0].set(xticks=xx,xticklabels=['1','2','3','4'],xlabel='頁面',ylabel='穩定分數',title='排名相同，分數稍有改變');axs[0].legend()
        hist=z['web4_a85_dense_history']
        for i in range(4):axs[1].plot(np.arange(21),hist[:21,i],color=C[i],label=f'頁{i+1}')
        axs[1].set(xlabel='迭代次數',ylabel='分數',title='從四個 0.25 開始分配');axs[1].legend(ncol=2)
        save(fig,18,'page-scores-and-iteration','PageRank 是分配後不再改變的分數','左圖比較無跳轉與15%跳轉的四頁穩定分數；右圖為alpha0.85的前20步。','無跳轉時分數是 (12,4,9,6)/31；加入 15% 跳轉後，約為 (0.368,0.142,0.288,0.202)，仍由第1頁最高。',['web4_raw_stationary','web4_a85_stationary','web4_a85_dense_history'])
    if want(19):
        fig,axs=plt.subplots(1,2,figsize=(11.5,4.8))
        for c,name in zip(C,['web4_a50','web4_a85','web4_a95']):
            alpha=float(next(x['alpha_follow_links'] for x in r['pagerank'] if x['id']==name).split('/')[0])/float(next(x['alpha_follow_links'] for x in r['pagerank'] if x['id']==name).split('/')[1])
            axs[0].semilogy(np.arange(61),z[name+'_l1_error'],color=c,label=f'α={alpha:g}')
        axs[0].set(xlabel='迭代次數',ylabel='與穩定向量的 L¹ 距離',title='同一張四頁圖，三個 α');axs[0].legend()
        er=z['web4_a85_l1_error'];bd=z['web4_a85_residual_bound']
        axs[1].semilogy(np.arange(31),er[:31],color=C[0],label='實際誤差')
        axs[1].semilogy(np.arange(31),bd[:31],color=C[1],ls='--',label='殘差 ÷ (1−α)')
        axs[1].set(xlabel='迭代次數',ylabel='L¹ 距離',title='用可計算的殘差估計誤差');axs[1].legend()
        save(fig,19,'convergence-and-residual','跳轉強度與收斂誤差','左圖為alpha0.5、0.85、0.95的誤差曲線；右圖為alpha0.85的誤差及殘差界。','在機率向量上，兩個分布的距離每次最多縮成 α 倍。右圖用 ‖Gx−x‖₁/(1−α) 對照真實誤差；後期浮點曲線停在約10⁻¹⁵的尺度。',['web4_a50_l1_error','web4_a85_l1_error','web4_a95_l1_error','web4_a85_residual_bound'])
    if want(20):
        fig,axs=plt.subplots(1,2,figsize=(11.5,4.6))
        table(axs[0],ex('web4_dangling_H'),'刪掉第3頁唯一的對外連結',
              rows=['收1','收2','收3','收4'],cols=['送1','送2','送3','送4'])
        m=z['dangling_unrepaired_mass'];axs[1].plot(np.arange(len(m)),m,'-o',color=C[3],label='零欄直接相乘')
        axs[1].plot(np.arange(len(m)),z['web4_dangling_mass'][:len(m)],'-',color=C[0],label='補回零欄並加入跳轉')
        axs[1].set(xlabel='迭代次數',ylabel='所有頁面的分數總和',ylim=(-.03,1.08),title='零欄會讓分數流失');axs[1].legend()
        save(fig,20,'repair-a-dangling-column','沒有對外連結的頁面要把質量補回','左表第三欄全零；右圖未補零欄的總分下降，補回後維持在1附近。','這裡先把零欄換成均勻分布，再加入跳轉。第3頁原本收到的分數會在下一步重新分配給四頁。',['web4_dangling_H','dangling_unrepaired_mass','web4_dangling_mass'])
    if want(21):
        fig,axs=plt.subplots(1,2,figsize=(11.5,4.6))
        for name,col,label in [('two_pages_periodic',C[3],'α=1'),('two_pages_teleport',C[0],'α=0.85')]:
            h=z[name+'_dense_history'];axs[0].plot(np.arange(21),h[:21,0],'-o',color=col,ms=3,label=label)
        axs[0].axhline(.5,color='#667580',ls='--')
        axs[0].set(xlabel='迭代次數',ylabel='第1頁分數',title='兩頁互連：交替或逐漸穩定');axs[0].legend(loc='upper center',bbox_to_anchor=(.5,-.16),ncol=2)
        k=np.arange(61);axs[1].semilogy(k,z['two_pages_teleport_l1_error'],color=C[0],lw=3,label='保存的誤差')
        axs[1].semilogy(k,.85**k,color=C[1],ls='--',label='0.85ᵏ')
        axs[1].set(xlabel='迭代次數',ylabel='L¹ 誤差',title='這個例子剛好達到 αᵏ');axs[1].legend()
        save(fig,21,'periodic-two-page-walk','唯一的穩定向量與交替的迭代','左圖alpha1在0與1間交替，alpha0.85靠近0.5；右圖實際誤差與0.85的k次方重合。','未加入跳轉時，矩陣的特徵值是 1 與 −1。加入跳轉後第二個特徵值變成 −0.85，交替的幅度逐步縮小。',['two_pages_periodic_dense_history','two_pages_teleport_dense_history','two_pages_teleport_l1_error'])
    if want(22):
        fig,axs=plt.subplots(1,2,figsize=(11.5,4.7))
        table(axs[0],[['1','1','1'],['−17/40','2','1']],'正矩陣仍可能缺少特徵方向',
              cols=['特徵值','代數重數','幾何重數'])
        h=z['exercise16_dense_history']
        for j in range(3):axs[1].plot(np.arange(26),h[:26,j],color=C[j],label=f'頁{j+1}')
        axs[1].set(xlabel='迭代次數',ylabel='分數',title='依然靠近唯一的穩定分布');axs[1].legend()
        save(fig,22,'defective-but-convergent','缺少完整特徵基底仍可收斂','左表幾何重數總和2小於維度3，右圖三個分數收斂到1/3、40/171、74/171。','Bryan–Leise 練習16在15%跳轉下有一個重根 −17/40，其特徵空間只有一維；機率向量上的收縮仍讓迭代收斂。',['exercise16_spectrum_matrix','exercise16_dense_history','exercise16_stationary'])
    if want(23):
        fig,axs=plt.subplots(1,2,figsize=(11.5,4.4))
        table(axs[0],ex('source_P_inverse'),'解出 P⁻¹：標準座標轉成基底係數')
        table(axs[1],ex('defective_Q_inverse'),'解出 Q⁻¹：補齊基底後也能換座標')
        save(fig,23,'two-coordinate-inverses','兩個例子都可以做可逆換座標','左表是第一例的P逆，右表是第二例補入w後的Q逆。','P 的三欄都是特徵向量，Q 的第三欄是短鏈上的 w。兩者都可逆，作用後的新表示分別是對角 D 與帶耦合的 J。',['source_P_inverse','defective_Q_inverse'])
    if want(24):
        fig,axs=plt.subplots(1,2,figsize=(11.5,4.5))
        table(axs[0],ex('web_permutation'),'重編頁碼：新順序 3、1、4、2')
        vals=np.column_stack([z['web4_a85_stationary'][:,0],z['web_relabelled_stationary'][:,0]])
        table(axs[1],[[str(i+1),f'{vals[i,0]:.6f}',f'{vals[i,1]:.6f}'] for i in range(4)],
              '分數跟著同一個頁面搬家',cols=['儲存位置','原順序','新順序'])
        save(fig,24,'relabel-pages-by-similarity','重編頁碼也是換座標','左表是排列矩陣，右表比較原順序與3、1、4、2新順序中的分數。','頁碼重編後 G 變成 RGRᵀ，穩定向量變成 Rq。每個頁面的分數保持原值，只換了儲存位置。',['web_permutation','web4_a85_stationary','web_relabelled_stationary'])
    manifest.sort(key=lambda x:x['number'])
    (out/'manifest.json').write_text(json.dumps({'figures':manifest},ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'figures':len(manifest),'out':out.as_posix()},ensure_ascii=False))
    return manifest

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data',default='experiments/output/linear-operator-diagonalization-2016/main')
    p.add_argument('--out',default='assets/experiments/linear-operator-diagonalization-2016')
    p.add_argument('--only',default='')
    a=p.parse_args();make_figures(a.data,a.out,set(map(int,a.only.split(','))) if a.only else None)
