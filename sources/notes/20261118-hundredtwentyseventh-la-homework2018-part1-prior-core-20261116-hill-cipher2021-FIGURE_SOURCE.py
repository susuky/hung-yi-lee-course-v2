"""Readable Hill Cipher figures from the saved integer arrays."""
from pathlib import Path
from math import gcd
import argparse,io,json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from PIL import Image

font=next((p for p in [Path(r"C:\Windows\Fonts\msjh.ttc"),Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")] if p.exists()),None)
FONT=FontProperties(fname=str(font)) if font else FontProperties(family="DejaVu Sans")
plt.rcParams.update({"font.family":[FONT.get_name(),"DejaVu Sans"],"font.size":12,"axes.titlesize":15,"axes.labelsize":12,"mathtext.fontset":"stix","axes.unicode_minus":False,"figure.facecolor":"white","savefig.facecolor":"white"})
BLUE="#2867b2";ORANGE="#d77019";GREEN="#18765c";RED="#b83842";GRAY="#68788a"
ALPHABET="ABCDEFGHIJKLMNOPQRSTUVWXYZ_.,?!"
META=[
("alphabet","先把每個符號對上數字","A 到 Z 依序是 0 到 25；底線、句點、逗點、問號、驚嘆號接在後面。右側把同一組符號直接換成數字。","31 個符號的對照表與一段文字的編號。"),
("blocks","三個字母，直著放成一欄","THIS_IS_AN_APPLE. 的最後一組只有兩個字元，所以再補一個句點；每一欄就是一個加密單位。","同一段文字的字元矩陣與數字矩陣。"),
("encode","每一欄都乘上同一個 A","同一個 3×3 矩陣依次作用在六組文字上。右側每個結果都已取模 31，數字落在 0 到 30。","加密矩陣、明文矩陣與正確密文矩陣。"),
("one-block","把 PPL 這一組全部算開","第一列是 4×15＋9×15−2×11＝173，取模 31 得到 18。三列分別得到密文字元 S、L、P。","PPL 的逐項乘積、列和與模 31 餘數。"),
("modulo","負數也有 0 到 30 的餘數","每一列都滿足原數＝31×商＋餘數。例如 −50＝31×(−2)＋12，173＝31×5＋18。","正數與負數的整數商、餘數及重建值。"),
("source-correction","原頁的 13 會把哪一組文字帶偏","原投影片把第一列第五欄寫成 13。把這個數字代進解密，PPL 會變成 SLR；改回算出的 18 才回到原文。","正確與原頁密文，以及各自解出的明文數字。"),
("modular-inverse","A 與 B 相乘，餘數回到 I","用 det(A) 的模反元素乘上伴隨矩陣，得到 B。下方直接列出 A 的伴隨矩陣，以及 AB 取模後的單位矩陣。","A、模反矩陣 B、伴隨矩陣與 AB 模 31。"),
("euclid","從除法找到 200 的模反元素","反覆除出餘數，最後得到最大公因數 1。回代可得 200×(−11)＋31×71＝1，因此 −11 與 20 是同一個模 31 反元素。","Euclidean 除法表、Bézout 係數與模反元素。"),
("row-reduction","列消去同樣可以在模 31 裡做","把 A 與 I 接起來，列運算每一步都取模 31。圖中挑出六個狀態；左半邊變成 I 時，右半邊就是 B。","模 31 增廣矩陣列消去的六個中間狀態。"),
("decode","把密文乘回 B","密文每三個字元先放成一欄，再乘上 B 並取模。讀回時沿著欄往下走，便得到 THIS_IS_AN_APPLE..。","密文、解密矩陣與解回的明文矩陣。"),
("recover-key","三組獨立明文，足以還原 A","原例前九個字元提供三欄明文。先求這個 3×3 明文矩陣的模反矩陣，再從右側乘到密文矩陣，就得到 A。","已知明文、其模反矩陣、對應密文與還原的加密矩陣。"),
("sample-left","把目前 PDF 左側測資算到答案","上排是第一題的金鑰與解密；下排是第二題還原的金鑰與新密文的解答。輸出中的底線與末字保留原樣。","目前 PDF 左側範例的兩道作業結果。"),
("sample-right","右側測資用同一套步驟","第一題先用給定金鑰解密；第二題先由 SO_WE_FAK 與對應密文求出金鑰，再解開另一段密文。","影片與目前 PDF 共用的右側範例結果。"),
("extra-blocks","前三欄相依，就換一組獨立欄","第三欄是前兩欄的和，前三欄無法反轉。選第 1、2、4 欄後可還原 A；把其他欄代回檢查，餘數殘差全為零。","五欄已知資料、所選獨立欄、還原矩陣與全部欄的殘差。"),
("incomplete-knowledge","只知道兩個方向，第三個方向還有選擇","兩個不同的可逆金鑰，在已知的前兩個方向給出相同密文；換成第三個方向，輸出便分開了。","兩個符合相同已知資料的金鑰及新明文的不同結果。"),
("singular-key","實數可逆，模 31 可能失去一個方向","diag(31,1,1) 的實數行列式是 31；取模後第一欄全零。零向量與第一個單位向量都加密成零。","實數與模 31 矩陣，以及兩個明文碰到同一密文。"),
("padding","解密後，先把補齊的字留下","HELLO 補成 HELLOO；原文若本來就是 HELLOO，也會產生同一份密文。原長度另外已知時，才按長度取回前五字。","補字前後的長度、明文欄與密文欄。"),
("ordering","文字的轉置，會改變每一組裡的字","同一串數字，按列直接 reshape 與分組後轉置會形成不同的欄；乘上相同金鑰後，密文也隨之不同。","正確文字分組、錯誤分組及各自的密文。"),
("repeated-blocks","重複的三字區塊，會得到重複密文","CAT 每次都轉成相同的向量，因此四次乘上同一個 A，會得到四個相同密文欄。","四組 CAT 明文與相同的四組密文。"),
("linearity","先相加再加密，與先加密再相加對得上","所有結果都以模 31 比較。右側最後兩欄相同，直接呈現 A(u＋v)＝Au＋Av。","兩個明文向量、它們的和，以及加密後的加法關係。"),
("one-letter","改一個字元，變化留在那一組裡","原文只改一個位置；密文差落在對應的同一欄。把明文差乘上 A，得到與實際密文差完全相同的餘數矩陣。","更改前後明文、密文差與線性公式預測的差。"),
("determinant-sweep","改金鑰的一格，看看何時失去反矩陣","把 A₁₁ 依次換成 0 到 30。紅點的行列式餘數是零；這個範例恰好在 A₁₁＝16 時失去模反矩陣。","每個 A₁₁ 對應的行列式餘數，以及不可逆時的矩陣。"),
("inverse-map","每個非零餘數，都有一個配對","橫軸的數乘上縱軸的數，取模 31 都等於 1。配對通常不是實數倒數；例如 14 對上 20。","模 31 的三十組非零元素與反元素。"),
("original-notebook","回到官方 Notebook 的那組數字","IS_THAT_W 先排成三欄。官方給定金鑰與精確模反矩陣能互相抵消，乘回後逐字得到同一段明文。","官方 Notebook 的金鑰、模反矩陣、明文與密文。")
]

def fmt(v):
    if isinstance(v,str):return v
    if isinstance(v,(bool,np.bool_)):return "1" if v else "0"
    if isinstance(v,(int,np.integer)):return str(int(v))
    return f"{float(v):.5g}"

def grid(rows=1,cols=2):
    fig,axes=plt.subplots(rows,cols,figsize=(13,4.6 if rows==1 else 8.2 if rows==2 else 10.6),constrained_layout=True)
    return fig,np.atleast_1d(axes).ravel()

def table(ax,M,title,cols=None,rows=None,size=16,selected=None,highlight=None):
    ax.axis("off");ax.set_title(title,pad=12)
    M=np.asarray(M)
    if M.size==0:
        ax.text(.5,.5,"沒有已知欄",ha="center",va="center",fontsize=17);return None
    if M.ndim==1:M=M[:,None]
    t=ax.table(cellText=[[fmt(v) for v in row] for row in M],rowLabels=rows,colLabels=cols,cellLoc="center",bbox=[.04,.06,.92,.78])
    t.auto_set_font_size(False);t.set_fontsize(size)
    for (r,c),cell in t.get_celld().items():
        cell.set_edgecolor("#d7e0e8")
        cell.set_facecolor("#edf3f8" if (cols is not None and r==0) or c==-1 else "white")
        if selected is not None and c in selected:cell.set_facecolor("#e3f1ea")
        actual_r=r-(1 if cols is not None else 0)
        if highlight is not None and (actual_r,c)==tuple(highlight):
            cell.set_facecolor("#f8dfe1");cell.set_text_props(color=RED,weight="bold")
    return t

def chars(M):
    return np.array([[ALPHABET[int(v)%31] for v in row] for row in np.asarray(M)],dtype=object)

def note(ax,lines,title):
    ax.axis("off");ax.set_title(title,pad=12)
    ax.text(.05,.8,"\n\n".join(lines),va="top",fontsize=17,linespacing=1.5)

def clean(ax):
    ax.spines[["top","right"]].set_visible(False);ax.grid(alpha=.16);ax.set_axisbelow(True)

def render(index,data,title=None):
    a=data["arrays"];f=data["facts"]
    if index==1:
        fig,ax=grid()
        cells=[f"{c}\n{i}" for i,c in enumerate(f["alphabet"])]
        cells+=[""]*((-len(cells))%8)
        table(ax[0],np.array(cells,dtype=object).reshape(-1,8),"字元與編號",size=16)
        table(ax[1],np.array([list(f["text"]),[str(x) for x in a["text_values"]]],dtype=object),"這段文字",size=18)
    elif index==2:
        fig,ax=grid()
        table(ax[0],chars(a["blocks"]),"每欄一組字元",size=20)
        table(ax[1],a["blocks"],"對應數字",size=18)
    elif index==3:
        fig,ax=grid(1,3)
        table(ax[0],a["key"],"加密矩陣 A",size=18);table(ax[1],a["plain"],"明文 P",size=16);table(ax[2],a["cipher"],"C = AP mod 31",size=16)
    elif index==4:
        fig,ax=grid()
        table(ax[0],a["terms"],"逐項相乘",cols=[f"第 {j+1} 項" for j in range(a["terms"].shape[1])],size=18)
        table(ax[1],np.c_[a["sum"],a["residue"]],"每列相加，再取餘數",cols=["相加","mod "+str(f["modulus"])],size=20)
    elif index==5:
        fig,ax=grid(1,1)
        table(ax[0],np.c_[a["value"],a["quotient"],a["remainder"],a["reconstructed"]],"原數 = 模數 × 商 + 餘數",cols=["原數","商","餘數","重建原數"],size=16)
    elif index==6:
        fig,ax=grid(2,2)
        at=(f["row"],f["column"])
        table(ax[0],a["correct_cipher"],"算出的密文",highlight=at)
        table(ax[1],a["changed_cipher"],"更動後的密文",highlight=at)
        table(ax[2],chars(a["original_plain"]),"原本明文",size=19)
        table(ax[3],chars(a["changed_plain"]),"更動密文解出的文字",size=19,selected=[f["column"]])
    elif index==7:
        fig,ax=grid(2,2)
        table(ax[0],a["key"],"A");table(ax[2],a["adjugate"],"adj(A)")
        if f["invertible"]:
            table(ax[1],a["inverse"],"B = A⁻¹ mod "+str(f["modulus"]))
            table(ax[3],a["left_identity"],"AB mod "+str(f["modulus"]))
        else:
            note(ax[1],[f"det(A) = {int(a['determinant'][0])}",f"gcd(det(A), {f['modulus']}) = {int(a['gcd'][0])}"],"這個金鑰沒有模反矩陣")
            table(ax[3],a["key"]%f["modulus"],"A 的餘數")
    elif index==8:
        fig,ax=grid()
        table(ax[0],a["steps"],"反覆做整數除法",cols=["被除數","除數","商","餘數"],size=17)
        g,s,t=map(int,a["bezout"])
        lines=[f"{f['a']} × ({s}) + {f['modulus']} × ({t}) = {g}"]
        if f["invertible"]:lines += [f"反元素：{int(a['inverse'][0])}",f"乘積 {int(a['product'][0])} 的餘數是 1"]
        else:lines += ["最大公因數不是 1，因此沒有反元素"]
        note(ax[1],lines,"把最後的非零餘數回代")
    elif index==9:
        states=a["states"];chosen=np.unique(np.linspace(0,len(states)-1,min(6,len(states)),dtype=int))
        fig,ax=grid(2,3)
        for target,k in zip(ax,chosen):table(target,states[k],"[A | I]" if int(k)==0 else f["operations"][int(k)].replace("，取模 "+str(f["modulus"]),""),size=13)
        for target in ax[len(chosen):]:target.axis("off")
    elif index==10:
        fig,ax=grid(1,3)
        table(ax[0],a["cipher"],"密文 C",size=16);table(ax[1],a["inverse"],"解密矩陣 B",size=18);table(ax[2],a["plain"],"P = BC mod 31",size=16)
    elif index==11:
        fig,ax=grid(2,2)
        table(ax[0],a["selected_plain"],"選中的明文 P₀")
        table(ax[1],a["plain_inverse"],"P₀⁻¹ mod "+str(f["modulus"]))
        table(ax[2],a["selected_cipher"],"對應密文 C₀")
        table(ax[3],a["key"],"A = C₀P₀⁻¹")
    elif index in [12,13]:
        fig,ax=grid(2,2)
        table(ax[0],a["p1_key"],"第一題給定的金鑰")
        table(ax[1],chars(a["p1_plain"]),"第一題解出的字元",size=19)
        table(ax[2],a["p2_key"],"第二題還原的金鑰")
        table(ax[3],chars(a["p2_plain"]),"第二題的新密文解答",size=19)
    elif index==14:
        fig,ax=grid(2,2)
        table(ax[0],a["plain"],"明文欄：選第 1、2、4 欄",selected=a["selected"])
        table(ax[1],a["cipher"],"密文欄：選相同位置",selected=a["selected"])
        table(ax[2],a["key"],"還原的 A")
        table(ax[3],a["residual"],"AP − C 的模 31 殘差")
    elif index==15:
        fig,ax=grid(2,3)
        table(ax[0],a["plain"],"已知明文")
        table(ax[1],a["cipher"],"兩個金鑰的已知輸出")
        note(ax[2],[f"已知 {f['known_columns']} 個獨立欄",f"符合的線性映射：{f['all_linear_maps']}",f"其中可逆：{f['invertible_completions']}"],"還有幾種選擇")
        table(ax[3],a["key"],"金鑰 A")
        table(ax[4],a["another_key"],"另一個金鑰")
        table(ax[5],np.c_[a["new_cipher"],a["other_new_cipher"]],"新的第三個方向",cols=["A 的輸出","另一個輸出"])
    elif index==16:
        fig,ax=grid(1,3)
        table(ax[0],a["real_key"],"整數矩陣")
        table(ax[1],a["mod_key"],"取模 "+str(f["modulus"]))
        table(ax[2],np.c_[a["plain_zero"],a["plain_nonzero"],a["cipher_zero"],a["cipher_nonzero"]],"兩個明文，相同密文",cols=["0","e₁","A0","Ae₁"],size=16)
    elif index==17:
        fig,ax=grid(1,3)
        note(ax[0],[f"輸入：{f['text']}",f"補齊：{f['padded']}",f"原長度：{int(a['lengths'][0])}",f"補齊後：{int(a['lengths'][1])}"],"末字重複到一整組")
        table(ax[1],chars(a["plain"]),"補齊後的明文",size=20)
        table(ax[2],chars(a["cipher"]),"密文字元",size=20)
    elif index==18:
        fig,ax=grid(2,2)
        table(ax[0],a["correct_plain"],"分組後轉置")
        table(ax[1],a["wrong_plain"],"直接 reshape 成三列")
        table(ax[2],a["correct_cipher"],"正確分組的密文")
        table(ax[3],a["wrong_text_cipher"],"另一種分組的密文")
    elif index==19:
        fig,ax=grid()
        table(ax[0],chars(a["plain"]),"重複的明文欄",size=22)
        table(ax[1],chars(a["cipher"]),"重複的密文欄",size=22)
    elif index==20:
        fig,ax=grid()
        table(ax[0],np.c_[a["u"],a["v"],a["sum_plain"]],"先在明文做加法",cols=["u","v","u+v"],size=18)
        table(ax[1],np.c_[a["cipher_u"],a["cipher_v"],a["cipher_sum"],a["sum_ciphers"]],"兩種計算的最後兩欄相同",cols=["Au","Av","A(u+v)","Au+Av"],size=17)
    elif index==21:
        fig,ax=grid(2,2)
        table(ax[0],chars(a["plain"]),"原本明文",size=18)
        table(ax[1],chars(a["changed_plain"]),"只改一個字元",size=18)
        table(ax[2],a["cipher_difference"],"實際密文差（mod 31）")
        table(ax[3],a["predicted_difference"],"A × 明文差（mod 31）")
    elif index==22:
        fig,ax=grid()
        x=a["values"];y=a["determinants_mod"];q=int(f["modulus"])
        gcd_values=np.array([gcd(int(value),q) for value in y])
        ok=gcd_values==1
        ax[0].scatter(x[ok],y[ok],s=45,color=BLUE,label="可逆")
        ax[0].scatter(x[~ok],y[~ok],s=75,color=RED,label="不可逆")
        ax[0].set(xlabel=f"A 的第 {f['row']+1} 列第 {f['column']+1} 欄",ylabel="行列式的餘數",ylim=(-1,f["modulus"]),title="每個整數設定各算一次")
        ax[0].legend(loc="lower center",bbox_to_anchor=(.5,-.32),ncol=2);clean(ax[0])
        missing=np.flatnonzero(~ok)
        if len(missing):
            k=int(missing[0]);remainder=int(y[k]);common=int(gcd_values[k])
            label=f"與 {q} 不互質：此格設為 {int(x[k])}\n行列式餘數 {remainder}，gcd({remainder}, {q}) = {common}"
            table(ax[1],a["matrices"][k],label)
        else:note(ax[1],["這一格的所有餘數設定，都保留可逆性。"],"所有設定都可逆")
    elif index==23:
        fig,ax=grid()
        x=a["values"];y=a["inverses"];same=x==y
        ax[0].scatter(x,y,s=45,color=BLUE);ax[0].scatter(x[same],y[same],s=70,color=ORANGE)
        ax[0].set(xlabel="餘數 a",ylabel="a 的模反元素",title="相乘後的餘數是 1",xlim=(0,f["modulus"]),ylim=(0,f["modulus"]))
        clean(ax[0])
        selected=np.unique(np.linspace(0,len(x)-1,min(8,len(x)),dtype=int))
        table(ax[1],np.c_[x[selected],y[selected],a["products_mod"][selected]],"抽出幾組逐一相乘",cols=["a","反元素","乘積的餘數"],size=16)
    elif index==24:
        fig,ax=grid(2,2)
        table(ax[0],a["key"],"官方 Notebook 的金鑰")
        table(ax[1],a["inverse"],"精確模反矩陣")
        table(ax[2],a["plain"],"IS_THAT_W 的明文矩陣")
        table(ax[3],a["cipher"],"對應密文矩陣")
    else:raise ValueError(index)
    fig.suptitle(title or META[index-1][1],fontsize=20,fontproperties=FONT)
    return fig

def read_case(results,arrays,name):
    rec=results["cases"][name]
    return {"arrays":{k:arrays[v] for k,v in rec["arrays"].items()},"facts":rec["facts"]}

def build(data_dir="experiments/output/hill-cipher-homework-2021/main",out="assets/figures/hill-cipher-homework-2021"):
    folder=Path(data_dir);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    results=json.loads((folder/"results.json").read_text(encoding="utf-8"))
    arrays=np.load(folder/"arrays.npz")
    manifest=[]
    for i,(slug,title,caption,alt) in enumerate(META,1):
        name=f"{i:02d}-{slug}";record=results["cases"][name]
        fig=render(i,read_case(results,arrays,name))
        buf=io.BytesIO();fig.savefig(buf,format="png",dpi=150,bbox_inches="tight");plt.close(fig);buf.seek(0)
        im=Image.open(buf).convert("RGB");path=out/(name+".webp");im.save(path,format="WEBP",quality=92,method=6)
        manifest.append({"index":i,"id":slug,"path":path.as_posix(),"title":title,"caption":caption,"alt":alt,"width":im.width,"height":im.height,"case":name,"array_keys":list(record["arrays"].values())})
    (out/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"figures":len(manifest),"manifest":str(out/"manifest.json")},ensure_ascii=False),flush=True)
    return manifest

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--data",default="experiments/output/hill-cipher-homework-2021/main");ap.add_argument("--out",default="assets/figures/hill-cipher-homework-2021");args=ap.parse_args();build(args.data,args.out)
