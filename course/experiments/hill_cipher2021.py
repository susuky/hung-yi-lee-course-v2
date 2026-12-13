"""Hill Cipher: exact integer arithmetic, source examples, and editable experiments."""
from pathlib import Path
from itertools import combinations
from math import gcd,prod
import argparse,json
import numpy as np
import sympy as sp

ALPHABET="ABCDEFGHIJKLMNOPQRSTUVWXYZ_.,?!"
SOURCE_KEY=np.array([[4,9,-2],[3,5,7],[1,-6,11]],dtype=np.int64)
SOURCE_TEXT="THIS_IS_AN_APPLE."
SAMPLES={
 "left":{"cipher":"IVXOVNEU_NG.THK","key":"18 11 22 26 0 3 16 15 16","known_cipher":"Z.XIAHKLM","known_plain":"EXCEPT_I_","target":"GTKWUVQVV"},
 "right":{"cipher":"XB?WOCEG.?.KTYC","key":"6 30 19 11 7 6 27 2 3","known_cipher":"HZMM.PYBY","known_plain":"SO_WE_FAK","target":"BQJVE.,G,"}
}

def integer_matrix(key):
    M=sp.Matrix(key)
    if any(v.is_integer is not True for v in M):
        raise ValueError("矩陣元素請使用整數。")
    return M

def residue(matrix,modulus=31):
    M=integer_matrix(matrix)
    return np.array(M.applyfunc(lambda v:int(v)%modulus).tolist(),dtype=np.int64)

def text_matrix(text,n=3,alphabet=ALPHABET,pad_last=False):
    if n<1 or len(set(alphabet))!=len(alphabet):
        raise ValueError("分組長度要大於零，字母集各符號只出現一次。")
    missing=[c for c in text if c not in alphabet]
    if missing:raise ValueError("字母集沒有："+repr(missing[0]))
    padded=text
    if len(text)%n:
        if not pad_last:raise ValueError("文字長度需要是分組長度的倍數。")
        padded+=text[-1]*((-len(text))%n)
    values=np.array([alphabet.index(c) for c in padded],dtype=np.int64)
    return values.reshape(-1,n).T,padded

def matrix_text(matrix,alphabet=ALPHABET):
    return "".join(alphabet[int(v)%len(alphabet)] for v in np.asarray(matrix).T.ravel())

def modular_inverse(key,modulus=31):
    K=integer_matrix(key)
    if K.rows!=K.cols:raise ValueError("反矩陣需要方陣。")
    determinant=int(K.det())
    if gcd(determinant,modulus)!=1:
        raise ValueError(f"det={determinant} 與 {modulus} 不互質，沒有模反矩陣。")
    factor=pow(determinant,-1,modulus)
    return residue(factor*K.adjugate(),modulus)

def encrypt(text,key=SOURCE_KEY,alphabet=ALPHABET):
    K=integer_matrix(key)
    if K.rows!=K.cols:raise ValueError("加密金鑰需要方陣。")
    P,padded=text_matrix(text,K.rows,alphabet,pad_last=True)
    C=residue(K*sp.Matrix(P),len(alphabet))
    return matrix_text(C,alphabet),P,C,padded

def decrypt(cipher,key=SOURCE_KEY,alphabet=ALPHABET,original_length=None):
    n=integer_matrix(key).rows
    C,_=text_matrix(cipher,n,alphabet,pad_last=False)
    P=residue(sp.Matrix(modular_inverse(key,len(alphabet)))*sp.Matrix(C),len(alphabet))
    decoded=matrix_text(P,alphabet)
    if original_length is not None:decoded=decoded[:original_length]
    return decoded,P

def recover_key(cipher,plain,n=3,alphabet=ALPHABET):
    P,_=text_matrix(plain,n,alphabet,pad_last=False)
    C,_=text_matrix(cipher,n,alphabet,pad_last=False)
    if P.shape!=C.shape:raise ValueError("明文與密文必須有相同組數。")
    q=len(alphabet)
    chosen=None
    for columns in combinations(range(P.shape[1]),n):
        candidate=P[:,columns]
        if gcd(int(sp.Matrix(candidate).det()),q)==1:
            chosen=columns
            break
    if chosen is None:raise ValueError("這些明文欄沒有可逆的 n×n 子矩陣。")
    K=residue(sp.Matrix(C[:,chosen])*sp.Matrix(modular_inverse(P[:,chosen],q)),q)
    if np.any(residue(sp.Matrix(K)*sp.Matrix(P)-sp.Matrix(C),q)):
        raise ValueError("明文與密文的其他組和求出的金鑰不一致。")
    return K,np.array(chosen,dtype=np.int64)

def decode(cipher,key):
    """Official p1 signature: two strings in, plaintext string out."""
    K=np.array([int(v) for v in key.split()],dtype=np.int64).reshape(3,3)
    return decrypt(cipher,K)[0]

def get_key(cipher,plain):
    """Official p2 signature: return the key in row-major order."""
    K,_=recover_key(cipher,plain)
    return " ".join(str(int(v)) for v in K.ravel())

def field_rref(matrix,modulus=31):
    if not sp.isprime(modulus):raise ValueError("這個列消去實驗使用質數模數。")
    M=residue(matrix,modulus);r=0;pivots=[]
    for c in range(M.shape[1]):
        possible=[i for i in range(r,M.shape[0]) if M[i,c]!=0]
        if not possible:continue
        i=possible[0]
        M[[r,i]]=M[[i,r]]
        M[r]=(M[r]*pow(int(M[r,c]),-1,modulus))%modulus
        for i in range(M.shape[0]):
            if i!=r:M[i]=(M[i]-int(M[i,c])*M[r])%modulus
        pivots.append(c);r+=1
        if r==M.shape[0]:break
    return M,np.array(pivots,dtype=np.int64)

def gauss_inverse(key=SOURCE_KEY,modulus=31):
    if not sp.isprime(modulus):raise ValueError("這個列消去實驗使用質數模數。")
    K=residue(key,modulus);n=len(K)
    if K.shape!=(n,n):raise ValueError("反矩陣需要方陣。")
    T=np.concatenate([K,np.eye(n,dtype=np.int64)],axis=1)
    states=[T.copy()];operations=["開始：左邊金鑰，右邊單位矩陣"]
    for c in range(n):
        possible=[r for r in range(c,n) if T[r,c]!=0]
        if not possible:return np.stack(states),operations,False
        r=possible[0]
        if r!=c:
            T[[r,c]]=T[[c,r]];states.append(T.copy());operations.append(f"R{r+1} 與 R{c+1} 交換")
        factor=pow(int(T[c,c]),-1,modulus)
        T[c]=(T[c]*factor)%modulus
        states.append(T.copy());operations.append(f"R{c+1} 乘 {factor}，取模 {modulus}")
        for r in range(n):
            if r==c:continue
            factor=int(T[r,c])
            if factor:
                T[r]=(T[r]-factor*T[c])%modulus
                states.append(T.copy());operations.append(f"R{r+1} 減 {factor} R{c+1}，取模 {modulus}")
    return np.stack(states),operations,True

def extended_euclid(a=200,modulus=31):
    old_r,r=int(a),int(modulus);old_s,s=1,0;old_t,t=0,1;rows=[]
    while r:
        quotient=old_r//r
        rows.append([old_r,r,quotient,old_r-quotient*r])
        old_r,r=r,old_r-quotient*r
        old_s,s=s,old_s-quotient*s
        old_t,t=t,old_t-quotient*t
    if old_r<0:old_r,old_s,old_t=-old_r,-old_s,-old_t
    return np.array(rows,dtype=np.int64).reshape(-1,4),np.array([old_r,old_s,old_t],dtype=np.int64)

def packet(arrays,**facts):
    return {"arrays":{k:np.asarray(v) for k,v in arrays.items()},"facts":facts}

def alphabet_case(text="A_Z,.?!",alphabet=ALPHABET):
    return packet({"alphabet_values":np.arange(len(alphabet)),"text_values":[alphabet.index(c) for c in text]},text=text,alphabet=alphabet)

def layout_case(text=SOURCE_TEXT,n=3,alphabet=ALPHABET):
    P,padded=text_matrix(text,n,alphabet,True)
    return packet({"values":P.T.ravel(),"blocks":P,"row_reshape":P.T},text=text,padded=padded,blocks=[padded[i:i+n] for i in range(0,len(padded),n)],n=n)

def encode_case(text=SOURCE_TEXT,key=SOURCE_KEY,alphabet=ALPHABET):
    cipher,P,C,padded=encrypt(text,key,alphabet)
    raw=np.array((integer_matrix(key)*sp.Matrix(P)).tolist(),dtype=np.int64)
    return packet({"key":np.array(integer_matrix(key).tolist(),dtype=np.int64),"plain":P,"raw":raw,"quotient":raw//len(alphabet),"cipher":C},text=text,padded=padded,cipher_text=cipher,modulus=len(alphabet))

def dot_case(text=SOURCE_TEXT,key=SOURCE_KEY,block=4,alphabet=ALPHABET):
    base=encode_case(text,key,alphabet);a=base["arrays"];p=a["plain"][:,block]
    terms=a["key"]*p[None,:]
    return packet({"key":a["key"],"plain_column":p,"terms":terms,"sum":terms.sum(axis=1),"residue":terms.sum(axis=1)%len(alphabet)},block=block,plain_block=base["facts"]["padded"][block*len(p):(block+1)*len(p)],modulus=len(alphabet))

def modulo_case(values=(-143,-50,-1,0,35,173,200),modulus=31):
    x=np.array(values,dtype=np.int64)
    return packet({"value":x,"quotient":x//modulus,"remainder":x%modulus,"reconstructed":modulus*(x//modulus)+x%modulus},modulus=modulus)

def source_correction_case(delta=-5,row=0,column=4):
    base=encode_case();a=base["arrays"];wrong=a["cipher"].copy();wrong[row,column]=(wrong[row,column]+delta)%31
    B=modular_inverse(SOURCE_KEY)
    decoded=residue(sp.Matrix(B)*sp.Matrix(wrong))
    return packet({"correct_cipher":a["cipher"],"changed_cipher":wrong,"inverse":B,"original_plain":a["plain"],"changed_plain":decoded,"difference":(decoded-a["plain"])%31},delta=delta,row=row,column=column,correct_text=base["facts"]["padded"],changed_text=matrix_text(decoded),source_printed_value=13)

def inverse_case(key=SOURCE_KEY,modulus=31):
    K=integer_matrix(key);det=int(K.det());adj=np.array(K.adjugate().tolist(),dtype=np.int64)
    arrays={"key":np.array(K.tolist(),dtype=np.int64),"adjugate":adj,"determinant":[det],"determinant_mod":[det%modulus],"gcd":[gcd(det,modulus)]}
    if gcd(det,modulus)==1:
        B=modular_inverse(K,modulus)
        arrays.update(inverse=B,left_identity=residue(K*sp.Matrix(B),modulus),right_identity=residue(sp.Matrix(B)*K,modulus),scalar_inverse=[pow(det,-1,modulus)])
    return packet(arrays,modulus=modulus,invertible=gcd(det,modulus)==1)

def euclid_case(a=200,modulus=31):
    steps,bezout=extended_euclid(a,modulus);g,s,t=map(int,bezout)
    arrays={"steps":steps,"bezout":bezout,"identity":[a*s+modulus*t]}
    if g==1:arrays.update(inverse=[s%modulus],product=[a*(s%modulus)],product_mod=[a*(s%modulus)%modulus])
    return packet(arrays,a=a,modulus=modulus,invertible=g==1)

def gauss_case(key=SOURCE_KEY,modulus=31):
    states,operations,ok=gauss_inverse(key,modulus)
    return packet({"states":states,"key_mod":residue(key,modulus),"last":states[-1]},operations=operations,invertible=ok,modulus=modulus)

def decrypt_case(cipher="!YDLXM.?RHOMSLPT_P",key=SOURCE_KEY,alphabet=ALPHABET,original_length=None):
    Ptext,P=decrypt(cipher,key,alphabet,original_length)
    C,_=text_matrix(cipher,integer_matrix(key).rows,alphabet)
    B=modular_inverse(key,len(alphabet))
    return packet({"cipher":C,"inverse":B,"raw":B@C,"plain":P},cipher_text=cipher,plain_text=Ptext,original_length=original_length,modulus=len(alphabet))

def recovery_case(plain="THIS_IS_A",cipher="!YDLXM.?R",n=3,alphabet=ALPHABET):
    P,_=text_matrix(plain,n,alphabet);C,_=text_matrix(cipher,n,alphabet);K,indices=recover_key(cipher,plain,n,alphabet)
    Ps=P[:,indices];Cs=C[:,indices];q=len(alphabet)
    return packet({"plain":P,"cipher":C,"selected":indices,"selected_plain":Ps,"selected_cipher":Cs,"plain_inverse":modular_inverse(Ps,q),"key":K,"residual":(K@P-C)%q,"determinant":[int(sp.Matrix(Ps).det())]},plain_text=plain,cipher_text=cipher,modulus=q)

def sample_case(which="left"):
    s=SAMPLES[which];K=np.array([int(x) for x in s["key"].split()],dtype=np.int64).reshape(3,3)
    p1,P1=decrypt(s["cipher"],K);K2,selected=recover_key(s["known_cipher"],s["known_plain"]);p2,P2=decrypt(s["target"],K2)
    C1,_=text_matrix(s["cipher"]);Pk,_=text_matrix(s["known_plain"]);Ck,_=text_matrix(s["known_cipher"]);C2,_=text_matrix(s["target"])
    return packet({"p1_key":K,"p1_inverse":modular_inverse(K),"p1_cipher":C1,"p1_plain":P1,"known_plain":Pk,"known_cipher":Ck,"known_plain_inverse":modular_inverse(Pk),"p2_key":K2,"p2_inverse":modular_inverse(K2),"p2_cipher":C2,"p2_plain":P2,"selected":selected},which=which,input=s,p1_plain=p1,p2_key=" ".join(map(str,K2.ravel())),p2_plain=p2)

def wide_recovery_case(key=SOURCE_KEY,extra_error=0):
    P=np.array([[1,0,1,0,1],[0,1,1,0,0],[0,0,0,1,0]],dtype=np.int64)
    C=residue(integer_matrix(key)*sp.Matrix(P));C[0,-1]=(C[0,-1]+extra_error)%31
    selected=np.array([0,1,3]);K=residue(sp.Matrix(C[:,selected])*sp.Matrix(modular_inverse(P[:,selected])))
    r=(K@P-C)%31
    return packet({"plain":P,"cipher":C,"selected":selected,"first_three":P[:,:3],"first_three_det":[int(sp.Matrix(P[:,:3]).det())],"selected_plain":P[:,selected],"selected_inverse":modular_inverse(P[:,selected]),"key":K,"residual":r},consistent=not bool(np.any(r)),extra_error=extra_error)

def partial_known_case(known_columns=2,key=SOURCE_KEY,modulus=31):
    K=residue(key,modulus);n=len(K)
    if not 0<=known_columns<=n:raise ValueError("已知欄數從0到矩陣維度。")
    P=np.eye(n,dtype=np.int64)[:,:known_columns];other=K.copy()
    if known_columns<n:other[:,-1]=(other[:,-1]+other[:,0])%modulus
    test=np.eye(n,dtype=np.int64)[:,-1:]
    total=modulus**(n*(n-known_columns))
    count=prod(modulus**n-modulus**j for j in range(known_columns,n))
    return packet({"plain":P,"cipher":K@P%modulus,"key":K,"another_key":other,"other_known_cipher":other@P%modulus,"new_plain":test,"new_cipher":K@test%modulus,"other_new_cipher":other@test%modulus,"key_determinants":[int(sp.Matrix(K).det())%modulus,int(sp.Matrix(other).det())%modulus]},known_columns=known_columns,all_linear_maps=str(total),invertible_completions=str(count),ambiguous=known_columns<n,modulus=modulus)

def singular_case(modulus=31,n=3):
    K=np.eye(n,dtype=np.int64);K[0,0]=modulus;z=np.zeros((n,1),dtype=np.int64);e=z.copy();e[0,0]=1
    return packet({"real_key":K,"mod_key":K%modulus,"plain_zero":z,"plain_nonzero":e,"cipher_zero":K@z%modulus,"cipher_nonzero":K@e%modulus,"real_determinant":[int(sp.Matrix(K).det())]},modulus=modulus)

def padding_case(text="HELLO",n=3):
    P,padded=text_matrix(text,n,ALPHABET,True);Q,_=text_matrix(padded,n,ALPHABET,True)
    K=SOURCE_KEY if n==3 else np.eye(n,dtype=np.int64)
    C=residue(integer_matrix(K)*sp.Matrix(P))
    return packet({"plain":P,"already_padded_plain":Q,"cipher":C,"lengths":[len(text),len(padded)]},text=text,padded=padded,cipher_text=matrix_text(C),decoded_preserving_padding=matrix_text(P),decoded_with_length=matrix_text(P)[:len(text)],n=n)

def wrong_layout_case(text="ABCDEFGHI",key=SOURCE_KEY):
    P,padded=text_matrix(text,3,ALPHABET,True);v=P.T.ravel();wrong=v.reshape(3,-1)
    K=np.array(key,dtype=np.int64)
    return packet({"values":v,"correct_plain":P,"wrong_plain":wrong,"key":K,"transposed_key":K.T,"correct_cipher":K@P%31,"wrong_text_cipher":K@wrong%31,"wrong_key_cipher":K.T@P%31},text=text,padded=padded,correct_roundtrip=matrix_text(P),wrong_flatten="".join(ALPHABET[int(v)] for v in P.ravel()))

def repeat_case(block="CAT",copies=4,key=SOURCE_KEY):
    text=block*copies;cipher,P,C,padded=encrypt(text,key)
    return packet({"plain":P,"cipher":C},block=block,copies=copies,text=text,cipher_text=cipher,padded=padded)

def linearity_case(u=(2,5,7),v=(3,1,4),key=SOURCE_KEY,modulus=31):
    K=residue(key,modulus);u=np.asarray(u,dtype=np.int64).reshape(-1,1);v=np.asarray(v,dtype=np.int64).reshape(-1,1)
    return packet({"key":K,"u":u,"v":v,"sum_plain":(u+v)%modulus,"cipher_u":K@u%modulus,"cipher_v":K@v%modulus,"cipher_sum":K@(u+v)%modulus,"sum_ciphers":((K@u)%modulus+(K@v)%modulus)%modulus},modulus=modulus)

def perturb_case(text=SOURCE_TEXT,position=7,delta=1,key=SOURCE_KEY):
    _,P,C,padded=encrypt(text,key);changed=P.copy();n=integer_matrix(key).rows;r=position%n;c=position//n
    changed[r,c]=(changed[r,c]+delta)%31;C2=residue(integer_matrix(key)*sp.Matrix(changed))
    return packet({"plain":P,"changed_plain":changed,"plain_difference":(changed-P)%31,"cipher":C,"changed_cipher":C2,"cipher_difference":(C2-C)%31,"predicted_difference":residue(integer_matrix(key)*sp.Matrix(changed-P))},position=position,delta=delta,original=padded,changed=matrix_text(changed))

def determinant_sweep_case(key=SOURCE_KEY,row=0,column=0,modulus=31):
    K=np.array(key,dtype=np.int64);matrices=[];dets=[]
    for value in range(modulus):
        M=K.copy();M[row,column]=value;matrices.append(M);dets.append(int(sp.Matrix(M).det()))
    dets=np.array(dets,dtype=np.int64)
    return packet({"values":np.arange(modulus),"matrices":np.array(matrices),"determinants":dets,"determinants_mod":dets%modulus,"invertible":[gcd(int(v),modulus)==1 for v in dets]},row=row,column=column,modulus=modulus)

def inverse_map_case(modulus=31):
    units=[a for a in range(1,modulus) if gcd(a,modulus)==1];inverses=[pow(a,-1,modulus) for a in units]
    return packet({"values":units,"inverses":inverses,"products":np.array(units)*np.array(inverses),"products_mod":np.array(units)*np.array(inverses)%modulus},modulus=modulus)

def notebook_source_case():
    data=encode_case("IS_THAT_W",[[25,8,25],[9,9,16],[28,21,18]])
    a=data["arrays"];a["inverse"]=modular_inverse(a["key"]);a["decoded"]=a["inverse"]@a["cipher"]%31
    return data

MAIN_SPECS=[
 ("01-alphabet","alphabet_case",{}),("02-blocks","layout_case",{}),
 ("03-encode","encode_case",{}),("04-one-block","dot_case",{}),
 ("05-modulo","modulo_case",{}),("06-source-correction","source_correction_case",{}),
 ("07-modular-inverse","inverse_case",{}),("08-euclid","euclid_case",{}),
 ("09-row-reduction","gauss_case",{}),("10-decode","decrypt_case",{}),
 ("11-recover-key","recovery_case",{}),("12-sample-left","sample_case",{"which":"left"}),
 ("13-sample-right","sample_case",{"which":"right"}),("14-extra-blocks","wide_recovery_case",{}),
 ("15-incomplete-knowledge","partial_known_case",{}),("16-singular-key","singular_case",{}),
 ("17-padding","padding_case",{}),("18-ordering","wrong_layout_case",{}),
 ("19-repeated-blocks","repeat_case",{}),("20-linearity","linearity_case",{}),
 ("21-one-letter","perturb_case",{}),("22-determinant-sweep","determinant_sweep_case",{}),
 ("23-inverse-map","inverse_map_case",{}),("24-original-notebook","notebook_source_case",{})
]

def save_packets(out,specs,seed=62):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    arrays={};records={}
    for name,func,params in specs:
        data=globals()[func](**params);links={}
        for key,value in data["arrays"].items():
            full=name+"__"+key;arrays[full]=np.asarray(value);links[key]=full
        records[name]={"function":func,"parameters":params,"arrays":links,"facts":data["facts"]}
    np.savez(out/"arrays.npz",**arrays)
    report={"status":"complete","seed":seed,"modulus":31,"alphabet":ALPHABET,"cases":records,"array_count":len(arrays),"stored_values":sum(a.size for a in arrays.values())}
    (out/"results.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    return report

def build(out,seed=62):
    specs=list(MAIN_SPECS);rng=np.random.default_rng(seed)
    for i in range(10):
        while True:
            K=rng.integers(0,31,size=(3,3))
            if int(sp.Matrix(K).det())%31:break
        text="".join(ALPHABET[int(x)] for x in rng.integers(0,31,size=9+i))
        specs.append((f"fresh-{i+1:02d}","encode_case",{"text":text,"key":K.tolist()}))
    report=save_packets(out,specs,seed)
    print(json.dumps({"status":"complete","out":str(out),"cases":len(specs),"arrays":report["array_count"],"values":report["stored_values"]},ensure_ascii=False),flush=True)
    return report

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--out",default="experiments/output/hill-cipher-homework-2021/main");ap.add_argument("--seed",type=int,default=62);args=ap.parse_args();build(args.out,args.seed)
