"""把推論、ROME 與 MEND 的小例子算完。執行：python experiments/inference_and_editing_examples.py"""
from fractions import Fraction as F
from pathlib import Path
import json
import math

def transpose(a):
    return [list(x) for x in zip(*a)]

def matmul(a, b):
    return [[sum(x*y for x, y in zip(row, col)) for col in zip(*b)] for row in a]

def matvec(a, x):
    return [sum(v*w for v, w in zip(row, x)) for row in a]

def add(a, b):
    return [[x+y for x, y in zip(ar, br)] for ar, br in zip(a, b)]

def subtract(a, b):
    return [[x-y for x, y in zip(ar, br)] for ar, br in zip(a, b)]

def outer(a, b):
    return [[x*y for y in b] for x in a]

def squared_norm(a):
    return sum(x*x for row in a for x in row)

def numeric(x):
    if isinstance(x, F):
        return float(x)
    if isinstance(x, dict):
        return {k:numeric(v) for k,v in x.items()}
    if isinstance(x, (list, tuple)):
        return [numeric(v) for v in x]
    return x

def capacity_examples():
    full = 2*1*32*32768*8*128*2
    mixed = 2*1*2*8*128*(16*32768 + 16*4096)
    assert full / 2**30 == 4
    assert mixed / 2**30 == 2.25
    mha = 2*32*8192*16*128*2
    latent = 32*8192*512*2
    latent_position = 32*8192*(512+64)*2
    assert mha / 2**30 == 2
    assert latent / 2**20 == 256
    assert latent_position / 2**20 == 288
    return {"all_global_gib":full/2**30, "half_local_gib":mixed/2**30,
            "mla_reference_mha_gib":mha/2**30, "joint_latent_mib":latent/2**20,
            "latent_plus_position_mib":latent_position/2**20,
            "lecture_46_layers_32_kv_kib":46*32*128*2*2/1024,
            "lecture_46_layers_16_kv_kib":46*16*128*2*2/1024}

def mla_examples():
    wk = [[F(2)], [F(1)]]
    q = [F(3), F(4)]
    cs = [[F(1)], [F(2)]]
    transformed_q = matvec(transpose(wk), q)
    direct = [sum(x*y for x,y in zip(q,matvec(wk,c))) for c in cs]
    absorbed = [sum(x*y for x,y in zip(transformed_q,c)) for c in cs]
    assert direct == absorbed == [10,20]
    wv = [[F(1)], [F(-1)]]
    alpha = [F(1,4), F(3,4)]
    expanded = [matvec(wv,c) for c in cs]
    first_expand = [sum(alpha[i]*expanded[i][j] for i in range(2)) for j in range(2)]
    weighted_c = [sum(alpha[i]*cs[i][0] for i in range(2))]
    last_expand = matvec(wv, weighted_c)
    assert first_expand == last_expand == [F(7,4), F(-7,4)]
    relu_first = F(1,2)*max(1,0) + F(1,2)*max(-1,0)
    relu_last = max(F(1,2)*1 + F(1,2)*(-1),0)
    assert relu_first == F(1,2) and relu_last == 0
    return {"query_scores":direct, "absorbed_scores":absorbed,
            "value_expand_first":first_expand, "value_expand_last":last_expand,
            "relu_before_average":relu_first, "relu_after_average":relu_last}

def rome_examples():
    identity = [[F(1),F(0)], [F(0),F(1)]]
    k = [F(1), F(1)]
    target = [F(2),F(1)]
    r = [a-b for a,b in zip(target,matvec(identity,k))]
    z = [F(1,4), F(1)]
    denom = sum(a*b for a,b in zip(z,k))
    delta = [[v/denom for v in row] for row in outer(r,z)]
    updated = add(identity, delta)
    assert delta == [[F(1,5),F(4,5)], [0,0]]
    assert matvec(updated,k) == target
    old_keys = [[F(2),F(0)], [F(0),F(1)]]
    weighted_cost = squared_norm(matmul(delta,old_keys))
    equal_update = [[F(1,2),F(1,2)], [0,0]]
    equal_cost = squared_norm(matmul(equal_update,old_keys))
    assert weighted_cost == F(4,5) and equal_cost == F(5,4)
    # 所有這些改動仍滿足 ΔW k = r；檢查哪一組保留代價最小。
    for t in [F(-1),F(-1,2),F(0),F(1,2),F(1)]:
        for s in [F(-1),F(0),F(1)]:
            perturbed = [[F(1,5)+t,F(4,5)-t], [s,-s]]
            assert matvec(perturbed,k) == r
            cost = squared_norm(matmul(perturbed,old_keys))
            assert cost == F(4,5)+5*t*t+5*s*s
    # 舊最小平方誤差非零的例子：正常方程讓交叉項消失。
    keys = [[F(1),F(0),F(1)], [F(0),F(1),F(1)]]
    values = [[F(1),F(0),F(2)], [F(0),F(1),F(2)]]
    original = [[F(4,3),F(1,3)], [F(1,3),F(4,3)]]
    residual = subtract(matmul(original,keys),values)
    assert matmul(residual,transpose(keys)) == [[0,0],[0,0]]
    base_loss = squared_norm(residual)
    new_loss = squared_norm(subtract(matmul(add(original,delta),keys),values))
    change_loss = squared_norm(matmul(delta,keys))
    assert new_loss == base_loss+change_loss
    return {"weighted_delta":delta, "updated_target":matvec(updated,k),
            "weighted_preservation_cost":weighted_cost,
            "equal_split_preservation_cost":equal_cost,
            "least_squares_old_loss":base_loss,
            "least_squares_new_loss":new_loss,
            "change_only_loss":change_loss}

def mend_examples():
    w = [[1.0,0.0],[0.0,1.0]]
    x = [2.0,-1.0]
    target = [-1.0,-5.0]
    delta = [a-b for a,b in zip(matvec(w,x),target)]
    gradient = outer(delta,x)
    def loss(weights):
        return 0.5*sum((a-b)**2 for a,b in zip(matvec(weights,x),target))
    eps=1e-6
    finite=[]
    for i in range(2):
        row=[]
        for j in range(2):
            plus=[r[:] for r in w]
            minus=[r[:] for r in w]
            plus[i][j]+=eps
            minus[i][j]-=eps
            row.append((loss(plus)-loss(minus))/(2*eps))
        finite.append(row)
    error=max(abs(a-b) for ar,br in zip(gradient,finite) for a,b in zip(ar,br))
    assert error < 1e-8
    batch = add(outer([1,0],[1,0]), outer([0,1],[0,1]))
    determinant=batch[0][0]*batch[1][1]-batch[0][1]*batch[1][0]
    assert batch==[[1,0],[0,1]] and determinant==1
    return {"single_position_gradient":gradient, "finite_difference":finite,
            "max_absolute_error":error, "two_position_sum":batch,
            "two_position_determinant":determinant,
            "naive_1024_square_editor_weights":1024**4}

def merging_examples():
    updates=[F(2,5),F(1,5),F(-3,10)]
    elected=1 if sum(updates)>0 else -1
    chosen=[x for x in updates if x*elected>0]
    merged=sum(chosen)/len(chosen)
    assert merged==F(3,10)
    p=F(3,4)
    delta=F(1,5)
    retained=delta/(1-p)
    expected=(1-p)*retained
    assert retained==F(4,5) and expected==delta
    return {"ties_after_trim":updates, "ties_elected_sign":elected,
            "ties_same_sign_mean":merged, "dare_drop_probability":p,
            "dare_retained_value":retained, "dare_expected_value":expected}

def main():
    results={"kv_capacity":capacity_examples(), "mla":mla_examples(),
             "rome":rome_examples(), "mend":mend_examples(), "merging":merging_examples()}
    dest=Path(__file__).resolve().parents[1]/"experiments"/"output"/"inference-and-editing"/"results.json"
    dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(json.dumps(numeric(results),ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"status":"passed","results":numeric(results),"output":str(dest)},ensure_ascii=False,indent=2))

if __name__=="__main__":
    main()
