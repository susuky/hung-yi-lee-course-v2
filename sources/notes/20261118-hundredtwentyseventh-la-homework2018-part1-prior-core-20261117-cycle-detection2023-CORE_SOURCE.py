"""2023 HW1 的版本實驗。所有官方函式來源保存在 OFFICIAL_SOURCES。"""
from __future__ import annotations
from pathlib import Path
from fractions import Fraction
from types import SimpleNamespace
from collections import deque
import json, random, time, io
import numpy as np
import scipy.sparse as sparse
import networkx as nx

OFFICIAL_SOURCES = {'2023': {'gen_graph': "def gen_graph(node_num, edge_num):\n    graph_list = list()\n    rec = list() # ensure every edge pair is different\n    for _ in range(edge_num):\n        while True:\n            edge = np.random.randint(0, node_num, 2)\n            if edge[0] != edge[1]:\n                if len(rec) == 0:\n                    rec.append('{} {}'.format(edge[0], edge[1]))\n                    graph_list.append(edge.tolist())\n                else:\n                    if '{} {}'.format(edge[0], edge[1]) not in rec:\n                        rec.append('{} {}'.format(edge[0], edge[1]))\n                        graph_list.append(edge.tolist())\n\n                break\n    return graph_list", 'convert_p1': 'def convert_p1(graph_list):\n    p1_list = list()\n    for graph in graph_list:\n        node_num = np.max(graph)+1\n        p1_matrix = list()\n        for x, y in graph:\n            row = [0] * node_num\n            row[x] = -1\n            row[y] = 1\n            p1_matrix.append(row)\n        p1_list.append(p1_matrix)\n    return p1_list', 'convert_p2': 'def convert_p2(graph_list):\n    p2_list = list()\n    for graph in graph_list:\n        node_num = np.max(graph)+1\n        p2_matrix = np.zeros((node_num, node_num), dtype=int).tolist()\n        for x, y in graph:\n            p2_matrix[x][y] = 1\n        p2_list.append(p2_matrix)\n    return p2_list', 'gen_graph_list': 'def gen_graph_list(size):\n    graph_list = list()\n    node_num = 1\n    edge_num = 100\n    for _ in range(size):\n    # ---------------------------------------------------------------------------- #\n    #     Modify the number of nodes and edges here           #\n    # ---------------------------------------------------------------------------- #\n        while edge_num > (node_num * (node_num - 1)) / 2 :\n            node_num = np.random.randint(1000, 2000)\n            edge_num = np.random.randint(5000, 8000)\n\n        graph_list.append(gen_graph(node_num, edge_num))\n    return graph_list', 'get_p1': 'def get_p1(seed):\n    seed = int(seed[2:])\n    np.random.seed(seed*10+1)\n    # ----------- Change the number of graph you want to generate here! ---------- #\n    graph_list = gen_graph_list(10)\n    return graph_list', 'get_p2': 'def get_p2(the_seed):\n    the_seed = int(the_seed[2:])\n    np.random.seed(the_seed*10+2)\n    # ----------- Change the number of graph you want to generate here! ---------- #\n    graph_list = gen_graph_list(10)\n    return graph_list'}, '2021': {'gen_graph': "def gen_graph(node_num, edge_num):\n    graph_list = list()\n    rec = list()\n    for _ in range(edge_num):\n        while True:\n            edge = np.random.randint(0, node_num, 2)\n            if edge[0] != edge[1]:\n                if len(rec) == 0:\n                    rec.append('{} {}'.format(edge[0], edge[1]))\n                else:\n                    if '{} {}'.format(edge[0], edge[1]) not in rec:\n                        graph_list.append(edge.tolist())\n                        rec.append('{} {}'.format(edge[0], edge[1]))\n\n                break\n    return graph_list"}, 'judge_2023': 'def p1_main(seed = "r10"):\n    \n    p1_list = list()\n    p1_list = get_p1(seed)\n        \n    p1_list_converted = convert_p1(p1_list)\n    start_time = time.time()\n    for i in range(len(p1_list)):\n      \n        # if(i!=230):\n        #     continue\n        graph = nx.DiGraph(p1_list[i])\n        has_cycle = True\n        try:\n            res = nx.find_cycle(graph)\n        except:\n            has_cycle = False\n        if p1_has_cycle(p1_list_converted[i]) != has_cycle:\n            print(\'Bug in the {}th graph. P1.\'.format(i))\n        else : \n            print(\'The {}th graph AC.\'.format(i))\n    print("--- Execution time for p1: %7f seconds ---" % (time.time() - start_time))\ndef p2_main(the_seed = "r10"):\n    p2_list = list()\n    p2_list = get_p2(the_seed)\n        \n    p2_list_converted = convert_p2(p2_list)\n    start_time = time.time()\n    for i in range(len(p2_list)):\n        graph = nx.DiGraph(p2_list[i])\n        has_cycle = True\n        try:\n            res = nx.find_cycle(graph)\n        except:\n            has_cycle = False\n        if p2_has_cycle(p2_list_converted[i]) != has_cycle:\n            print(\'Bug in the {}th graph. P2.\'.format(i))\n        else : \n            print(\'The {}th graph AC.\'.format(i))\n    print("--- Execution time for p2: %7f seconds ---" % (time.time() - start_time))', 'retained_outputs': [{'problem': 1, 'cell': 20, 'execution_count': 23, 'text': 'Bug in the 0th graph. P1.\nBug in the 1th graph. P1.\nBug in the 2th graph. P1.\nBug in the 3th graph. P1.\nBug in the 4th graph. P1.\nBug in the 5th graph. P1.\nBug in the 6th graph. P1.\nBug in the 7th graph. P1.\nBug in the 8th graph. P1.\nBug in the 9th graph. P1.\n--- Execution time for p1: 0.912818 seconds ---\n'}, {'problem': 2, 'cell': 22, 'execution_count': 24, 'text': 'Bug in the 0th graph. P2.\nBug in the 1th graph. P2.\nBug in the 2th graph. P2.\nBug in the 3th graph. P2.\nBug in the 4th graph. P2.\nBug in the 5th graph. P2.\nBug in the 6th graph. P2.\nBug in the 7th graph. P2.\nBug in the 8th graph. P2.\nBug in the 9th graph. P2.\n--- Execution time for p2: 0.213994 seconds ---\n'}]}

def mat(x, columns=None):
    a=np.asarray(x,dtype=object)
    if a.ndim==0:a=a.reshape(1,1)
    elif a.ndim==1:a=a.reshape((-1,columns)) if columns else a.reshape(-1,1)
    if a.ndim!=2:raise ValueError("數據需為二維矩陣。")
    return a

def edges_array(edges):
    return np.asarray(edges,dtype=object).reshape(-1,2)

def packet(kind, parameters, arrays, info=None):
    out={"kind":kind,"parameters":parameters,"arrays":{},"exact":{},"shapes":{},"types":{},"info":info or {}}
    for key,value in arrays.items():
        a=mat(value);out["shapes"][key]=list(a.shape)
        is_float=any(isinstance(v,(float,np.floating)) for v in a.flat)
        out["types"][key]="float" if is_float else "exact"
        out["arrays"][key]=[[float(v) if is_float or isinstance(v,Fraction) else int(v) for v in row] for row in a]
        if not is_float:out["exact"][key]=[[str(Fraction(v)) for v in row] for row in a]
    return out

def counts(cases):
    return {"packets":len(cases),
            "arrays":sum(len(p["arrays"]) for p in cases.values()),
            "values":sum(sum(r*c for r,c in p["shapes"].values()) for p in cases.values()),
            "exact_arrays":sum(len(p["exact"]) for p in cases.values())}

def check_edges(n, edges):
    n=int(n)
    if n<0:raise ValueError("節點數要是非負整數。")
    es=[tuple(map(int,e)) for e in edges]
    if any(len(e)!=2 or min(e)<0 or max(e)>=n for e in es):raise ValueError("邊的端點要落在 0 到 N−1。")
    return n,es

def graph_arrays(n,edges):
    n,es=check_edges(n,edges)
    B=np.zeros((len(es),n),dtype=int);A=np.zeros((n,n),dtype=int)
    for i,(u,v) in enumerate(es):
        B[i,u]-=1;B[i,v]+=1;A[u,v]+=1
    return B,A

class TraceRandom:
    def __init__(self,seed=0,scripted=None):
        self.rng=np.random.RandomState(int(seed));self.calls=[];self.seeds=[]
        self.scripted=None if scripted is None else [list(map(int,e)) for e in scripted]
        self.position=0
    def seed(self,seed):
        self.seeds.append(int(seed));self.rng.seed(int(seed))
    def randint(self,low,high=None,size=None):
        if self.scripted is not None:
            if size!=2:raise ValueError("此固定抽樣序列只供二端點抽樣。")
            if self.position>=len(self.scripted):raise ValueError("固定抽樣序列已用完，請增加端點對。")
            v=np.array(self.scripted[self.position],dtype=int);self.position+=1
            if np.any(v<int(low)) or np.any(v>=int(high)):raise ValueError("固定抽樣的端點超出範圍。")
        else:v=self.rng.randint(low,high,size)
        self.calls.append({"low":int(low),"high":None if high is None else int(high),"size":size,
                           "value":np.asarray(v).tolist()})
        return v

class NumpyNamespace:
    def __init__(self,rng):self.random=rng
    def __getattr__(self,name):return getattr(np,name)

def official_namespace(rng=None,version="2023"):
    ns={"np":NumpyNamespace(rng or TraceRandom())}
    for src in OFFICIAL_SOURCES[version].values():exec(src,ns)
    return ns

def generator_case(n=4,attempts=5,seed=0):
    n=int(n);attempts=int(attempts);seed=int(seed)
    if attempts<0 or n<0 or (attempts and n<2):raise ValueError("有抽樣需求時至少需要兩個節點。")
    arrays={};info={"source":"兩年官方 gen_graph 原函式，各自用同種 RandomState 種子執行。"}
    draw_lists=[]
    for year in ["2021","2023"]:
        rng=TraceRandom(seed);ns=official_namespace(rng,year)
        es=ns["gen_graph"](n,attempts)
        draws=[c["value"] for c in rng.calls];draw_lists.append(draws)
        accepted=[];firsts=[];seen=set()
        for u,v in draws:
            if u!=v:
                accepted.append([u,v]);firsts.append(int((u,v) not in seen));seen.add((u,v))
        arrays["edges_"+year]=edges_array(es);arrays["draws_"+year]=edges_array(draws)
        arrays["accepted_"+year]=edges_array(accepted)
        arrays["new_edge_"+year]=firsts
        info["retained_"+year]=len(es)
    assert draw_lists[0]==draw_lists[1]
    arrays["counts"]=[[attempts,info["retained_2021"],info["retained_2023"]]]
    return packet("generator",{"N":n,"ATTEMPTS":attempts,"SEED":seed},arrays,info)

def scripted_case(n=4,attempts=6,draws=None):
    draws=draws if draws is not None else [[0,0],[0,1],[0,1],[1,0],[2,3],[2,3],[3,2]]
    n=int(n);attempts=int(attempts)
    if n<2 or attempts<0:raise ValueError("N 至少為2，ATTEMPTS 為非負。")
    rng=TraceRandom(scripted=draws);ns=official_namespace(rng);es=ns["gen_graph"](n,attempts)
    used=[c["value"] for c in rng.calls];seen=set();rows=[];outer=0
    for u,v in used:
        loop=u==v;fresh=not loop and (u,v) not in seen
        if not loop:outer+=1;seen.add((u,v))
        rows.append([u,v,int(loop),int(fresh),outer,len(seen)])
    return packet("scripted",{"N":n,"ATTEMPTS":attempts,"DRAWS":draws},
                  {"trace":np.asarray(rows,dtype=object).reshape(-1,6),"edges":edges_array(es),"counts":[[attempts,len(es),len(used)]]},
                  {"trace_columns":["u","v","self_loop","added","completed_outer_rounds","distinct_kept"],
                   "source":"實際官方 gen_graph，端點由可改的固定序列依序交入。"})

def expectation_case(n=4,attempts=8):
    n=int(n);attempts=int(attempts)
    if n<2 or attempts<0:raise ValueError("N 至少為2，ATTEMPTS 為非負。")
    c=n*(n-1)
    rows=[]
    for k in range(attempts+1):
        expected=Fraction(c)*(1-Fraction(c-1,c)**k)
        rows.append([k,expected,Fraction(k)-expected])
    return packet("expectation",{"N":n,"ATTEMPTS":attempts},{"expected":rows,"capacity":[[c]]},
                  {"columns":["nonself_draws","expected_distinct_edges","expected_duplicate_draws"],
                   "condition":"每次非自環抽樣在 n(n−1) 個有向邊中均勻且獨立。"})

def capacity_case(n=3):
    n=int(n)
    if n<2:raise ValueError("這個雙向邊實驗至少需要兩點。")
    es=[(u,v) for u in range(n) for v in range(n) if u!=v]
    B,A=graph_arrays(n,es)
    return packet("capacity",{"N":n},{"edges":edges_array(es),"A":A,"B":B,
                  "limits":[[n,n*(n-1),n*(n-1)//2]],"two_cycle":[[0,1],[1,0]]},
                  {"directed_capacity":n*(n-1),"half_capacity":n*(n-1)//2,
                   "reverse_edges_are_distinct":True})

def dimension_loop_case(size=10,seed=23):
    size=int(size);seed=int(seed)
    if size<0:raise ValueError("圖的張數要是非負整數。")
    rng=TraceRandom(seed);ns=official_namespace(rng);received=[]
    def record(n,m):
        received.append([int(n),int(m)])
        return [int(n),int(m)]
    ns["gen_graph"]=record
    result=ns["gen_graph_list"](size)
    calls=[[c["low"],c["high"],int(c["value"])] for c in rng.calls]
    return packet("dimension_loop",{"SIZE":size,"SEED":seed},
                  {"requested_dimensions":np.asarray(received,dtype=object).reshape(-1,2),
                   "random_draws":np.asarray(calls,dtype=object).reshape(-1,3)},
                  {"graphs":len(result),"random_dimension_draw_calls":len(calls),
                   "method":"原 gen_graph_list 完整執行；末端 gen_graph 以記錄 n,m 的函式接收呼叫。",
                   "large_graphs_materialized":False})

def batch_case(size=5,node_range=(4,8),edge_range=(2,7),seed=23,redraw_each=True):
    size=int(size);lo,hi=map(int,node_range);elo,ehi=map(int,edge_range);seed=int(seed)
    if size<0 or lo<2 or hi<=lo or elo<0 or ehi<=elo:raise ValueError("請指定合法半開區間與非負張數。")
    if elo>(hi-1)*(hi-2)//2:raise ValueError("指定範圍內沒有能通過原半容量條件的尺寸。")
    rng=TraceRandom(seed);ns=official_namespace(rng);n,m=1,100;arrays={};dims=[]
    for i in range(size):
        if redraw_each:n,m=1,100
        while m>n*(n-1)/2:
            n=int(rng.randint(lo,hi));m=int(rng.randint(elo,ehi))
        es=ns["gen_graph"](n,m);dims.append([n,m,len(es)])
        arrays["edges_%02d"%i]=edges_array(es)
    arrays["dimensions"]=np.asarray(dims,dtype=object).reshape(-1,3)
    return packet("batch",{"SIZE":size,"NODE_RANGE":[lo,hi],"EDGE_RANGE":[elo,ehi],"SEED":seed,"REDRAW_EACH":bool(redraw_each)},arrays,
                  {"columns":["nodes","requested_nonself_draws","retained_unique_edges"],
                   "source":"小尺寸控制沿用官方 gen_graph；REDRAW_EACH 決定初始化是否搬進迴圈。"})

def seed_case(student_id="b08201054",n=5,attempts=6):
    n=int(n);attempts=int(attempts)
    if n<2 or attempts<0:raise ValueError("N 至少為2，ATTEMPTS 為非負。")
    parsed=int(str(student_id)[2:]);arrays={};seedrows=[];heads=[]
    for problem in [1,2]:
        rng=TraceRandom();ns=official_namespace(rng);requested=[]
        def small_batch(size):
            requested.append(int(size))
            return [ns["gen_graph"](n,attempts) for _ in range(size)]
        ns["gen_graph_list"]=small_batch
        result=ns["get_p%d"%problem](str(student_id))
        seedrows.append([problem,parsed,rng.seeds[0],requested[0]])
        for i,es in enumerate(result):arrays["p%d_edges_%02d"%(problem,i)]=edges_array(es)
        heads.append(result)
    arrays["seed_map"]=seedrows
    return packet("seeds",{"STUDENT_ID":str(student_id),"N":n,"ATTEMPTS":attempts},arrays,
                  {"method":"原 get_p1/get_p2 決定 seed 與10張圖，gen_graph_list 改接固定小尺寸的官方 gen_graph。",
                   "p1_seed":parsed*10+1,"p2_seed":parsed*10+2,"graphs_each":10})


def dfs_cycle(n,edges):
    n,es=check_edges(n,edges);adj=[[] for _ in range(n)]
    for u,v in es:adj[u].append(v)
    color=[0]*n;parent=[-1]*n;events=[]
    for start in range(n):
        if color[start]:continue
        color[start]=1;events.append([start,1]);stack=[(start,0)]
        while stack:
            u,j=stack[-1]
            if j==len(adj[u]):
                color[u]=2;events.append([u,2]);stack.pop();continue
            v=adj[u][j];stack[-1]=(u,j+1)
            if color[v]==0:
                color[v]=1;parent[v]=u;events.append([v,1]);stack.append((v,0))
            elif color[v]==1:
                chain=[u]
                while chain[-1]!=v:chain.append(parent[chain[-1]])
                witness=list(reversed(chain))+[v]
                return True,witness,color,events
    return False,[],color,events

def kahn_cycle(n,edges):
    n,es=check_edges(n,edges);adj=[[] for _ in range(n)];deg=[0]*n
    for u,v in es:adj[u].append(v);deg[v]+=1
    q=deque(i for i in range(n) if deg[i]==0);order=[]
    while q:
        u=q.popleft();order.append(u)
        for v in adj[u]:
            deg[v]-=1
            if deg[v]==0:q.append(v)
    return len(order)<n,order,deg

def p1_has_cycle(sets):
    B=sparse.csr_matrix(sets,dtype=int);B.eliminate_zeros()
    edges=[]
    for r in range(B.shape[0]):
        begin,end=B.indptr[r:r+2];idx=B.indices[begin:end];vals=B.data[begin:end]
        if len(idx)==0:return True
        src=idx[vals==-1];dst=idx[vals==1]
        if len(src)!=1 or len(dst)!=1 or len(idx)!=2:raise ValueError("P1 的每個非零列要含一個 −1 與一個 +1。")
        edges.append((int(src[0]),int(dst[0])))
    return bool(dfs_cycle(B.shape[1],edges)[0])

def p2_has_cycle(sets):
    A=sparse.csr_matrix(sets)
    if A.shape[0]!=A.shape[1]:raise ValueError("P2 輸入需為方陣。")
    r,c=A.nonzero()
    return bool(dfs_cycle(A.shape[0],list(zip(r.tolist(),c.tolist())))[0])

def interface_case(n=6,edges=None):
    es=edges if edges is not None else [[2,3],[4,1],[3,5],[5,2],[0,1]]
    n,es=check_edges(n,es);B,A=graph_arrays(n,es)
    found,witness,color,events=dfs_cycle(n,es);kh,order,deg=kahn_cycle(n,es)
    p1=p1_has_cycle(sparse.csr_matrix(B));p2=p2_has_cycle(sparse.csr_matrix(A))
    assert found==kh==p1==p2
    arrays={"edges":edges_array(es),"B":B,"A":A,"witness":witness,"dfs_color":color,
            "dfs_events":np.asarray(events,dtype=object).reshape(-1,2),
            "topological_removed":order,"remaining_indegree":deg,
            "answers":[[int(found),int(kh),int(p1),int(p2)]]}
    info={"has_cycle":found,"python_bool_return_types":[type(p1).__name__,type(p2).__name__],
          "answers_order":["DFS","Kahn","P1 adapter","P2 adapter"]}
    if es and all(u!=v for u,v in es):
        ns=official_namespace()
        B0=np.asarray(ns["convert_p1"]([es])[0],dtype=int)
        A0=np.asarray(ns["convert_p2"]([es])[0],dtype=int)
        inferred=int(max(max(e) for e in es)+1)
        assert np.array_equal(B0,B[:,:inferred])
        assert np.array_equal(A0,(A[:inferred,:inferred]>0).astype(int))
        arrays.update(official_B=B0,official_A=A0)
        info["official_inferred_nodes"]=inferred
    return packet("interface",{"N":n,"EDGES":[list(e) for e in es]},arrays,info)

def deadlock_case(processes=2,cancel_request=-1):
    k=int(processes);cancel=int(cancel_request)
    if k<2 or not -1<=cancel<k:raise ValueError("至少兩個行程；CANCEL_REQUEST 為 −1 或有效行程索引。")
    resource_edges=[];wait_edges=[]
    for i in range(k):
        resource_edges.append((2*i,2*i+1))
        if i!=cancel:
            resource_edges.append((2*i+1,2*((i+1)%k)))
            wait_edges.append((i,(i+1)%k))
    B,A=graph_arrays(2*k,resource_edges);Bw,W=graph_arrays(k,wait_edges)
    arrays={"resource_edges":edges_array(resource_edges),"B":B,"A":A,
            "wait_edges":edges_array(wait_edges),"wait_A":W,"wait_B":Bw}
    ar=np.eye(2*k,dtype=object);wr=np.eye(k,dtype=object)
    diag=[]
    for step in range(1,2*k+1):
        ar=ar@A;diag.append([step]+list(np.diag(ar)));arrays["A_power_%02d"%step]=ar.copy()
    for step in range(1,k+1):wr=wr@W
    arrays["resource_diagonals"]=diag;arrays["wait_power_k"]=wr
    has,witness,_,_=dfs_cycle(2*k,resource_edges)
    wh,wwitness,_,_=dfs_cycle(k,wait_edges)
    assert has==wh==(cancel==-1)
    arrays["resource_witness"]=witness;arrays["wait_witness"]=wwitness
    return packet("deadlock",{"PROCESSES":k,"CANCEL_REQUEST":cancel},arrays,
                  {"has_cycle":has,"resource_node_labels":[label for i in range(k) for label in ["R"+str(i+1),"P"+str(i+1)]],
                   "model":"每種資源只有一份；每個行程持有 Ri，等待下一份資源後才繼續；取消索引指定的等待邊。",
                   "cycle_lengths":[len(witness)-1 if witness else 0,len(wwitness)-1 if wwitness else 0]})

def queue_case(n=4,edges=None,steps=8):
    es=edges if edges is not None else [[0,1],[0,2],[1,3],[2,3]]
    n,es=check_edges(n,es);steps=int(steps)
    if steps<0:raise ValueError("追蹤步數要是非負整數。")
    original,A=graph_arrays(n,es)
    queue=[{"u":u,"v":v,"coeff":np.eye(len(es),dtype=object)[i]} for i,(u,v) in enumerate(es)]
    arrays={"edges":edges_array(es),"original_B":original,"A":A};history=[];records=[];reason=None
    def snapshot(k):
        rows=np.asarray([q["coeff"] for q in queue],dtype=object).reshape(len(queue),len(es))
        B=rows@original
        endpoints=[(q["u"],q["v"]) for q in queue]
        unique=len(set(endpoints));has_zero=bool(any(u==v for u,v in endpoints))
        arrays["coeff_%02d"%k]=rows;arrays["queue_B_%02d"%k]=B
        arrays["endpoints_%02d"%k]=edges_array(endpoints)
        expected=np.zeros((len(queue),n),dtype=int)
        for i,(u,v) in enumerate(endpoints):expected[i,u]-=1;expected[i,v]+=1
        assert np.array_equal(B,expected)
        assert all(c>=0 for c in rows.flat)
        history.append([k,len(queue),unique,len(queue)-unique,int(has_zero)])
        return has_zero
    zero=snapshot(0)
    if zero:reason="zero_row"
    for k in range(1,steps+1):
        if reason:break
        if len(queue)<=1:reason="at_most_one_row";break
        first=queue[0];matched=[j for j in range(1,len(queue)) if queue[j]["u"]==first["v"]]
        additions=[{"u":first["u"],"v":queue[j]["v"],"coeff":first["coeff"]+queue[j]["coeff"]} for j in matched]
        records.append({"step":k,"first":[first["u"],first["v"]],"matched_rows":matched,"added":len(additions)})
        queue=queue[1:]+additions
        zero=snapshot(k)
        if zero:reason="zero_row"
    if reason is None:reason="at_most_one_row" if len(queue)<=1 else "window_end"
    found=dfs_cycle(n,es)[0]
    if reason=="zero_row":assert found
    if reason=="at_most_one_row":assert not found
    arrays["history"]=history
    return packet("queue",{"N":n,"EDGES":[list(e) for e in es],"STEPS":steps},arrays,
                  {"reason":reason,"graph_has_cycle":found,"steps_executed":len(records),"records":records,
                   "history_columns":["step","rows","distinct_endpoint_pairs","duplicate_rows","zero_row_found"]})


FIXTURES=[[[0,1],[1,2]],[[0,1],[1,2],[2,0]],[[0,1]],[[0,1],[1,0]],[[0,1],[0,2],[1,3],[2,3]]]
STAGE_NAMES=["generate","convert","clock_start","nx_graph","nx_find_cycle","student","judge_print","clock_stop","time_print","student_print"]

def judge_case(problem=1,mode="dfs",fixtures=None):
    problem=int(problem)
    if problem not in [1,2] or mode not in ["dfs","always_false","print_only"]:raise ValueError("PROBLEM 為1或2；MODE 為 dfs、always_false 或 print_only。")
    graphs=[[[int(u),int(v)] for u,v in g] for g in (FIXTURES if fixtures is None else fixtures)]
    if any(not g or any(u==v or min(u,v)<0 for u,v in g) for g in graphs):raise ValueError("官方轉換器實驗使用非空、非負端點且無自環的邊列表。")
    events=[];durations=[];outputs=[];predicted=[];clocks=[];state={"timed":False,"student":False}
    def event(name):
        events.append([STAGE_NAMES.index(name),int(state["timed"])])
    def measured(name,fn,*args):
        event(name);t=time.perf_counter()
        try:return fn(*args)
        finally:durations.append([STAGE_NAMES.index(name),time.perf_counter()-t])
    ns=official_namespace()
    def get_graphs(seed):
        return measured("generate",lambda:[[e[:] for e in g] for g in graphs])
    convert=ns["convert_p%d"%problem]
    def convert_graphs(gs):return measured("convert",convert,gs)
    class Clock:
        @staticmethod
        def time():
            if not clocks:
                event("clock_start");state["timed"]=True
            else:
                state["timed"]=False;event("clock_stop")
            t=time.time();clocks.append(t);return t
    class NX:
        @staticmethod
        def DiGraph(g):return measured("nx_graph",nx.DiGraph,g)
        @staticmethod
        def find_cycle(g):return measured("nx_find_cycle",nx.find_cycle,g)
    def captured_print(*args,**kwargs):
        name="student_print" if state["student"] else ("judge_print" if state["timed"] else "time_print")
        event(name)
        outputs.append(kwargs.get("sep"," ").join(str(x) for x in args)+kwargs.get("end","\n"))
    def student(m):
        state["student"]=True
        try:
            def run():
                if mode=="always_false":return False
                result=p1_has_cycle(m) if problem==1 else p2_has_cycle(m)
                if mode=="print_only":
                    captured_print(result)
                    return None
                return result
            result=measured("student",run)
        finally:state["student"]=False
        predicted.append(result);return result
    scope={"nx":NX,"time":Clock,"print":captured_print,
           "get_p%d"%problem:get_graphs,"convert_p%d"%problem:convert_graphs,
           "p%d_has_cycle"%problem:student}
    exec(OFFICIAL_SOURCES["judge_2023"],scope)
    scope["p%d_main"%problem]("b08201054")
    truth=[kahn_cycle(max(max(e) for e in g)+1,g)[0] for g in graphs]
    correct=[p==t for p,t in zip(predicted,truth)]
    confusion=np.zeros((2,3),dtype=int)
    for t,p in zip(truth,predicted):confusion[int(t),2 if p is None else int(p)]+=1
    assert len(clocks)==2
    if mode=="dfs":assert all(correct) and all(type(v) is bool for v in predicted)
    arrays={"truth":list(map(int,truth)),"returned":[-1 if v is None else int(v) for v in predicted],
            "correct":list(map(int,correct)),"confusion":confusion,
            "events":np.asarray(events,dtype=object).reshape(-1,2),
            "stage_durations":np.asarray(durations,dtype=object).reshape(-1,2),
            "elapsed_seconds":[[clocks[1]-clocks[0]]]}
    for i,g in enumerate(graphs):arrays["edges_%02d"%i]=edges_array(g)
    return packet("judge",{"PROBLEM":problem,"MODE":mode,"FIXTURES":graphs},arrays,
                  {"stage_names":STAGE_NAMES,"stdout":"".join(outputs),"graphs":len(graphs),
                   "passed":sum(correct),"failed":len(graphs)-sum(correct),
                   "return_types":[type(v).__name__ for v in predicted],
                   "method":"實際執行保存的2023官方judge；輸入改為明列的小圖，仍使用原轉換器與真實NetworkX。",
                   "timing_note":"保存的是這次實跑的wall time，事件記錄也會占用少量時間。"})

def grading_case(durations=None,correct=None,budget=300):
    durations=[35,45,50,40,50,90] if durations is None else durations
    correct=[True]*6 if correct is None else correct
    if len(durations)!=6 or len(correct)!=6:raise ValueError("依2023配分，請給六張圖的時間與正確性。")
    ds=[Fraction(str(x)) for x in durations];limit=Fraction(str(budget))
    if any(x<0 for x in ds) or limit<0:raise ValueError("時間需為非負。")
    start=Fraction(0);rows=[];score=0
    for i,(d,ok) in enumerate(zip(ds,correct)):
        finish=start+d;done=finish<=limit;points=(8 if i<5 else 10) if done and bool(ok) else 0
        rows.append([i,start,finish,d,int(done),int(bool(ok)),points]);score+=points;start=finish
    return packet("grading",{"DURATIONS":[str(v) for v in ds],"CORRECT":list(map(bool,correct)),"BUDGET":str(limit)},
                  {"schedule":rows,"score":[[score,50]],"budget":[[limit]],"weights":[8,8,8,8,8,10]},
                  {"score":score,"max_score":50,"model":"使用者給定的順序執行情境；時間是情境參數，非硬體測速。",
                   "columns":["index","planned_start","planned_finish","duration","finished_in_budget","correct","score"]})

def memory_case(n=12000,m=12000,seed=103):
    n=int(n);m=int(m);seed=int(seed)
    if n<0 or not 0<=m<=n*(n-1):raise ValueError("節點與邊數超出無自環有向圖範圍。")
    codes=random.Random(seed).sample(range(n*(n-1)),m)
    es=[]
    for code in codes:
        u=code//(n-1);v=code%(n-1)
        if v>=u:v+=1
        es.append((u,v))
    er=edges_array(es).astype(int);src=er[:,0];dst=er[:,1]
    A=sparse.csr_matrix((np.ones(m,dtype=bool),(src,dst)),shape=(n,n))
    rows=np.repeat(np.arange(m),2);cols=np.column_stack([src,dst]).ravel()
    B=sparse.csr_matrix((np.tile(np.array([-1,1],dtype=np.int8),m),(rows,cols)),shape=(m,n))
    measured=np.array([[a.data.nbytes,a.indices.nbytes,a.indptr.nbytes,a.data.nbytes+a.indices.nbytes+a.indptr.nbytes] for a in [B,A]],dtype=object)
    return packet("memory",{"N":n,"M":m,"SEED":seed},
                  {"edges":er,"csr_bytes":measured,"matrix_shapes":[[m,n],[n,n]],
                   "nnz":[[B.nnz,A.nnz]],"dense_bytes":[[m*n,m*n*8],[n*n,n*n*8]]},
                  {"order":["incidence B int8","adjacency A bool"],
                   "dense_columns":["one_byte_per_entry","eight_bytes_per_entry"],
                   "csr_columns":["data","indices","indptr","total"],
                   "dense_allocated":False,"actual_csr_allocated":True,
                   "index_dtypes":[str(B.indices.dtype),str(A.indices.dtype)]})

def retained_case():
    import re
    source=OFFICIAL_SOURCES["retained_outputs"];rows=[];seconds=[]
    for s in source:
        text=s["text"];bug=len(re.findall(r"Bug in the",text));ac=len(re.findall(r"graph AC",text))
        mt=re.search(r"Execution time for p[12]:\s*([0-9.]+)",text)
        rows.append([s["problem"],s["execution_count"],bug+ac,ac,bug])
        seconds.append([float(mt.group(1))])
    return packet("retained_source",{},{"counts":rows,"saved_seconds":seconds},
                  {"source_notebook":"sources/code/la2023-cycle-detection/LA_2023_HW1.ipynb",
                   "source_snapshots":source,
                   "columns":["problem","execution_count","messages","AC","Bug"],
                   "status":"官方檔已保存輸出的讀取，並非本次新執行。",
                   "video_snapshot":{"seconds":[2004,2898],"saved_elapsed_seconds":0.132039,"AC_indices":[0,2,3,4,6],"Bug_indices":[1,5,7,8,9]}})

def build(seed=103):
    cases={
      "generator_one":generator_case(4,1,0),"generator_five":generator_case(4,5,0),
      "scripted":scripted_case(),"expectation":expectation_case(),"capacity":capacity_case(),
      "dimensions":dimension_loop_case(10,seed),
      "batch_fixed":batch_case(seed=seed,redraw_each=False),"batch_redraw":batch_case(seed=seed,redraw_each=True),
      "seeds":seed_case(),"deadlock":deadlock_case(),"deadlock_cancel":deadlock_case(cancel_request=0),
      "interface_hint":interface_case(),"interface_dag":interface_case(4,[[0,1],[0,2],[1,3],[2,3]]),
      "interface_isolated":interface_case(5,[[0,1],[1,2],[2,0]]),
      "queue_diamond":queue_case(),"queue_cycle":queue_case(4,[[0,1],[0,2],[1,3],[2,3],[3,0]],8),
      "judge_p1_stub":judge_case(1,"always_false"),"judge_p2_stub":judge_case(2,"always_false"),
      "judge_p1_dfs":judge_case(1,"dfs"),"judge_p2_dfs":judge_case(2,"dfs"),
      "judge_print_only":judge_case(1,"print_only"),
      "grading_partial":grading_case(),"grading_full":grading_case([20,20,20,20,20,70]),
      "memory":memory_case(seed=seed),"retained":retained_case()
    }
    return {"seed":int(seed),"cases":cases,"counts":counts(cases),
            "versions":{"numpy":np.__version__,"scipy":__import__("scipy").__version__,"networkx":nx.__version__},
            "source":"原始函式字串取自保存的2021／2023官方Notebook與2023 judge。"}

if __name__=="__main__":
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument("--out",default="experiments/output/cycle-detection2023/main")
    ap.add_argument("--seed",type=int,default=103);args=ap.parse_args()
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    data=build(args.seed);(out/"calculations.json").write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"out":str(out),"counts":data["counts"],"judge_passes":[data["cases"][k]["info"]["passed"] for k in ["judge_p1_dfs","judge_p2_dfs"]]},ensure_ascii=False))
