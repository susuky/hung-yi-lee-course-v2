"""Read saved rankings; locate explicit evidence and inspect one tokenization failure."""
from pathlib import Path
import json, math
import numpy as np
import jieba
from rank_bm25 import BM25Okapi

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"output"
jieba.setLogLevel(30)
def save(name,obj):
    (OUT/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
def ordered(scores):return sorted(range(len(scores)),key=lambda i:(-float(scores[i]),i))
def main():
    text=(OUT/"corpus-first-16-chapters.txt").read_text(encoding="utf-8")
    def locate(begin,end):
        start=text.index(begin); stop=text.index(end,start)+len(end)
        return {"start":start,"end":stop,"text":text[start:stop]}
    specs=[
      {"public_index_zero_based":10,"required_facts":[{"fact":"薛蟠提供的檣木原供義忠親王老千歲",
        "alternatives":[locate("可巧薛蟠來吊問","因他坏了事，就不曾拿去。")]}]},
      {"public_index_zero_based":15,"required_facts":[{"fact":"鳳姐約賈瑞在西邊穿堂等她",
        "alternatives":[locate("鳳姐又悄悄的道","西邊穿堂兒等我。")]}]},
      {"public_index_zero_based":20,"required_facts":[
        {"fact":"周瑞家的引見劉姥姥","alternatives":[
           locate("周瑞家的先將劉姥姥起初來歷說明","所以我帶了他進來了。"),
           locate("周瑞家的已帶了兩個人在地下站著呢。","劉姥姥在地下已是拜了數拜"),
           locate("周瑞家的聽了，方出去引他兩個進入院來。","周瑞家的聽了，方出去引他兩個進入院來。")]},
        {"fact":"二十兩銀子作冬衣與一吊錢作車費","alternatives":[
           locate("鳳姐看見，笑而不睬，只命平兒把昨兒那包銀子拿來","這錢雇車坐罷。")]}]}
    ]
    def covered(span,chunks):
        stop=span["start"]
        for c in sorted(chunks,key=lambda c:c["start"]):
            if c["start"]>stop:break
            if c["end"]>stop:stop=c["end"]
            if stop>=span["end"]:return True
        return False
    all_results=[]
    for stride in [512,384]:
        data=json.loads((OUT/f"size512-stride{stride}-results.json").read_text(encoding="utf-8"))
        chunks=json.loads((OUT/f"size512-stride{stride}-chunks.json").read_text(encoding="utf-8"))
        by_id={c["id"]:c for c in chunks}
        cases=[]
        for spec in specs:
            q=next(q for q in data["questions"] if q["public_index_zero_based"]==spec["public_index_zero_based"])
            methods={}
            for name,m in q["methods"].items():
                selected=[]; first_complete=None; fact_ranks=[None]*len(spec["required_facts"])
                for k,row in enumerate(m["ranking"],1):
                    selected.append(by_id[row["id"]])
                    for fi,fact in enumerate(spec["required_facts"]):
                        if fact_ranks[fi] is None and any(covered(s,selected) for s in fact["alternatives"]):fact_ranks[fi]=k
                    if all(x is not None for x in fact_ranks):
                        first_complete=k;break
                methods[name]={"smallest_top_k_covering_all_selected_evidence":first_complete,
                               "fact_coverage_top_k":fact_ranks}
            cases.append({"public_index_zero_based":spec["public_index_zero_based"],"methods":methods})
        all_results.append({"stride":stride,"cases":cases})
    save("evidence-coverage.json",{
      "definition":"Exact selected source intervals are covered by the union of returned chunk intervals. A required fact can have several alternative supporting intervals. Manual source reading selected these three questions and intervals.",
      "scope":"Three event questions among the six public questions; other valid passages may exist.",
      "annotations":specs,"results":all_results})

    data=json.loads((OUT/"size512-stride512-results.json").read_text(encoding="utf-8"))
    chunks=json.loads((OUT/"size512-stride512-chunks.json").read_text(encoding="utf-8"))
    inputs=json.loads((OUT/"inputs.json").read_text(encoding="utf-8"))
    q=next(q for q in inputs["queries"] if q["public_index_zero_based"]==1)
    outputs=[]
    for custom in [False,True]:
        tok=jieba.Tokenizer()
        if custom:tok.add_word("賈政",freq=10000)
        docs=[list(tok.cut(c["text"])) for c in chunks]
        tokens=list(tok.cut(q["query"]))
        bm=BM25Okapi(docs);scores=bm.get_scores(tokens);ranked=ordered(scores)
        doc_count={t:sum(t in d for d in docs) for t in tokens}
        outputs.append({"added_word":"賈政" if custom else None,"word_frequency":10000 if custom else None,
          "query_tokens":tokens,"document_count_for_each_query_token":doc_count,
          "first_gold_chapter_rank":next(r for r,i in enumerate(ranked,1) if 2 in chunks[i]["chapters"]),
          "ranking":[{"id":chunks[i]["id"],"score":float(scores[i])} for i in ranked],
          "top_5":[{"rank":r,"score":float(scores[i]),**chunks[i]} for r,i in enumerate(ranked[:5],1)]})
    save("tokenization-repair.json",{"query":q["query"],"scope":"same 202 chunks, BM25 defaults, only user dictionary adds 賈政 at frequency 10000; both questions and corpus are retokenized","runs":outputs})

    q=next(q for q in data["questions"] if q["public_index_zero_based"]==20)
    candidate_results=[]
    for n in [5,10,30,202]:
        scores={}
        for method in ["bm25","dense"]:
            for r,row in enumerate(q["methods"][method]["ranking"][:n],1):
                scores[row["id"]]=scores.get(row["id"],0)+1/(60+r)
        ranked=sorted(scores,key=lambda cid:(-scores[cid],int(cid.split("-")[1])))
        candidate_results.append({"candidates_per_method":n,
           "funds_chunk_rank":ranked.index("char-44032")+1 if "char-44032" in ranked else None,
           "funds_rrf_score":scores.get("char-44032"),
           "ranking":[{"id":cid,"score":scores[cid]} for cid in ranked]})
    save("rrf-candidate-cutoff.json",{"query_public_index_zero_based":20,"rrf_constant":60,"funds_chunk":"char-44032","runs":candidate_results})
    print("EVIDENCE",json.dumps(all_results,ensure_ascii=False),flush=True)
    print("TOKENIZATION",json.dumps([{k:r[k] for k in ["added_word","query_tokens","document_count_for_each_query_token","first_gold_chapter_rank"]} for r in outputs],ensure_ascii=False),flush=True)
    print("CANDIDATES",[(r["candidates_per_method"],r["funds_chunk_rank"],r["funds_rrf_score"]) for r in candidate_results],flush=True)
if __name__=="__main__":main()
