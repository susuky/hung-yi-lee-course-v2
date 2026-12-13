"""Compare explicit E5 prefixes with empty prefixes on the same saved corpus."""
from run_retrieval import *
def main():
    before=time.perf_counter()
    chunks=json.loads((OUT/"size512-stride512-chunks.json").read_text(encoding="utf-8"))
    inputs=json.loads((OUT/"inputs.json").read_text(encoding="utf-8"))
    qs=inputs["queries"]
    tokenizer=AutoTokenizer.from_pretrained(ROOT/"model-e5-small",local_files_only=True,use_fast=True)
    model=AutoModel.from_pretrained(ROOT/"model-e5-small",local_files_only=True).eval()
    _,q_empty,_,q_seconds=embed([q["query"] for q in qs],"",tokenizer,model,"empty-query")
    _,d_empty,_,d_seconds=embed([c["text"] for c in chunks],"",tokenizer,model,"empty-passage")
    q_explicit=np.load(OUT/"query-vectors.npy")
    d_explicit=np.load(OUT/"size512-stride512-document-vectors.npy")
    np.save(OUT/"empty-prefix-query-vectors.npy",q_empty)
    np.save(OUT/"empty-prefix-document-vectors.npy",d_empty)
    combinations=[]
    for qlabel,qvec in [("empty",q_empty),("query: ",q_explicit)]:
        for dlabel,dvec in [("empty",d_empty),("passage: ",d_explicit)]:
            scores=qvec @ dvec.T
            questions=[]
            for qi,q in enumerate(qs):
                ranked=rank(scores[qi])
                questions.append({"public_index_zero_based":q["public_index_zero_based"],
                    "first_gold_chapter_rank":next(r for r,i in enumerate(ranked,1) if q["golden_passage_index"] in chunks[i]["chapters"]),
                    "ranking":[{"id":chunks[i]["id"],"score":float(scores[qi,i]),"chapters":chunks[i]["chapters"]}
                               for i in ranked],
                    "top_5":[{"rank":r,"score":float(scores[qi,i]),**chunks[i]}
                             for r,i in enumerate(ranked[:5],1)]})
            combinations.append({"query_prefix":qlabel,"document_prefix":dlabel,"questions":questions})
    result={"model_id":"intfloat/multilingual-e5-small","size":512,"stride":512,
      "comparison":"same weights, same chunks, same six queries, masked mean pooling, normalized vectors",
      "sentence_transformers_source_review":{"version":"5.1.1","runtime_used":False,
        "default_prompts":{"query":"","document":""},
        "source_path":"sources/code/morning-rag2025/references/sentence-transformer-v5.1.1.py",
        "lines":[[188,192],[1021,1040],[2182,2215]],
        "observation":"prompt_name='query' looks up an empty string when no model/user prompt configuration replaces the default"},
      "actual_runtime":{"transformers":metadata.version("transformers"),"torch":torch.__version__,"device":"cpu"},
      "timing_seconds":{"empty_query_embedding":q_seconds,"empty_document_embedding":d_seconds,"total":time.perf_counter()-before},
      "configurations":combinations}
    save_json(OUT/"prefix-comparison.json",result)
    for c in combinations:
        print("PREFIX",repr(c["query_prefix"]),repr(c["document_prefix"]),
          [(q["public_index_zero_based"],q["first_gold_chapter_rank"],q["ranking"][0]["id"]) for q in c["questions"]],flush=True)
if __name__=="__main__":main()
