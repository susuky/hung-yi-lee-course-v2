from pathlib import Path
import sys,json
sys.path[:0]=[str(Path(p).resolve()) for p in [".qa/morning-genaifundamentals2025-python-deps",".qa/morning-transformer2026-python-deps",".qa/finetuning-deps",".qa/morning-forgetting2026-python-deps"]]
from transformers import GemmaTokenizer,GemmaTokenizerFast
import transformers
p="sources/models/morning-genaifundamentals2025-gemma3-tokenizer/tokenizer.model"
slow=GemmaTokenizer(vocab_file=p)
fast=GemmaTokenizerFast(vocab_file=p,from_slow=True)
d={"transformers_version":transformers.__version__,"source":"Google public Gemma3 SentencePiece file loaded through Transformers GemmaTokenizer and converted fast tokenizer","result":[]}
for name,t in [("slow",slow),("fast",fast)]:
 rows=[{"id":i,"decoded":t.decode([i]),"length":len(t.decode([i]))} for i in [0,1,2,3,137,20000,10000,60000,80000]]
 best=max(((i,t.decode([i])) for i in range(t.vocab_size)),key=lambda x:len(x[1]))
 d["result"].append({"kind":name,"vocab_size":t.vocab_size,"len":len(t),"add_bos_token":t.add_bos_token,"encoded_default":t.encode("作業一"),"encoded_content":t.encode("作業一",add_special_tokens=False),"rows":rows,"longest":{"id":best[0],"text":best[1],"length":len(best[1])}})
Path("experiments/output/morning-genaifundamentals2025/transformers-tokenizer.json").write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding="utf-8")
print(json.dumps(d,ensure_ascii=False,indent=2))
