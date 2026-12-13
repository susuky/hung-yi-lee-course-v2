from pathlib import Path
import sys,json,math
sys.path.insert(0,str(Path(".qa/morning-genaifundamentals2025-python-deps").resolve()))
import sentencepiece as spm
sp=spm.SentencePieceProcessor(model_file="sources/models/morning-genaifundamentals2025-gemma3-tokenizer/tokenizer.model")
rows=[{"id":i,"piece":sp.id_to_piece(i),"decoded":sp.decode([i]),"decoded_length":len(sp.decode([i]))} for i in [0,1,2,3,137,512,2048,4096,10000,20000,60000,80000,46306,237009]]
longest=max(((i,sp.decode([i])) for i in range(sp.get_piece_size())),key=lambda a:len(a[1]))
texts=["作業一","阿姆斯特朗旋風迴旋加速噴氣式阿姆斯特朗砲","皮卡丘源自於哪個動畫作品?","Which anime is Pikachu derived from?","Answer in English only","Answer in English only.","Hello"," Hello","hello","作業 一"]
enc=[{"text":t,"ids":sp.encode(t),"pieces":sp.encode(t,out_type=str),"decoded":sp.decode(sp.encode(t))} for t in texts]
z=[2.,1.,0.,-1.]
def softmax(values):
 a=[math.exp(v-max(values)) for v in values];return [v/sum(a) for v in a]
sampling=[{"temperature":t,"probabilities":softmax([v/t for v in z])} for t in [.5,1.,2.]]
topk=[]
for k in [1,2,4]:
 p=softmax(z[:k])+[0.]*(4-k)
 topk.append({"k":k,"probabilities":p})
out={"source":{"url":"https://storage.googleapis.com/gemma-data/tokenizers/tokenizer_gemma3.model","documentation":"https://gemma-llm.readthedocs.io/en/latest/api/gm/text/Gemma3Tokenizer.html","method":"Google public Gemma3 SentencePiece vocabulary; no neural model weights loaded","sentencepiece_version":spm.__version__},"vocab_size":sp.get_piece_size(),"ids":rows,"longest_decoded":{"id":longest[0],"decoded":longest[1],"length":len(longest[1]),"piece":sp.id_to_piece(longest[0])},"encoding":enc,"toy_logits":z,"sampling":sampling,"top_k":topk,"length_example":{"prompt_tokens":180,"max_length":256,"max_possible_new_tokens":76,"max_new_tokens":100,"max_possible_total_tokens":280}}
p=Path("experiments/output/morning-genaifundamentals2025");p.mkdir(parents=True,exist_ok=True);(p/"mechanics.json").write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding="utf-8")
print(json.dumps(out,ensure_ascii=False,indent=2))
