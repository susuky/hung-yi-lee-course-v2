"""Download the public HW2 data and E5-small checkpoint used by run_retrieval.py."""
from pathlib import Path
import urllib.request, shutil
ROOT=Path(__file__).resolve().parent
def download(url,target):
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():
        print("Already present:",target.name)
        return
    print("Downloading:",target.name,flush=True)
    with urllib.request.urlopen(url,timeout=120) as response, target.open("wb") as output:
        shutil.copyfileobj(response,output)
for name in ["test_public.jsonl","test_private.jsonl","hongloumeng_fulltext.txt"]:
    download("https://www.csie.ntu.edu.tw/~b10902031/"+name,ROOT/"data"/name)
for name in ["config.json","tokenizer_config.json","special_tokens_map.json",
             "tokenizer.json","sentencepiece.bpe.model","sentence_bert_config.json",
             "modules.json","1_Pooling/config.json","model.safetensors"]:
    download("https://huggingface.co/intfloat/multilingual-e5-small/resolve/main/"+name,
             ROOT/"model-e5-small"/name)
print("Data and E5-small are ready.")
