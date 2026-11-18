"""Download the public Qwen model used by the HW2 notebook, if its files are absent."""
from pathlib import Path
import urllib.request
ROOT=Path(__file__).resolve().parents[1]
MODEL=ROOT/"sources/models/genai2024-hw2-qwen2.5-0.5b-instruct"
FILES=("config.json","generation_config.json","tokenizer.json","tokenizer_config.json",
       "vocab.json","merges.txt","README.md","LICENSE","model.safetensors")
def prepare_model(destination=MODEL):
    destination=Path(destination);destination.mkdir(parents=True,exist_ok=True)
    for name in FILES:
        path=destination/name
        if path.exists():continue
        url="https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/resolve/main/"+name
        request=urllib.request.Request(url,headers={"User-Agent":"Mozilla/5.0"})
        print("Downloading",name,flush=True)
        with urllib.request.urlopen(request,timeout=120) as response,path.open("wb") as f:
            while block:=response.read(1024*1024):f.write(block)
    return destination
if __name__=="__main__":print(prepare_model())
