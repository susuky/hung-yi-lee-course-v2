from pathlib import Path
import json, urllib.request, time
from huggingface_hub import hf_hub_download
ROOT=(Path(__file__).resolve().parents[1] / 'course')
dest=ROOT.parent / ".qa/models/encodec_24khz"
dest.mkdir(parents=True,exist_ok=True)
with urllib.request.urlopen("https://huggingface.co/api/models/facebook/encodec_24khz",timeout=60) as r:
    meta=json.load(r)
files=[x["rfilename"] for x in meta["siblings"]]
weight="model.safetensors" if "model.safetensors" in files else "pytorch_model.bin"
needed=[x for x in ["config.json","preprocessor_config.json",weight] if x in files]
for name in needed:
    print("Downloading",name,flush=True)
    path=hf_hub_download("facebook/encodec_24khz",name,local_dir=str(dest))
    print("Saved",name,Path(path).stat().st_size,flush=True)
record={"repository":"facebook/encodec_24khz","url":"https://huggingface.co/facebook/encodec_24khz","local_directory":str(dest.relative_to(ROOT)).replace(chr(92),"/"),"files":[{"name":n,"bytes":(dest/n).stat().st_size} for n in needed],"purpose":"Actual 24 kHz mono neural codec encode/decode experiment, no training."}
(ROOT/"sources/notes/speech-encodec-acquisition.json").write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding="utf-8")
print("Model acquisition completed.",flush=True)
