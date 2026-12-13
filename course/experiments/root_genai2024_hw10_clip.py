"""Score released HW10 images against the original prompts with CLIP."""
from pathlib import Path
import sys,json,time,argparse
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/".qa/root-hw10-441site"),str(ROOT/".qa/root-hw5-438site")]
sys.path.append(str(ROOT/".qa/finetuning-deps"))
import torch,numpy as np,transformers
from PIL import Image
from transformers import CLIPModel,CLIPProcessor
DATA=ROOT/"sources/data/root-genai2024-hw10"
CHECKPOINTS=[1,200,400,600,800,1000]
def run(out=None):
    out=Path(out or ROOT/"experiments/root_genai2024_hw10/clip-default");out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2);start=time.time()
    prompts=(DATA/"Datasets/prompts/validation_prompt.txt").read_text(encoding="utf-8").splitlines()
    prompts=[p for p in prompts if p.strip()]
    probes=["A man in a green hoodie and khaki pants.","A man wears a white shirt and blue blazer.","A man sports a red shirt and denim jacket.","A man sports a blue polo and denim jacket."]
    texts=prompts+probes
    paths=[DATA/f"ta-results/checkpoint-{c}/valid_image_{i}.png" for c in CHECKPOINTS for i in range(3)]
    paths.append(sorted((DATA/"Datasets/Brad").glob("*.jpg"))[0])
    folder=ROOT/"sources/models/root-genai2024-hw10-clip"
    model=CLIPModel.from_pretrained(folder,local_files_only=True).eval()
    processor=CLIPProcessor.from_pretrained(folder,local_files_only=True)
    matrix=[];features=[]
    for offset in range(0,len(paths),3):
        images=[Image.open(p).convert("RGB") for p in paths[offset:offset+3]]
        batch=processor(text=texts,images=images,return_tensors="pt",padding=True)
        with torch.inference_mode():result=model(**batch)
        matrix.extend(result.logits_per_image.cpu().tolist())
        features.extend(result.image_embeds.cpu().tolist())
        print(json.dumps({"processed":min(offset+3,len(paths)),"total":len(paths),"elapsed":round(time.time()-start,2)}),flush=True)
    matrix=np.asarray(matrix,np.float32)
    checkpoints=[]
    for k,c in enumerate(CHECKPOINTS):
        scores=[float(matrix[k*3+i,i]) for i in range(3)]
        checkpoints.append({"checkpoint":c,"matched_scores":scores,"mean_all_three":float(np.mean(scores))})
    result={"versions":{"torch":torch.__version__,"transformers":transformers.__version__,"numpy":np.__version__},"model":"openai/clip-vit-base-patch32","device":"cpu","dtype":"float32","logit_scale":float(model.logit_scale.exp().detach()),"prompts":prompts,"probe_prompts":probes,
        "paths":[p.relative_to(ROOT).as_posix() for p in paths],"logits":matrix.tolist(),"checkpoints":checkpoints,
        "repeated_first_reference_all25_mean":float(matrix[-1,:25].mean()),"repeated_first_reference_all25_scores":matrix[-1,:25].tolist(),"elapsed_seconds":time.time()-start}
    np.savez(out/"clip-matrix.npz",logits=matrix,image_embeddings=np.asarray(features,np.float32))
    (out/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"completed":str(out),"checkpoints":checkpoints,"elapsed_seconds":result["elapsed_seconds"]}),flush=True)
    return result
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path);run(p.parse_args().out)
