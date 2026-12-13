"""Generate the 1,000 JPG package from a morning_gan2022_report checkpoint."""
import argparse,json,tarfile
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from morning_gan2022_report import Generator,save_grid
ROOT=Path(__file__).resolve().parents[1]
def run(args):
    torch.set_num_threads(2)
    device=torch.device(args.device)
    checkpoint=torch.load(ROOT/args.checkpoint,map_location=device,weights_only=True)
    config=checkpoint["config"]
    model=Generator(config["z_dim"],config["feature_dim"]).to(device)
    model.load_state_dict(checkpoint["G"]);model.eval()
    out=ROOT/args.out;out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):
        raise ValueError("Choose an empty output directory with --out.")
    rng=torch.Generator().manual_seed(args.seed)
    z=torch.randn(args.count,config["z_dim"],generator=rng)
    image_id=1
    with torch.no_grad():
        for part in z.split(args.batch_size):
            samples=model(part.to(device))
            pixels=((samples.cpu().clamp(-1,1)+1)*127.5).round().byte()
            for row in pixels:
                image=Image.fromarray(row.permute(1,2,0).numpy())
                image.save(out/f"{image_id}.jpg",quality=90)
                image_id+=1
    archive=out.parent/f"{out.name}.tgz"
    with tarfile.open(archive,"w:gz") as package:
        for i in range(1,args.count+1):
            package.add(out/f"{i}.jpg",arcname=f"{i}.jpg")
    with tarfile.open(archive,"r:gz") as package:
        names=package.getnames()
    canvas=Image.new("RGB",(512,256),"white")
    for i in range(min(32,args.count)):
        with Image.open(out/f"{i+1}.jpg") as image:
            canvas.paste(image,((i%8)*64,(i//8)*64))
    preview=ROOT/'assets/experiments/morning-gan2022/submission-first-32.webp'
    canvas.save(preview,quality=95)
    first=Image.open(out/'1.jpg')
    result={"checkpoint":args.checkpoint,"device":str(device),"seed":args.seed,
            "generated":args.count,"batch_size":args.batch_size,
            "archive":str(archive.relative_to(ROOT)).replace("\\","/"),
            "archive_bytes":archive.stat().st_size,"archive_members":len(names),
            "first_member":names[0],"last_member":names[-1],
            "members_at_root":all("/" not in n and "\\" not in n for n in names),
            "first_image_size":list(first.size),"first_image_mode":first.mode,
            "preview":str(preview.relative_to(ROOT)).replace("\\","/")}
    first.close()
    (out.parent/'morning-gan2022-generation.json').write_text(
        json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",default="experiments/output/morning-gan2022/gp-10-last.pt")
    p.add_argument("--out",default="experiments/output/morning-gan2022-images")
    p.add_argument("--count",type=int,default=1000)
    p.add_argument("--batch-size",type=int,default=32)
    p.add_argument("--seed",type=int,default=6060)
    p.add_argument("--device",default="cpu")
    run(p.parse_args())
