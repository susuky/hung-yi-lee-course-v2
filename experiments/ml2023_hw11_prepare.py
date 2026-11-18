from pathlib import Path
import urllib.request,json,zipfile,random
root=Path(__file__).resolve().parents[1]; out=root/'sources/data/ml2023-hw11';out.mkdir(parents=True,exist_ok=True)
url='https://github.com/redxouls/ml2020spring-hw11-dataset/releases/download/v1.0.0/real_or_drawing.zip'
zpath=out/'real_or_drawing.zip'
if not zpath.exists():
 print('download',flush=True);urllib.request.urlretrieve(url,zpath)
rng=random.Random(2023);rows=[]
with zipfile.ZipFile(zpath) as z:
 for c in range(10):
  names=sorted([n for n in z.namelist() if n.startswith(f'real_or_drawing/train_data/{c}/') and n.endswith('.bmp')]);chosen=rng.sample(names,60)
  for i,n in enumerate(chosen):
   dest=out/n;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(z.read(n));rows.append({'id':int(Path(n).stem),'domain':'source','label':c,'split':'train' if i<50 else 'valid','path':dest.relative_to(root).as_posix()})
 names=sorted([n for n in z.namelist() if n.startswith('real_or_drawing/test_data/0/') and n.endswith('.bmp')])
 for n in sorted(rng.sample(names,500)):
  dest=out/n;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(z.read(n));rows.append({'id':int(Path(n).stem),'domain':'target','label':None,'split':'target','path':dest.relative_to(root).as_posix()})
manifest={'url':url,'archive':zpath.relative_to(root).as_posix(),'seed':2023,'source_train':500,'source_valid':100,'target_unlabeled':500,'rows':rows}
(out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps({k:v for k,v in manifest.items() if k!='rows'}),flush=True)
