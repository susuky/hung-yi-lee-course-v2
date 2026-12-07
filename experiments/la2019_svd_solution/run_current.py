from pathlib import Path
import os, json, time
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
os.environ["MKL_NUM_THREADS"]="2"
os.environ["MPLBACKEND"]="Agg"
import numpy as np
from PIL import Image
import utils, todo
HERE=Path(__file__).resolve().parent
os.chdir(HERE)
def load_rgb(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"),dtype=np.uint8).copy()
utils.load_image=load_rgb
original_svd=todo.svd_compress
records=[]
def measured_svd(image,K):
    t=time.perf_counter()
    output=original_svd(image,K)
    records.append(dict(K=int(K),normalized_rmse=float(utils.approx_error(image,output)),minimum=int(output.min()),maximum=int(output.max()),shape=list(output.shape),dtype=str(output.dtype),seconds=time.perf_counter()-t))
    print(json.dumps(records[-1]),flush=True)
    return output
todo.svd_compress=measured_svd
import main
started=time.perf_counter()
main.main()
result=dict(source_main_unchanged=True,source_utils_unchanged=True,compatibility_change="load_image replaced at module import with PIL RGB + np.asarray",todo_change="two SVD/reconstruction lines inserted; original channel min-max and uint8 lines preserved",numpy=np.__version__,shape=[2285,1200,3],records=records,seconds=time.perf_counter()-started)
(HERE/"actual-run.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
print("COMPLETE",json.dumps(result),flush=True)
