import json,sys
from pathlib import Path
import caffe,numpy,scipy,h5py
from caffe_examples import run_examples
lab=Path(__file__).resolve().parent
r=run_examples(lab/"data.json",lab/"runs/portable-runtime-fixed")
paths=[]
for line in Path("/proc/self/maps").read_text().splitlines():
    if "/" in line:
        x=line[line.index("/"):]
        if "caffe2015-wsl-runtime" in x or "/caffe_fall_2015/runtime/" in x:
            if x not in paths:paths.append(x)
result={"python":sys.version,"caffe_path":caffe.__file__,"numpy":numpy.__version__,"scipy":scipy.__version__,"h5py":h5py.__version__,
 "group_count":r["group_count"],"old_qa_runtime_loaded":[x for x in paths if ".qa/caffe2015-wsl-runtime" in x],"loaded_runtime_libraries":paths}
(lab/"runtime/runtime-check.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
print(json.dumps({"group_count":r["group_count"],"old_qa_runtime_loaded":result["old_qa_runtime_loaded"],"caffe":caffe.__file__},ensure_ascii=False),flush=True)
assert not result["old_qa_runtime_loaded"]
