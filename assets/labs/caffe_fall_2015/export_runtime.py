from pathlib import Path
import json,re,shutil,subprocess
lab=Path(__file__).resolve().parent
source=lab.parents[2]/".qa/caffe2015-wsl-runtime"
target=lab/"runtime"
target.mkdir(exist_ok=True)
for name in ("source/python/caffe","python-deps"):
    shutil.copytree(source/name,target/name,dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("__pycache__","*.pyc"))
libs=target/"build/lib";libs.mkdir(parents=True,exist_ok=True)
excluded={"libc.so.6","libm.so.6","libpthread.so.0","libdl.so.2","libresolv.so.2","ld-linux-x86-64.so.2","libpython3.10.so.1.0"}
copied=[]
for obj in (source/"build/lib/_caffe.so",source/"build/lib/libcaffe.so",source/"build/tools/caffe"):
    text=subprocess.check_output(["ldd",str(obj)],text=True)
    for line in text.splitlines():
        m=re.match(r"\s*(\S+)\s+=>\s+(/\S+)",line)
        if not m:continue
        soname,path=m.groups()
        if soname in excluded:continue
        destination=libs/soname
        if soname not in copied:
            shutil.copy2(Path(path).resolve(),destination);copied.append(soname)
shutil.copy2((source/"build/lib/_caffe.so").resolve(),target/"source/python/caffe/_caffe.so")
tools=target/"build/tools";tools.mkdir(parents=True,exist_ok=True)
shutil.copy2((source/"build/tools/caffe").resolve(),tools/"caffe")
shutil.copy2(source/"source/LICENSE",target/"CAFFE-LICENSE")
info={"platform":"Ubuntu 22.04 x86_64 / Python 3.10","source_date":"2015-12-14",
      "caffe_numeric_source_changed":False,"cpu_only":True,
      "python_compatibility":"lib2to3; batch padding integer division; Boost python310; modern HDF5 HL link",
      "shared_libraries":sorted(copied),"system_libraries":sorted(excluded),
      "python_packages":"bundled python-deps distribution metadata",
      "original_source":"sources/code/caffe2015-source-2015-12-18",
      "launcher":"caffe_runtime.py","no_qa_path_required":True}
(target/"environment.json").write_text(json.dumps(info,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
sizes={}
for p in target.iterdir():
    if p.is_dir():sizes[p.name]=sum(x.stat().st_size for x in p.rglob("*") if x.is_file())
print(json.dumps({"runtime":str(target),"sizes":sizes,"libraries":len(copied)},ensure_ascii=False),flush=True)
