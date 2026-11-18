"""Recompute HW10 face metrics with the released DeepFace 0.0.92 pipeline."""
from pathlib import Path
import os,json,time,argparse,tempfile,shutil
ROOT=Path(__file__).resolve().parents[1]
os.environ["TF_USE_LEGACY_KERAS"]="1"
os.environ["TF_CPP_MIN_LOG_LEVEL"]="2"
os.environ["TF_NUM_INTRAOP_THREADS"]="2"
os.environ["TF_NUM_INTEROP_THREADS"]="1"
os.environ["DEEPFACE_HOME"]=str(ROOT/"sources/models/root-genai2024-hw10-face")
import numpy as np
import cv2,tensorflow as tf
from deepface import DeepFace
import deepface
cv2.setNumThreads(2)
DATA=ROOT/"sources/data/root-genai2024-hw10"
CHECKPOINTS=[1,200,400,600,800,1000]
def _run(out=None):
    out=Path(out or ROOT/"experiments/root_genai2024_hw10/face-default")
    out.mkdir(parents=True,exist_ok=True)
    start=time.time()
    paths=sorted((DATA/"Datasets/Brad").glob("*.jpg"))
    paths += [DATA/f"ta-results/checkpoint-{c}/valid_image_{i}.png" for c in CHECKPOINTS for i in range(3)]
    records=[];embeddings=[]
    for i,path in enumerate(paths):
        objects=DeepFace.represent(cv2.imdecode(np.frombuffer(path.read_bytes(),dtype=np.uint8),cv2.IMREAD_COLOR),detector_backend="ssd",model_name="GhostFaceNet",enforce_detection=False)
        first=objects[0] if objects else None
        records.append({"path":path.relative_to(ROOT).as_posix(),"faces":len(objects),"face_confidence":None if first is None else float(first["face_confidence"]),"facial_area":None if first is None else first["facial_area"]})
        embeddings.append(np.full(512,np.nan,dtype=np.float32) if first is None else np.asarray(first["embedding"],dtype=np.float32))
        if (i+1)%10==0 or i+1==len(paths):
            print(json.dumps({"processed":i+1,"total":len(paths),"elapsed":round(time.time()-start,2)}),flush=True)
    embeddings=np.asarray(embeddings,np.float32)
    normalized=embeddings/np.linalg.norm(embeddings,axis=1,keepdims=True)
    refs=normalized[:100];generated=normalized[100:]
    distance=np.sqrt(np.maximum(((generated[:,None,:]-refs[None,:,:])**2).sum(axis=2),0))
    self_distance=np.sqrt(np.maximum(((refs[:,None,:]-refs[None,:,:])**2).sum(axis=2),0))
    checkpoints=[]
    for j,c in enumerate(CHECKPOINTS):
        indices=list(range(j*3,j*3+3))
        valid=[i for i in indices if records[100+i]["faces"] and records[100+i]["face_confidence"]!=0]
        checkpoints.append({"checkpoint":c,"images":3,"valid":len(valid),"faceless":3-len(valid),"pair_count":100*len(valid),"face_distance":float(distance[valid].mean()) if valid else 0.0,
            "individual_mean_distance":[float(distance[i].mean()) for i in indices],"valid_indices":valid})
    rowmeans=self_distance.mean(axis=1)
    result={"versions":{"deepface":deepface.__version__,"tensorflow":tf.__version__,"opencv":cv2.__version__,"numpy":np.__version__},
        "detector":"ssd","recognizer":"GhostFaceNet","enforce_detection":False,"align":True,"normalization":"base","dtype":"float32",
        "references":100,"reference_zero_confidence":[r for r in records[:100] if r["face_confidence"]==0],
        "multiple_faces":[r for r in records if r["faces"]>1],"records":records,"checkpoints":checkpoints,
        "reference_pair_mean":float(self_distance.mean()),"repeated_single_reference":{"best_index":int(rowmeans.argmin()),"best_path":records[int(rowmeans.argmin())]["path"],"best_mean_distance":float(rowmeans.min()),"worst_index":int(rowmeans.argmax()),"worst_mean_distance":float(rowmeans.max()),"first_mean_distance":float(rowmeans[0])},
        "elapsed_seconds":time.time()-start}
    np.savez(out/"embeddings-and-distances.npz",embeddings=embeddings,normalized=normalized,distance_to_references=distance,reference_distances=self_distance)
    (out/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"completed":str(out),"checkpoints":checkpoints,"elapsed_seconds":result["elapsed_seconds"]}),flush=True)
    return result

def run(out=None):
    # OpenCV's Windows filename loader cannot open this project's Chinese path.
    # Use ordinary temporary paths for the unchanged model files and eye cascades.
    from deepface.detectors import OpenCv
    original_path_method=OpenCv.OpenCvClient._OpenCvClient__get_opencv_path
    source_weights=ROOT/"sources/models/root-genai2024-hw10-face/.deepface/weights"
    with tempfile.TemporaryDirectory(prefix="hw10-face-") as temp:
        temp=Path(temp);target=temp/".deepface/weights";target.mkdir(parents=True)
        for path in source_weights.iterdir():shutil.copyfile(path,target/path.name)
        cascades=temp/"cascades";cascades.mkdir()
        for name in ["haarcascade_frontalface_default.xml","haarcascade_eye.xml"]:
            shutil.copyfile(Path(cv2.data.haarcascades)/name,cascades/name)
        os.environ["DEEPFACE_HOME"]=str(temp)
        OpenCv.OpenCvClient._OpenCvClient__get_opencv_path=lambda self:str(cascades)+"/"
        try:
            return _run(out)
        finally:
            OpenCv.OpenCvClient._OpenCvClient__get_opencv_path=original_path_method
            os.environ["DEEPFACE_HOME"]=str(ROOT/"sources/models/root-genai2024-hw10-face")

if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--out",type=Path)
    run(parser.parse_args().out)
