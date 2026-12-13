"""Run both HW0 tasks on the retained original inputs."""
from pathlib import Path
import json
import argparse
import numpy as np
from PIL import Image
from q1 import sorted_column,write_answer
from q2 import rotate_image

ROOT=Path(__file__).resolve().parents[3]
LAB=Path(__file__).resolve().parent

def run(data_path=None,image_path=None,output_dir=None,column=3):
    data_path=Path(data_path) if data_path else ROOT/"sources/data/ml2016-hw0/hw0_data.dat"
    image_path=Path(image_path) if image_path else ROOT/"sources/data/ml2016-hw0/Lena.png"
    out=Path(output_dir) if output_dir else LAB/"original-output"
    out.mkdir(parents=True,exist_ok=True)
    answers=out/"answers";answers.mkdir(exist_ok=True)
    matrix=np.loadtxt(data_path,ndmin=2)
    records=[]
    for j in range(matrix.shape[1]):
        values=sorted_column(data_path,j)
        text=write_answer(values,answers/f"column-{j:02d}.txt")
        order=sorted(range(len(matrix)),key=lambda i:float(matrix[i,j]))
        distinct,counts=np.unique(matrix[:,j],return_counts=True)
        records.append({"column":j,"count":len(values),"min":values[0],"max":values[-1],
                        "unique_count":len(distinct),"first_original":matrix[:10,j].tolist(),
                        "first_sorted":values[:10],"last_sorted":values[-10:],
                        "original_descending_pairs":int(np.sum(np.diff(matrix[:,j])<0)),
                        "sorted_descending_pairs":int(np.sum(np.diff(values)<0)),
                        "first_sorted_row_indices":order[:10],
                        "duplicate_values":[{"value":float(v),"count":int(c)}
                                            for v,c in zip(distinct,counts) if c>1],
                        "commas":text.count(","),"lines":len(text.splitlines())})
    chosen=sorted_column(data_path,column)
    write_answer(chosen,out/"ans1.txt")
    rotate_image(image_path,out/"ans2.png")
    with Image.open(image_path) as im:
        original=np.array(im);mode=im.mode;size=list(im.size)
    with Image.open(out/"ans2.png") as im:rotated=np.array(im);output_mode=im.mode
    h,w=original.shape[:2]
    points=[(0,0),(0,w-1),(h-1,0),(h-1,w-1),(h//4,w*3//5),(h//2,w//2)]
    point_values=[]
    for r,c in points:
        target=[h-1-r,w-1-c]
        point_values.append({"input_rc":[r,c],"output_rc":target,
                            "input_value":np.asarray(original[r,c]).tolist(),
                            "output_value":np.asarray(rotated[target[0],target[1]]).tolist()})
    np.savez_compressed(out/"arrays.npz",matrix=matrix,sorted_columns=np.sort(matrix,axis=0),
                        original_pixels=original,rotated_pixels=rotated)
    result={"input":{"data_path":str(data_path),"image_path":str(image_path),
                     "matrix_shape":list(matrix.shape),"image_mode":mode,"image_size_wh":size},
            "chosen_column":column,"first_three_rows":matrix[:3].tolist(),"columns":records,
            "image":{"output_mode":output_mode,"output_shape":list(rotated.shape),
                     "pixel_count":h*w,"channel_value_count":int(original.size),
                     "value_min":int(original.min()),"value_max":int(original.max()),
                     "sum_before":int(original.astype(np.int64).sum()),
                     "sum_after":int(rotated.astype(np.int64).sum()),
                     "rotation_matches_spatial_indexing":bool(np.array_equal(rotated,original[::-1,::-1])),
                     "twice_returns_original":bool(np.array_equal(rotated[::-1,::-1],original)),
                     "histogram_before":np.bincount(original.ravel(),minlength=256).tolist(),
                     "histogram_after":np.bincount(rotated.ravel(),minlength=256).tolist(),
                     "points":point_values}}
    (out/"original-results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--column",type=int,default=3)
    args=p.parse_args()
    r=run(column=args.column)
    print(json.dumps({"matrix":r["input"]["matrix_shape"],"column":r["chosen_column"],
                      "selected":r["columns"][r["chosen_column"]],"image":{k:v for k,v in r["image"].items()
                      if not k.startswith("histogram")}},ensure_ascii=False))
