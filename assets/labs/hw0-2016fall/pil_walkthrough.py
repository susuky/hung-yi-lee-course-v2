"""Execute the original PIL reference's read/write operations."""
from pathlib import Path
import json
import warnings
import numpy as np
import PIL
from PIL import Image
ROOT=Path(__file__).resolve().parents[3]
LAB=Path(__file__).resolve().parent

def run(output_dir=None):
    out=Path(output_dir) if output_dir else LAB/"pil-output"
    out.mkdir(parents=True,exist_ok=True)
    with Image.open(ROOT/"sources/data/ml2016-hw0/Lena.png") as im:
        width,height=im.size
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            flat=list(im.getdata())
        matrix=np.array(im)
        original={"size_wh":[width,height],"mode":im.mode,
                  "getdata_length":len(flat),"getdata_first12":flat[:12],
                  "getdata_row1_first4":flat[width:width+4],
                  "array_shape":list(matrix.shape),"array_dtype":str(matrix.dtype),
                  "array_row0_first12":matrix[0,:12].tolist(),
                  "getpixel_xy_307_128":im.getpixel((307,128)),
                  "array_rc_128_307":int(matrix[128,307]),
                  "flat_index_for_xy_307_128":128*width+307,
                  "getdata_at_that_index":flat[128*width+307],
                  "warnings":[str(x.message) for x in caught]}
    colors=[[(255,0,0),(0,255,0),(0,0,255)],
            [(255,255,0),(0,255,255),(255,0,255)]]
    made=Image.new("RGB",(3,2),"white")
    before=np.array(made)
    for y,row in enumerate(colors):
        for x,rgb in enumerate(row):
            made.putpixel((x,y),rgb)
    made.save(out/"created-rgb.png")
    with Image.open(out/"created-rgb.png") as reopened:
        created={"size_wh":list(reopened.size),"mode":reopened.mode,
                 "before_pixels":before.tolist(),"after_pixels":np.array(reopened).tolist(),
                 "getpixel_xy_2_1":list(reopened.getpixel((2,1)))}
    grayscale=Image.new("L",(3,2),255)
    grayscale.putpixel((1,0),1)
    grayscale.save(out/"created-gray.png")
    dark=Image.new("RGB",(4,1),"white")
    for x,c in enumerate([(0,0,0),(1,1,0),(255,255,0),(255,255,255)]):
        dark.putpixel((x,0),c)
    dark.save(out/"rgb-value-scale.png")
    rgba=Image.new("RGBA",(2,2),(0,0,0,0))
    rgba.putpixel((0,0),(255,0,0,255))
    rgba.putpixel((1,0),(0,255,0,128))
    rgba.putpixel((0,1),(0,0,255,64))
    rgba.putpixel((1,1),(255,255,0,0))
    rgba.transpose(Image.Transpose.ROTATE_180).save(out/"rotated-rgba.png")
    with Image.open(out/"rotated-rgba.png") as im:rotated=np.array(im)
    result={"pillow_version":PIL.__version__,"original_reading":original,"created_rgb":created,
            "created_gray":{"mode":grayscale.mode,"pixels":np.array(grayscale).tolist(),"pixel_xy_1_0":grayscale.getpixel((1,0))},
            "rgb_scale":{"pixels":np.array(dark).tolist(),"range_per_channel":[0,255]},
            "rgba":{"input":np.array(rgba).tolist(),"rotated":rotated.tolist(),"output_mode":"RGBA"}}
    (out/"pil-results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    return result

if __name__=="__main__":
    print(json.dumps(run(),ensure_ascii=False))
