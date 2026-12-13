"""HW0 teaching examples. Edit a function's inputs and rerun main()."""
from pathlib import Path
import json
import numpy as np

def whitespace():
    line = "  4.115\t5.020  -7.879   -11.780\n"
    tokens = line.split()
    return {"line_repr": repr(line), "tokens": tokens,
            "numeric_values": [float(x) for x in tokens],
            "literal_space_split": line.split(" "), "count": len(tokens)}

def column_selection():
    rows = [[10, 2, 100, 1], [20, 11, -5, 2], [30, -3, 7, 3],
            [40, 2, 0, 4], [50, 10, 12, 5]]
    column = 1
    values = [row[column] for row in rows]
    order = sorted(range(len(rows)), key=lambda r: values[r])
    return {"rows": rows, "column": column, "values": values,
            "sorted_row_indices": order, "sorted_values": [values[r] for r in order],
            "row_at_same_index": rows[column]}

def numeric_text():
    tokens = ["10", "2", "-3", "0.5", "2", "-10"]
    return {"tokens": tokens, "lexicographic": sorted(tokens),
            "numeric": sorted(float(t) for t in tokens),
            "tokens_sorted_numerically": sorted(tokens, key=float)}

def duplicates():
    values = [0, 0, 1, 2, 3, 4, 5]
    return {"values": values, "sorted": sorted(values),
            "unique_sorted": sorted(set(values)), "original_count": len(values),
            "unique_count": len(set(values)),
            "counts": {str(x): values.count(x) for x in sorted(set(values))}}

def one_line():
    values = [-11.780, -7.209, 2.293, 7.672, 7.672]
    text = ",".join(format(x, ".12g") for x in values) + "\n"
    return {"values": values, "text": text, "text_repr": repr(text),
            "comma_count": text.count(","), "line_count": len(text.splitlines()),
            "parsed": [float(x) for x in text.strip().split(",")],
            "python_list_text": str(values),
            "vertical_text": "\n".join(str(x) for x in values) + "\n"}

def rotation_matrix():
    a = np.arange(1, 13, dtype=np.uint8).reshape(3, 4)
    up_down = a[::-1, :]
    left_right = a[:, ::-1]
    both = a[::-1, ::-1]
    return {"input": a.tolist(), "shape": list(a.shape),
            "up_down": up_down.tolist(), "left_right": left_right.tolist(),
            "rotate180": both.tolist(), "twice": both[::-1, ::-1].tolist(),
            "transpose": a.T.tolist(), "transpose_shape": list(a.T.shape),
            "rotate90_ccw": np.rot90(a).tolist()}

def coordinate_mapping():
    height, width = 512, 512
    points = [(0,0), (0,511), (511,0), (511,511), (127,300), (256,256)]
    rows = []
    for r,c in points:
        rr,cc = height-1-r, width-1-c
        rows.append({"input_rc":[r,c], "output_rc":[rr,cc],
                     "input_pillow_xy":[c,r], "output_pillow_xy":[cc,rr],
                     "twice_rc":[height-1-rr,width-1-cc]})
    return {"height":height,"width":width,"points":rows}

def color_channels():
    rgb=np.array([[[255,0,0],[0,255,0],[0,0,255]],
                  [[255,255,0],[0,255,255],[255,0,255]]],dtype=np.uint8)
    alpha=np.array([[0,64,128],[192,224,255]],dtype=np.uint8)
    rgba=np.dstack([rgb,alpha])
    return {"rgb":rgb.tolist(),"rgb_shape":list(rgb.shape),
            "rotated_rgb":rgb[::-1,::-1,:].tolist(),
            "all_axes_flipped_rgb":np.flip(rgb).tolist(),
            "rgba":rgba.tolist(),"rotated_rgba":rgba[::-1,::-1,:].tolist(),
            "alpha_rotated":alpha[::-1,::-1].tolist()}

def odd_and_even():
    odd=np.arange(15).reshape(3,5)
    even=np.arange(16).reshape(4,4)
    return {"odd":odd.tolist(),"odd_rotated":odd[::-1,::-1].tolist(),
            "odd_center_rc":[1,2],"odd_center_value":int(odd[1,2]),
            "odd_center_after":int(odd[::-1,::-1][1,2]),
            "even":even.tolist(),"even_rotated":even[::-1,::-1].tolist(),
            "even_fixed_positions":[[r,c] for r in range(4) for c in range(4)
                                    if [r,c]==[3-r,3-c]]}

def flattened_pixels():
    a=np.arange(1,13).reshape(3,4)
    rgb=np.arange(18).reshape(2,3,3)
    h,w,c=rgb.shape
    return {"gray":a.tolist(),"flat_c":a.ravel().tolist(),
            "gray_reversed_flat":a.ravel()[::-1].reshape(a.shape).tolist(),
            "rgb":rgb.tolist(),
            "rgb_wrong_flat_reverse":rgb.ravel()[::-1].reshape(rgb.shape).tolist(),
            "rgb_grouped_pixels_reverse":rgb.reshape(h*w,c)[::-1].reshape(rgb.shape).tolist(),
            "rgb_spatial_reverse":rgb[::-1,::-1,:].tolist()}

def all_indices():
    matrix=np.array([[10,11,12,13],[20,21,22,23],[30,31,32,33]])
    return {"matrix":matrix.tolist(),
            "columns":[{"index":j,"ordinal":j+1,"values":matrix[:,j].tolist()}
                       for j in range(matrix.shape[1])],
            "rows":[{"index":i,"values":matrix[i].tolist()} for i in range(matrix.shape[0])]}

def newline_output():
    values=[-3,2,2,10,11]
    body=",".join(map(str,values))
    lf=body+"\n";crlf=body+"\r\n"
    return {"body":body,"lf_bytes":list(lf.encode()),"crlf_bytes":list(crlf.encode()),
            "lf_records":lf.splitlines(),"crlf_records":crlf.splitlines(),
            "value_count":len(values),"comma_count":len(values)-1}

def git_snapshot():
    # A teaching state table; no Git commands or repository changes are performed.
    return {"kind":"conceptual example",
            "versions":{"v1":"sort strings","v2":"sort numeric values"},
            "states":[
             {"action":"edit v1","working":"v1","staging":None,"local_commit":None,"remote":None},
             {"action":"git add q1.py","working":"v1","staging":"v1","local_commit":None,"remote":None},
             {"action":"edit v2","working":"v2","staging":"v1","local_commit":None,"remote":None},
             {"action":"git commit (without another add)","working":"v2","staging":"v1","local_commit":"v1","remote":None},
             {"action":"git add q1.py; git commit","working":"v2","staging":"v2","local_commit":"v2","remote":None},
             {"action":"git push","working":"v2","staging":"v2","local_commit":"v2","remote":"v2"}]}

def main(output_dir=None):
    functions=[whitespace,column_selection,numeric_text,duplicates,one_line,
               rotation_matrix,coordinate_mapping,color_channels,odd_and_even,
               flattened_pixels,all_indices,newline_output,git_snapshot]
    result={"description":"Author-created worked examples for ML2016 Fall HW0",
            "groups":{f.__name__:f() for f in functions}}
    target=Path(output_dir) if output_dir else Path(__file__).resolve().parent
    target.mkdir(parents=True,exist_ok=True)
    (target/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    return result

if __name__=="__main__":
    r=main()
    print(json.dumps({"groups":list(r["groups"]),"count":len(r["groups"])},ensure_ascii=False))
