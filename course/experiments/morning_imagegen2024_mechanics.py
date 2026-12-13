"""Exact small examples for the 2024 image/video generation lesson.

The four-location attention example uses fixed, row-normalized scalar weights.
The frame-score example supplies explicit 2-D features and cosine similarities.
All large attention counts are integers; no large attention matrix is allocated.
"""
from pathlib import Path
import copy
import json
import numpy as np

STAGES = [
    ("Base", 16, 40, 24, 3),
    ("TSR 1", 32, 40, 24, 6),
    ("SSR 1", 32, 80, 48, 6),
    ("SSR 2", 32, 320, 192, 6),
    ("TSR 2", 64, 320, 192, 12),
    ("TSR 3", 128, 320, 192, 24),
    ("SSR 3", 128, 1280, 768, 24),
]

def default_config():
    return {
        "seconds": 60, "fps": 24, "grid_height": 64, "grid_width": 64,
        "spatial_compression": 2, "temporal_compression": 2,
        "values": [1.0, 2.0, 10.0, 20.0],
        "spatial_weights": [[.75,.25,0,0],[.25,.75,0,0],
                            [0,0,.5,.5],[0,0,.1,.9]],
        "temporal_weights": [[.8,0,.2,0],[0,.6,0,.4],
                             [.3,0,.7,0],[0,.2,0,.8]],
        "frame_scores": [.8, .9, 1.0, .9],
        "frame_permutation": [0, 2, 1, 3],
        "interpolation_side": 7, "endpoint_x": [1, 5],
        "zero_conv": {"base_output": 2.0, "condition": 3.0,
                      "target": 5.0, "learning_rate": .1}
    }

def attention_budget(frames, height, width):
    f, h, w = int(frames), int(height), int(width)
    s, n = h * w, f * h * w
    dense, spatial, temporal = n * n, f * s * s, s * f * f
    return {"frames": f, "height": h, "width": w, "positions_per_frame": s,
            "tokens": n, "dense": dense, "spatial": spatial,
            "temporal": temporal, "factorized": spatial + temporal,
            "dense_over_factorized": dense / (spatial + temporal)}

def budgets(c):
    # Follow-along inputs use integer frame counts and divisible compression sizes.
    f = int(c["seconds"] * c["fps"])
    h, w = int(c["grid_height"]), int(c["grid_width"])
    base = attention_budget(f, h, w)
    cs, ct = c["spatial_compression"], c["temporal_compression"]
    cases = [("原網格",1,1), ("只縮空間",cs,1),
             ("只縮時間",1,ct), ("一起縮小",cs,ct)]
    compressed = []
    for name, spatial_stride, temporal_stride in cases:
        b = attention_budget(f // temporal_stride,
                             h // spatial_stride, w // spatial_stride)
        b.update(name=name, spatial_stride=spatial_stride,
                 temporal_stride=temporal_stride,
                 token_reduction=base["tokens"] / b["tokens"],
                 dense_reduction=base["dense"] / b["dense"],
                 factorized_reduction=base["factorized"] / b["factorized"])
        compressed.append(b)
    curve = []
    for nf in sorted({max(1, round(f*q)) for q in [1/60,1/30,1/12,1/6,1/2,1]}):
        b = attention_budget(nf, h, w)
        b["seconds"] = nf / c["fps"]
        curve.append(b)
    return {"base":base, "compression":compressed, "duration_curve":curve}

def attention_example(c):
    s = np.array(c["spatial_weights"], dtype=float)
    t = np.array(c["temporal_weights"], dtype=float)
    x = np.array(c["values"], dtype=float)
    ts, st = t @ s, s @ t
    return {
        "location_order": ["t0,p0","t0,p1","t1,p0","t1,p1"],
        "values":x.tolist(), "spatial":s.tolist(), "temporal":t.tolist(),
        "spatial_then_temporal":ts.tolist(),
        "temporal_then_spatial":st.tolist(),
        "after_spatial":(s@x).tolist(),
        "after_temporal":(t@x).tolist(),
        "output_spatial_then_temporal":(ts@x).tolist(),
        "output_temporal_then_spatial":(st@x).tolist(),
        "output_difference":(ts@x-st@x).tolist(),
        "cross_path":{"query":"t1,p0","source":"t0,p1",
                      "intermediate":"t0,p0",
                      "spatial_weight":float(s[0,1]),
                      "temporal_weight":float(t[2,0]),
                      "combined_weight":float(ts[2,1]),
                      "source_value":float(x[1]),
                      "contribution":float(ts[2,1]*x[1])},
        "nonzero_counts":{"spatial":int(np.count_nonzero(s)),
                          "temporal":int(np.count_nonzero(t)),
                          "composed":int(np.count_nonzero(ts))}
    }

def frame_order_example(c):
    scores=np.array(c["frame_scores"], dtype=float)
    text=np.array([1.,0.])
    features=np.column_stack([scores,np.sqrt(1-scores**2)])
    positions=np.arange(len(scores),dtype=float)
    orders=[("依序前進",list(range(len(scores)))),
            ("改動播放順序",c["frame_permutation"])]
    rows=[]
    for name, order in orders:
        index=np.array(order,dtype=int)
        p=positions[index]
        cosine=features[index]@text
        velocity=np.diff(p)
        acceleration=np.diff(velocity)
        rows.append({"name":name, "order":order,
                     "positions":p.tolist(),"cosines":cosine.tolist(),
                     "mean_cosine":float(cosine.mean()),
                     "velocity":velocity.tolist(),
                     "acceleration":acceleration.tolist(),
                     "backward_steps":int(np.sum(velocity<0)),
                     "mean_squared_acceleration":float(np.mean(acceleration**2))})
    return {"text_feature":text.tolist(), "image_features":features.tolist(),
            "feature_definition":"explicit hand-specified unit vectors, no CLIP checkpoint",
            "sequences":rows}

def cascade_example():
    rows=[]
    for name,f,w,h,fps in STAGES:
        rows.append({"name":name,"frames":f,"width":w,"height":h,"fps":fps,
                     "playback_seconds":f/fps,"pixel_positions":f*w*h})
    for k,row in enumerate(rows):
        row["volume_ratio_to_previous"]=1 if k==0 else (
            row["pixel_positions"]/rows[k-1]["pixel_positions"])
    return {"stages":rows,"final_over_base":rows[-1]["pixel_positions"]/rows[0]["pixel_positions"],
            "sum_pixel_positions":sum(r["pixel_positions"] for r in rows)}

def interpolation_example(c):
    side=int(c["interpolation_side"])
    left,right=map(int,c["endpoint_x"])
    mid=(left+right)//2
    y=side//2
    a=np.zeros((side,side));a[y,left]=1
    b=np.zeros((side,side));b[y,right]=1
    target=np.zeros((side,side));target[y,mid]=1
    blend=(a+b)/2
    def stats(v):
        return {"peak":float(v.max()),"total_intensity":float(v.sum()),
                "nonzero_positions":int(np.count_nonzero(v)),
                "mse_to_constant_speed_midpoint":float(np.mean((v-target)**2))}
    return {"side":side,"row":y,"endpoint_x":[left,right],"midpoint_x":mid,
            "endpoint_a":a.tolist(),"endpoint_b":b.tolist(),
            "pixel_blend":blend.tolist(),"constant_speed_midpoint":target.tolist(),
            "blend":stats(blend),"hold_first_frame":stats(a),"motion_midpoint":stats(target)}

def zero_conv_example(c):
    z=c["zero_conv"]
    base,h,target,rate=(float(z[k]) for k in
        ["base_output","condition","target","learning_rate"])
    w=0.
    pred=base+w*h
    grad_w=(pred-target)*h
    grad_h=(pred-target)*w
    updated=w-rate*grad_w
    return {**z, "initial_weight":w, "initial_output":pred,
            "initial_loss":.5*(pred-target)**2, "gradient_output_weight":grad_w,
            "gradient_condition_at_initial_step":grad_h,
            "updated_weight":updated, "updated_output":base+updated*h,
            "updated_loss":.5*(base+updated*h-target)**2}

def compute(config=None):
    c=copy.deepcopy(default_config() if config is None else config)
    return {"config":c, "budget":budgets(c), "attention":attention_example(c),
            "frame_order":frame_order_example(c), "cascade":cascade_example(),
            "interpolation":interpolation_example(c),"zero_conv":zero_conv_example(c)}

def run(config=None, output_dir=None, figure_dir=None):
    root=Path(__file__).resolve().parents[1]
    out=Path(output_dir or root/"experiments/morning_imagegen2024")
    figs=Path(figure_dir or root/"assets/experiments/morning-imagegen2024")
    out.mkdir(parents=True,exist_ok=True)
    figs.mkdir(parents=True,exist_ok=True)
    result=compute(config)
    from morning_imagegen2024_plot import render_all
    paths=render_all(result,figs)
    result["figures"]={k:str(v.relative_to(root) if v.is_relative_to(root) else v).replace("\\","/") for k,v in paths.items()}
    (out/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    return result

if __name__=="__main__":
    result=run()
    print(json.dumps({"budget":result["budget"]["base"],
                      "outputs":result["attention"]["output_spatial_then_temporal"],
                      "figures":list(result["figures"])},ensure_ascii=False))
