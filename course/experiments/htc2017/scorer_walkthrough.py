"""HTC 2017: run the original scorers and small, explicit teaching examples."""
from pathlib import Path
import ast, copy, contextlib, io, json, types
import numpy as np

ROOT = Path(__file__).resolve().parent
VENDOR = ROOT / "original"
OUTPUT = ROOT / "outputs"
OUTPUT.mkdir(exist_ok=True)

def load_original(name):
    path = VENDOR / name / "__init__.py"
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    # The original module loads its bundled samples during import. We load these
    # below with portable relative paths; every scoring function stays unchanged.
    tree.body = [n for n in tree.body if not (
        isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)
        and isinstance(n.value.func, ast.Name) and n.value.func.id == "_setup"
    )]
    module = types.ModuleType(name)
    module.__file__ = str(path)
    exec(compile(tree, str(path), "exec"), module.__dict__)
    return module

def load_hand():
    m = load_original("judger_hand")
    base = VENDOR / "judger_hand" / "sample_dataset_hand"
    for group in ["air", "book"]:
        for image in sorted((base / group / "img").glob("*.png")):
            rel = "sample_dataset_hand/" + group + "/img/" + image.name
            m._files.append(rel)
            label = base / group / "label" / image.name.replace("img_", "label_").replace(".png", ".json")
            item = json.loads(label.read_text(encoding="utf-8"))
            for side, box in item["bbox"].items():
                m._gt_all[m._air_or_book(rel) + "-" + side][rel].append(box)
    return m

def hand_lines(m):
    lines = []
    for group, images in m._gt_all.items():
        side = 0 if group.endswith("-L") else 1
        for image, boxes in images.items():
            for box in boxes:
                lines.append([image, *map(int, box), side, .8])
    return lines

def hand_score(lines):
    m = load_hand()
    f = m.get_output_file_object()
    for line in lines:
        f.write((" ".join(map(str, line)) + "\n").encode("ascii"))
    with contextlib.redirect_stdout(io.StringIO()):
        score, error = m.judge()
    return {"score": float(score), "error": error}

def hand_ap(gt, predictions):
    """gt: {image: boxes}; predictions: [image, confidence, x1,y1,x2,y2]."""
    m = load_original("judger_hand")
    records = {image: {"bbox": np.array(boxes, dtype=float), "det": [False] * len(boxes)}
               for image, boxes in gt.items()}
    return float(m._voc_eval(predictions, records))

def medical_samples():
    m = load_original("judger_medical")
    csv_path = VENDOR / "judger_medical" / "sample_dataset" / "sample_ground_truth.csv"
    m._setup("sample_dataset", str(csv_path))
    return dict(m._answers)

def medical_score(gt, predictions):
    m = load_original("judger_medical")
    m._answers = copy.deepcopy(gt)
    m._files = list(gt)
    f = m.get_output_file_object()
    for image in gt:
        boxes = predictions.get(image, [])
        f.write((image + " " + str(len(boxes)) + "\n").encode("ascii"))
        for box in boxes:
            f.write((" ".join(map(str, box)) + "\n").encode("ascii"))
    with contextlib.redirect_stdout(io.StringIO()):
        score, error = m.judge()
    return {"score": float(score), "error": error}

def iou_xyxy_inclusive(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    wh = np.maximum(np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]) + 1, 0)
    area_a = np.prod(a[2:] - a[:2] + 1)
    area_b = np.prod(b[2:] - b[:2] + 1)
    inter = np.prod(wh)
    return float(inter / (area_a + area_b - inter))

def connected_boxes(mask, pixel_width=10, pixel_height=10):
    seen, boxes = set(), []
    for y, x in zip(*np.nonzero(mask)):
        if (y, x) in seen:
            continue
        stack, component = [(int(y), int(x))], []
        seen.add((y, x))
        while stack:
            cy, cx = stack.pop()
            component.append((cy, cx))
            for ny, nx in [(cy-1,cx),(cy+1,cx),(cy,cx-1),(cy,cx+1)]:
                if 0 <= ny < mask.shape[0] and 0 <= nx < mask.shape[1] and mask[ny,nx] and (ny,nx) not in seen:
                    seen.add((ny,nx))
                    stack.append((ny,nx))
        ys, xs = zip(*component)
        boxes.append([min(xs)*pixel_width, min(ys)*pixel_height,
                      (max(xs)-min(xs)+1)*pixel_width, (max(ys)-min(ys)+1)*pixel_height])
    return boxes

def run_examples():
    hand = load_hand()
    perfect = hand_lines(hand)
    swapped = [[*r[:5], 1-r[5], r[6]] for r in perfect]
    book_only = [r for r in perfect if "/book/" in r[0]]
    low_fp = perfect + [[name, 0, 0, 1, 1, side, .1] for name in hand._files for side in [0,1]]
    high_fp = perfect + [[name, 0, 0, 1, 1, side, .9] for name in hand._files for side in [0,1]]
    hand_results = {
        "sample_image_count": len(hand._files),
        "sample_ground_truth_count": len(perfect),
        "perfect": hand_score(perfect),
        "swapped_left_right": hand_score(swapped),
        "book_only": hand_score(book_only),
        "extra_low_confidence_fp": hand_score(low_fp),
        "extra_high_confidence_fp": hand_score(high_fp),
    }
    rec = np.array([1/3, 1/3, 2/3, 2/3, 1.])
    prec = np.array([1., 1/2, 2/3, 1/2, 3/5])
    envelope = np.maximum.accumulate(prec[::-1])[::-1]
    hand_results["slide_pr"] = {
        "tp": [1,0,1,0,1], "confidence": [.9,.8,.7,.6,.5],
        "recall": rec.tolist(), "precision": prec.tolist(),
        "precision_envelope": envelope.tolist(),
        "ap_exact": float(hand._voc_ap(rec,prec)),
        "ap_slide_rounded_precision": (1+.67+.6)/3,
        "ap_rounded_test_input": float(hand._voc_ap(np.array([.33,.33,.67,.67,1.]),np.array([1.,.5,.67,.5,.6]))),
    }
    single = {"one": [[0,0,9,9]]}
    hand_results["boundary_iou_half"] = {
        "gt": [0,0,9,9], "prediction": [0,0,4,9],
        "iou": iou_xyxy_inclusive([0,0,9,9],[0,0,4,9]),
        "ap": hand_ap(single,[["one",.9,0,0,4,9]])
    }
    hand_results["boundary_iou_above_half"] = {
        "gt": [0,0,9,9], "prediction": [0,0,5,9],
        "iou": iou_xyxy_inclusive([0,0,9,9],[0,0,5,9]),
        "ap": hand_ap(single,[["one",.9,0,0,5,9]])
    }
    double = {"one": [[0,0,9,9],[20,0,29,9]]}
    hand_results["duplicate_before_second_tp"] = hand_ap(double,[
        ["one",.95,0,0,9,9],["one",.9,0,0,9,9],["one",.8,20,0,29,9]])
    gt = medical_samples()
    first_only = {image: boxes[:1] for image, boxes in gt.items()}
    extra = {image: boxes + [[boxes[0][0],1,2,3,4]] for image,boxes in gt.items()}
    wrong_class = {image: [["Cardiomegaly", *b[1:]] for b in boxes] for image,boxes in gt.items()}
    medical = {
        "sample_image_count": len(gt), "ground_truth_per_image": {Path(k).name: len(v) for k,v in gt.items()},
        "perfect": medical_score(gt,gt),
        "one_box_per_image": medical_score(gt,first_only),
        "perfect_with_extra_fp": medical_score(gt,extra),
        "wrong_class": medical_score(gt,wrong_class),
        "empty_predictions": medical_score(gt,{}),
        "eleven_boxes": medical_score(gt,{k:[v[0]]*11 for k,v in gt.items()}),
    }
    m = load_original("judger_medical")
    toy_gt = {"case.png": [["Mass",0,0,10,10]]}
    for fraction in [.24,.25,.49,.5,.51,1.]:
        pred = {"case.png": [["Mass",0,0,10,10*fraction]]}
        medical["iou_"+str(fraction)] = {
            "iou": m._IoU(pred["case.png"][0][1:],toy_gt["case.png"][0][1:]),
            **medical_score(toy_gt,pred)}
    two_gt = {"case.png": [["Mass",0,0,10,10],["Mass",2,0,10,10]]}
    shared = {"case.png": [["Mass",0,0,12,10]]}
    medical["one_prediction_matches_two_gt"] = {
        "gt": two_gt["case.png"], "prediction": shared["case.png"],
        "ious": [m._IoU(shared["case.png"][0][1:],b[1:]) for b in two_gt["case.png"]],
        **medical_score(two_gt,shared)}
    logits = np.array([[-2.,-1.,-.5,-1.],[-1.,0.,2.,-.5],[-2.,.5,1.,-1.]])
    probability = 1/(1+np.exp(-logits.max()))
    positive_gradient = np.zeros_like(logits)
    positive_gradient.flat[np.argmax(logits)] = probability-1
    negative_gradient = np.zeros_like(logits)
    negative_gradient.flat[np.argmax(logits)] = probability
    dense = np.zeros((8,10),float) + .1
    dense[2:5,2:5] = np.array([[.65,.75,.65],[.8,.95,.8],[.65,.75,.65]])
    dense[4:6,7:9] = np.array([[.7,.9],[.7,.7]])
    threshold_cases = {}
    dense_gt = {"toy.png":[["Mass",20,20,30,30],["Mass",70,40,20,20]]}
    for threshold in [.6,.8,.9]:
        boxes = connected_boxes(dense >= threshold)
        pred = {"toy.png":[["Mass",*box] for box in boxes]}
        threshold_cases[str(threshold)] = {"boxes_xywh":boxes,**medical_score(dense_gt,pred)}
    weak = {
        "logits":logits.tolist(),"max_logit":float(logits.max()),
        "positive_probability":float(probability),"positive_loss":float(np.logaddexp(0,-logits.max())),
        "positive_gradient":positive_gradient.tolist(),"negative_gradient":negative_gradient.tolist(),
        "teaching_score_map":dense.tolist(),"teaching_ground_truth_xywh":[b[1:] for b in dense_gt["toy.png"]],
        "threshold_cases":threshold_cases}
    results = {"hand":hand_results,"medical":medical,"weak_pooling":weak}
    (OUTPUT/"results.json").write_text(json.dumps(results,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    return results

def make_plots(results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from PIL import Image
    plt.rcParams.update({"font.size":11,"axes.spines.top":False,"axes.spines.right":False})
    created = []
    def save(fig,name):
        fig.savefig(OUTPUT/(name+".png"),dpi=160,bbox_inches="tight",facecolor="white")
        plt.close(fig)
        with Image.open(OUTPUT/(name+".png")) as im:
            im.convert("RGB").save(OUTPUT/(name+".webp"),quality=92)
        created.append(name+".webp")
    h=results["hand"]; p=h["slide_pr"]
    fig,ax=plt.subplots(figsize=(8,4.6))
    ax.plot(p["recall"],p["precision"],"o--",color="#939ca5",label="Raw precision")
    ax.step([0,1/3,2/3,1],[1,2/3,3/5,3/5],where="post",color="#265bba",linewidth=2,label="Precision envelope")
    ax.bar([1/6,1/2,5/6],[1,2/3,3/5],width=1/3,alpha=.16,color="#265bba",align="center")
    ax.set(xlabel="Recall",ylabel="Precision",xlim=(-.02,1.03),ylim=(0,1.1),
           title="Three true positives: AP = (1 + 2/3 + 3/5) / 3 = 0.755556")
    ax.legend(loc="lower left");save(fig,"hand-pr")
    names=["Perfect","Left/right swapped","Book only","Extra FP, low score","Extra FP, high score"]
    vals=[h[k]["score"] for k in ["perfect","swapped_left_right","book_only","extra_low_confidence_fp","extra_high_confidence_fp"]]
    fig,ax=plt.subplots(figsize=(8,4.6));ax.barh(names[::-1],vals[::-1],color="#265bba")
    for y,v in enumerate(vals[::-1]):ax.text(v+.015,y,f"{v:.6f}",va="center")
    ax.set(xlim=(0,1.18),xlabel="Original judger_hand score",title="Six supplied sample images; use their labels as controlled predictions")
    save(fig,"hand-score-cases")
    fig,axs=plt.subplots(1,2,figsize=(8,4))
    for ax,pred,title in zip(axs,[[0,0,4,9],[0,0,5,9]],["IoU = 0.50 → AP = 0","IoU = 0.60 → AP = 1"]):
        ax.add_patch(Rectangle((0,0),10,10,fill=False,edgecolor="#265bba",linewidth=2,label="GT: 10 × 10 pixels"))
        ax.add_patch(Rectangle((pred[0],pred[1]),pred[2]+1,pred[3]+1,alpha=.35,color="#ed8842",label="Prediction"))
        ax.set(xlim=(-1,11),ylim=(11,-1),aspect="equal",title=title,xticks=range(0,11,2),yticks=range(0,11,2))
    axs[0].legend(fontsize=8,loc="upper center");fig.suptitle("Hand scorer: inclusive pixel coordinates and a strict > 0.5 test")
    save(fig,"hand-iou-boundary")
    fig,axs=plt.subplots(2,3,figsize=(11,7))
    base=VENDOR/"judger_hand"/"sample_dataset_hand"
    for ax,rel in zip(axs.flat,load_hand()._files):
        path=VENDOR/"judger_hand"/rel
        ax.imshow(Image.open(path))
        group=Path(rel).parts[1]; filename=Path(rel).name
        label=base/group/"label"/filename.replace("img_","label_").replace(".png",".json")
        boxes=json.loads(label.read_text(encoding="utf-8"))["bbox"]
        for side,b in boxes.items():
            color="#ff635b" if side=="L" else "#17bc78"
            ax.add_patch(Rectangle((b[0],b[1]),b[2]-b[0]+1,b[3]-b[1]+1,fill=False,color=color,linewidth=2))
            ax.text(b[0],max(10,b[1]-5),side,color=color,fontweight="bold",bbox={"facecolor":"black","alpha":.6,"pad":1})
        ax.set_title(group+" · "+filename,fontsize=10);ax.axis("off")
    fig.suptitle("Original sample labels: red L = wearer's left; green R = wearer's right")
    save(fig,"hand-sample-boxes")
    med=results["medical"];fracs=[.24,.25,.49,.5,.51,1.]
    fig,ax=plt.subplots(figsize=(8,4.4))
    ax.step([0,.25,.5,1],[0,.5,1,1],where="post",color="#265bba")
    ax.scatter(fracs,[med["iou_"+str(x)]["score"] for x in fracs],color="#265bba",zorder=3)
    ax.axvline(.25,ls="--",color="#888");ax.axvline(.5,ls="--",color="#888")
    ax.set(xticks=[0,.25,.5,.75,1],xlim=(-.02,1.02),yticks=[0,.5,1],xlabel="IoU of one correctly classified prediction",ylabel="Mean of the two threshold scores",
           title="Medical scorer: score jumps at IoU ≥ 0.25 and IoU ≥ 0.50",ylim=(-.08,1.12))
    save(fig,"medical-thresholds")
    fig,ax=plt.subplots(figsize=(8,4.4))
    ratios=[1/2,1,1/3];labels=["0.png: 1 / 2","2.png: 1 / 1","1.png: 1 / 3"]
    ax.bar(labels,ratios,color=["#265bba","#17a590","#ed8842"])
    mean=sum(ratios)/3;ax.axhline(mean,color="#333",ls="--",label=f"Image mean = {mean:.6f}")
    ax.axhline(3/6,color="#a54b68",ls=":",label="Pooling all boxes = 0.5")
    ax.set(ylim=(0,1.15),ylabel="Matched GT / all GT in that image",title="Each image has the same weight");ax.legend(fontsize=9)
    save(fig,"medical-image-average")
    weak=results["weak_pooling"]
    fig,axs=plt.subplots(1,3,figsize=(11,3.8))
    for ax,key,title in zip(axs,["logits","positive_gradient","negative_gradient"],["Score map (logits)","Positive label: gradient","Negative label: gradient"]):
        a=np.array(weak[key]);im=ax.imshow(a,cmap="coolwarm",vmin=-2 if key=="logits" else -1,vmax=2 if key=="logits" else 1)
        for (y,x),v in np.ndenumerate(a):ax.text(x,y,f"{v:.3f}",ha="center",va="center",fontsize=9)
        ax.set_title(title);ax.set(xticks=[],yticks=[])
    fig.suptitle("Global max pooling routes this loss gradient to the winning location")
    save(fig,"weak-maxpool-gradient")
    fig,axs=plt.subplots(1,3,figsize=(11,3.8))
    scoremap=np.array(weak["teaching_score_map"])
    for ax,thr in zip(axs,[.6,.8,.9]):
        ax.imshow(scoremap,extent=(0,100,80,0),vmin=0,vmax=1,cmap="magma")
        for b in weak["teaching_ground_truth_xywh"]:
            ax.add_patch(Rectangle(b[:2],b[2],b[3],fill=False,color="#37e8b4",linewidth=2))
        case=weak["threshold_cases"][str(thr)]
        for b in case["boxes_xywh"]:
            ax.add_patch(Rectangle(b[:2],b[2],b[3],fill=False,color="white",ls="--",linewidth=2))
        ax.set_title(f"Threshold {thr:.1f}; score {case['score']:.2f}",fontsize=10);ax.set(xticks=[],yticks=[])
    fig.suptitle("Teaching score map: green = supplied regions, white = thresholded boxes")
    save(fig,"weak-threshold-boxes")
    return created

if __name__ == "__main__":
    results=run_examples()
    figures=make_plots(results)
    print(json.dumps({"results":results,"figures":figures},ensure_ascii=False))
