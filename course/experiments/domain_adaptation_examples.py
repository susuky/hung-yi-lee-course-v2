"""Small, exactly specified domain-adaptation examples from the lesson.

Run from the project root:
    python experiments/domain_adaptation_examples.py
The data below are teaching examples; the four benchmark rows are transcribed
from the lecture's 21:38 frame. No dataset download or third-party dependency.
"""
from pathlib import Path
import json
import math

OUT = Path("experiments/output/domain-adaptation/verified-examples.json")

def sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)

def binary_ce(p, y):
    return -(y * math.log(p) + (1-y) * math.log1p(-p))

def entropy(ps):
    return -sum(p*math.log(p) for p in ps if p > 0)

def close(a, b, tol=1e-8):
    assert abs(a-b) <= tol, (a, b, tol)

def finite_difference(f, x, h=1e-6):
    return (f(x+h)-f(x-h))/(2*h)

def scalar_dann():
    # F_theta(x)=theta*x; C_v(z)=sigmoid(v*z); D_w(z)=sigmoid(w*z).
    source = [(-1.0, 0), (1.0, 1)]
    target = [1.5, 2.5]
    domain = [(x, 0) for x, _ in source] + [(x, 1) for x in target]
    theta, v, w, lam, eta = 1.0, 1.0, 0.5, 0.5, 0.1
    def lc(t=theta, a=v):
        return sum(binary_ce(sigmoid(a*t*x), y) for x,y in source)/len(source)
    def ld(t=theta, b=w):
        return sum(binary_ce(sigmoid(b*t*x), d) for x,d in domain)/len(domain)
    g_task_f = sum((sigmoid(v*theta*x)-y)*v*x for x,y in source)/len(source)
    g_domain_f = sum((sigmoid(w*theta*x)-d)*w*x for x,d in domain)/len(domain)
    g_f = g_task_f-lam*g_domain_f
    g_c = sum((sigmoid(v*theta*x)-y)*theta*x for x,y in source)/len(source)
    g_d = sum((sigmoid(w*theta*x)-d)*theta*x for x,d in domain)/len(domain)
    finite = {
        "theta": finite_difference(lambda t: lc(t)-lam*ld(t), theta),
        "v": finite_difference(lambda a: lc(theta,a), v),
        "w": finite_difference(lambda b: ld(theta,b), w),
    }
    for k, g in zip(("theta","v","w"), (g_f,g_c,g_d)):
        close(g, finite[k])
    simple_gradient = 0.2-0.5*(-0.4)
    close(simple_gradient, 0.4)
    return {
        "source_xy": source, "target_x": target,
        "parameters": {"theta":theta,"v":v,"w":w,"lambda":lam,"eta":eta},
        "classification_loss":lc(), "domain_loss":ld(),
        "feature_task_gradient":g_task_f, "feature_domain_gradient":g_domain_f,
        "feature_combined_gradient":g_f,
        "head_gradients":{"class":g_c,"domain":g_d},
        "finite_differences":finite,
        "simultaneous_new_parameters":{"theta":theta-eta*g_f,"v":v-eta*g_c,"w":w-eta*g_d},
        "lesson_simple_gradient":simple_gradient,
        "lesson_simple_theta_update":1-eta*simple_gradient,
    }

def flip_example():
    labels = [0,1]
    def measure(features,w):
        probs=[sigmoid(w*z) for z in features]
        acc=sum((p>=0.5)==d for p,d in zip(probs,labels))/2
        loss=sum(binary_ce(p,d) for p,d in zip(probs,labels))/2
        return {"features":features,"domain_weight":w,"prob_target":probs,"accuracy":acc,"bce":loss}
    rows={
        "original":measure([-1,1],4),
        "flipped_with_frozen_classifier":measure([1,-1],4),
        "flipped_with_refitted_classifier":measure([1,-1],-4),
        "both_features_zero":measure([0,0],4),
    }
    assert rows["original"]["accuracy"]==1
    assert rows["flipped_with_frozen_classifier"]["accuracy"]==0
    assert rows["flipped_with_refitted_classifier"]["accuracy"]==1
    close(rows["original"]["bce"],rows["flipped_with_refitted_classifier"]["bce"])
    close(rows["both_features_zero"]["bce"],math.log(2))
    close(rows["both_features_zero"]["accuracy"],0.5)
    return rows

def domain_bins(source_counts,target_counts):
    assert sum(source_counts)==sum(target_counts)
    n=sum(source_counts)+sum(target_counts)
    q=[t/(s+t) for s,t in zip(source_counts,target_counts)]
    optimal_accuracy=sum(max(s,t) for s,t in zip(source_counts,target_counts))/n
    loss=0.0
    for s,t,p in zip(source_counts,target_counts,q):
        if s:
            loss -= s*math.log1p(-p)
        if t:
            loss -= t*math.log(p)
    err=1-optimal_accuracy
    return {"source_counts":source_counts,"target_counts":target_counts,
            "prob_target_given_bin":q,"optimal_domain_accuracy":optimal_accuracy,
            "mean_bce":loss/n,"error":err,"proxy_a_distance":2*(1-2*err)}

def semantic_swap():
    # The observable target X distribution is identical in these two worlds.
    z=[-1,1]
    probs_class_b=[0.01,0.99]
    source_y=[0,1]
    worlds={}
    for name, ys in [("same_labels",[0,1]),("swapped_labels",[1,0])]:
        worlds[name]={
            "target_z":z,"hidden_target_labels_for_evaluation":ys,
            "target_accuracy":sum((p>=0.5)==y for p,y in zip(probs_class_b,ys))/2,
            "target_class_ce":sum(binary_ce(p,y) for p,y in zip(probs_class_b,ys))/2,
            "target_prediction_entropy":sum(entropy([p,1-p]) for p in probs_class_b)/2,
            "optimal_domain_accuracy":0.5,
        }
    assert worlds["same_labels"]["target_accuracy"]==1
    assert worlds["swapped_labels"]["target_accuracy"]==0
    close(worlds["same_labels"]["target_prediction_entropy"],
          worlds["swapped_labels"]["target_prediction_entropy"])
    return {"source_z":z,"source_y":source_y,"prob_class_b":probs_class_b,"worlds":worlds}

def lecture_benchmarks():
    values=[
        ("MNIST -> MNIST-M",0.5749,0.8149,0.9891),
        ("SynNumbers -> SVHN",0.8665,0.9048,0.9244),
        ("SVHN -> MNIST",0.5919,0.7107,0.9951),
        ("SynSigns -> GTSRB",0.7400,0.8866,0.9987),
    ]
    rows=[]
    for name,base,adapt,target in values:
        rows.append({"transfer":name,"source_only":base,"proposed":adapt,
                     "trained_on_labeled_target":target,
                     "gain_percentage_points":100*(adapt-base),
                     "reference_gap":target-base,
                     "fraction_reference_gap_closed":(adapt-base)/(target-base)})
    close(rows[0]["gain_percentage_points"],24)
    close(rows[0]["fraction_reference_gap_closed"],0.24/0.4142)
    return {"source":"https://www.youtube.com/watch?v=Mnk_oUrgppM&t=1298s",
            "frame":"assets/frames/Mnk_oUrgppM/frame-001298.webp","rows":rows}

def entropy_and_margin():
    values={str(p):entropy([p,1-p]) for p in [0.5,0.55,0.7,0.9,0.99]}
    # Scaling a classifier changes its probabilities without moving its boundary.
    x, b = 1.0, 0.0
    scaled=[]
    for w in [1.0,4.0]:
        p=sigmoid(w*x+b)
        scaled.append({"x":x,"w":w,"b":b,"probability":p,
                       "entropy":entropy([p,1-p]),"distance_to_boundary":abs(w*x+b)/abs(w)})
    close(scaled[0]["distance_to_boundary"],scaled[1]["distance_to_boundary"])
    assert scaled[1]["entropy"]<scaled[0]["entropy"]
    return {"binary_entropy_nats":values,
            "collapsed_balanced_ten_class_best_ce":math.log(10),
            "balanced_domain_constant_feature_best_ce":math.log(2),
            "logit_scale_example":scaled}

def main():
    bins=domain_bins([8,2],[2,8])
    aligned=domain_bins([5,5],[5,5])
    close(bins["optimal_domain_accuracy"],0.8)
    close(bins["proxy_a_distance"],1.2)
    close(aligned["proxy_a_distance"],0)
    data={
        "description":"Independent teaching examples; all logarithms are natural.",
        "scalar_dann":scalar_dann(),
        "frozen_vs_refitted_domain_classifier":flip_example(),
        "domain_frequency_bins":bins,
        "identical_domain_frequencies":aligned,
        "label_prior_shift":{"source_A_B":[8,2],"target_A_B":[2,8],
                            "class_accuracy_with_feature_equal_to_label":1.0,
                            "optimal_domain_accuracy":bins["optimal_domain_accuracy"]},
        "semantic_swap":semantic_swap(),
        "lecture_benchmarks":lecture_benchmarks(),
        "entropy_and_margin":entropy_and_margin(),
        "checks":{"three_gradients_match_finite_differences":True,
                  "domain_refit_recovers_separability":True,
                  "identical_domain_marginals_allow_label_swap":True,
                  "lecture_gap_fraction_recomputed":True,
                  "logit_scaling_preserves_geometric_boundary_distance":True},
    }
    OUT.parent.mkdir(parents=True,exist_ok=True)
    OUT.write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(data,ensure_ascii=False,indent=2))

if __name__=="__main__":
    main()
