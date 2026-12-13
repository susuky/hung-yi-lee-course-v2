"""2017 MLDS TensorFlow CNN: executable companion to the original 44 slides."""
from pathlib import Path
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
import argparse, json, time
import numpy as np
import tensorflow as tensorflow
import tensorflow.compat.v1 as tf
tf.disable_eager_execution()

BASE = Path(__file__).resolve().parent
SEED = 20170310

def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")

def load_data(path=None):
    """The first 5,000 original training rows form validation, as in old input_data."""
    path = Path(path) if path else BASE / "data" / "mnist.npz"
    with np.load(path) as z:
        train_images = z["x_train"].reshape(-1, 784).astype(np.float32) / 255.
        train_labels = z["y_train"].astype(np.int64)
        test_images = z["x_test"].reshape(-1, 784).astype(np.float32) / 255.
        test_labels = z["y_test"].astype(np.int64)
    return {
        "train": (train_images[5000:], train_labels[5000:]),
        "validation": (train_images[:5000], train_labels[:5000]),
        "test": (test_images, test_labels),
    }

def one_hot(labels):
    return np.eye(10, dtype=np.float32)[labels]

def build_model(seed=SEED):
    graph = tf.Graph()
    with graph.as_default():
        tf.set_random_seed(seed)
        x = tf.placeholder(tf.float32, [None, 784], name="images")
        y = tf.placeholder(tf.float32, [None, 10], name="labels")
        keep = tf.placeholder_with_default(1., shape=(), name="keep_probability")
        params = {}
        def weight(name, shape):
            value = tf.Variable(tf.truncated_normal(shape, stddev=.1), name=name)
            params[name] = value
            return value
        def bias(name, size):
            value = tf.Variable(tf.constant(.1, shape=[size]), name=name)
            params[name] = value
            return value
        def conv(a, w):
            return tf.nn.conv2d(a, w, strides=[1,1,1,1], padding="SAME")
        def pool(a):
            return tf.nn.max_pool(a, ksize=[1,2,2,1],
                                  strides=[1,2,2,1], padding="SAME")
        image = tf.reshape(x, [-1,28,28,1], name="image_grid")
        w1, b1 = weight("W1", [5,5,1,32]), bias("b1", 32)
        z1 = conv(image, w1) + b1
        conv1 = tf.nn.relu(z1, name="conv1_relu")
        pool1 = pool(conv1)
        w2, b2 = weight("W2", [5,5,32,64]), bias("b2", 64)
        z2 = conv(pool1, w2) + b2
        conv2 = tf.nn.relu(z2, name="conv2_relu")
        pool2 = pool(conv2)
        flat = tf.reshape(pool2, [-1, 7*7*64], name="flatten_hwc")
        wf, bf = weight("Wf", [7*7*64,1024]), bias("bf", 1024)
        fc = tf.nn.relu(tf.matmul(flat, wf) + bf, name="hidden_relu")
        dropped = tf.nn.dropout(fc, keep_prob=keep, name="hidden_dropout")
        wo, bo = weight("Wo", [1024,10]), bias("bo", 10)
        logits = tf.matmul(dropped, wo) + bo
        probabilities = tf.nn.softmax(logits, name="probabilities")
        ce_each = tf.nn.softmax_cross_entropy_with_logits_v2(labels=y, logits=logits)
        loss = tf.reduce_mean(ce_each, name="mean_cross_entropy")
        prediction = tf.argmax(logits, axis=1, output_type=tf.int64)
        accuracy = tf.reduce_mean(tf.cast(tf.equal(prediction, tf.argmax(y, 1)), tf.float32))
        optimizer = tf.train.AdamOptimizer(1e-4)
        grads_and_vars = optimizer.compute_gradients(loss, list(params.values()))
        train_op = optimizer.apply_gradients(grads_and_vars)
        initializer = tf.global_variables_initializer()
        restore_inputs = {name: tf.placeholder(tf.float32, value.shape, name="restore_"+name)
                          for name, value in params.items()}
        restore_ops = [tf.assign(params[name], value) for name, value in restore_inputs.items()]
    return {
        "graph": graph, "x": x, "y": y, "keep": keep, "params": params,
        "layers": {"image":image, "conv1":conv1, "pool1":pool1,
                   "conv2":conv2, "pool2":pool2, "flat":flat, "fc":fc, "logits":logits},
        "logits": logits, "probabilities": probabilities, "prediction": prediction,
        "ce_each":ce_each, "loss":loss, "accuracy":accuracy, "train_op":train_op,
        "gradients":[g for g, _ in grads_and_vars], "initializer":initializer,
        "restore_inputs":restore_inputs, "restore_ops":restore_ops,
    }

def session_for(model):
    return tf.Session(graph=model["graph"], config=tf.ConfigProto(
        intra_op_parallelism_threads=2, inter_op_parallelism_threads=1))

def restore_weights(session, model, path):
    with np.load(path) as z:
        session.run(model["restore_ops"],
                    {model["restore_inputs"][name]:z[name] for name in model["params"]})

def evaluate(session, model, images, labels, batch_size=250):
    logits, losses = [], []
    for start in range(0, len(images), batch_size):
        xb, yb = images[start:start+batch_size], labels[start:start+batch_size]
        lo, ce = session.run([model["logits"], model["ce_each"]],
                            {model["x"]:xb, model["y"]:one_hot(yb), model["keep"]:1.})
        logits.append(lo)
        losses.append(ce)
    logits = np.concatenate(logits)
    losses = np.concatenate(losses)
    pred = logits.argmax(axis=1)
    return {"accuracy":float(np.mean(pred == labels)),
            "cross_entropy":float(np.mean(losses, dtype=np.float64))}, logits

def micro_examples(out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    graph = tf.Graph()
    with graph.as_default():
        tf.set_random_seed(SEED)
        r = np.arange(1,10,dtype=np.float32).reshape(3,3)
        g = np.full((3,3),10.,dtype=np.float32)
        b = np.array([[0,1,0],[1,0,1],[0,1,0]],dtype=np.float32)
        rgb = np.stack([r,g,b],axis=-1)[None]
        kernel = np.zeros((2,2,3,1),dtype=np.float32)
        kernel[:,:,0,0] = [[1,0],[0,-1]]
        kernel[:,:,1,0] = [[.1,0],[0,.1]]
        kernel[:,:,2,0] = [[0,1],[1,0]]
        channel_conv = tf.nn.conv2d(rgb, kernel, [1,1,1,1], "VALID") + .5
        grid = np.arange(1,50,dtype=np.float32).reshape(1,7,7,1)
        ones = np.ones((3,3,1,1),dtype=np.float32)
        valid3 = tf.nn.conv2d(grid, ones, [1,3,3,1], "VALID")
        same2 = tf.nn.conv2d(grid, ones, [1,2,2,1], "SAME")
        even_grid = np.arange(1,65,dtype=np.float32).reshape(1,8,8,1)
        same_even = tf.nn.conv2d(even_grid, ones, [1,2,2,1], "SAME")
        pool_input = np.array([[1,1,2,4],[5,6,7,8],[3,2,1,0],[1,2,3,4]],dtype=np.float32)
        pool_tensor = tf.constant(pool_input.reshape(1,4,4,1))
        pooled = tf.nn.max_pool(pool_tensor,[1,2,2,1],[1,2,2,1],"VALID")
        pool_grad = tf.gradients(tf.reduce_sum(pooled), pool_tensor)[0]
        negative_input = -np.arange(1,10,dtype=np.float32).reshape(1,3,3,1)
        negative_pool = tf.nn.max_pool(negative_input,[1,2,2,1],[1,2,2,1],"SAME")
        logits = tf.constant([[2.,1.,0.]])
        ce = tf.nn.softmax_cross_entropy_with_logits_v2(labels=[[1.,0.,0.]],logits=logits)
        ce_grad = tf.gradients(tf.reduce_sum(ce), logits)[0]
        softmax = tf.nn.softmax(logits)
        dropped = tf.nn.dropout(tf.constant([[2.,4.,6.,8.]]),keep_prob=.5,seed=41)
        q8 = tf.nn.dropout(tf.ones([10000]),keep_prob=.8,seed=42)
        rate8 = tensorflow.nn.dropout(tf.ones([10000]),rate=.8,seed=42)
        truncated = tf.truncated_normal([100000],stddev=.1,seed=43)
        reshape_source = tf.constant([[1,2],[3,4],[5,6],[7,8]])
        reshaped = tf.reshape(reshape_source,[-1,4])
        transposed = tf.transpose(reshape_source)
        adam_w = tf.Variable(1.2,dtype=tf.float32)
        adam_opt = tf.train.AdamOptimizer(1e-4)
        adam_step = adam_opt.minimize(.3 * adam_w)
        initializer = tf.global_variables_initializer()
    with tf.Session(graph=graph,config=tf.ConfigProto(
            intra_op_parallelism_threads=2,inter_op_parallelism_threads=1)) as sess:
        sess.run(initializer)
        values = sess.run({"rgb_output":channel_conv,"valid_stride3":valid3,
                          "same_stride2":same2,"same_even":same_even,
                          "pooled":pooled,"pool_gradient":pool_grad,
                          "negative_pool":negative_pool,"softmax":softmax,
                          "ce":ce,"ce_gradient":ce_grad,"dropout":dropped,
                          "keep08":q8,"rate08":rate8,"truncated":truncated,
                          "reshape":reshaped,"transpose":transposed})
        before = float(sess.run(adam_w))
        sess.run(adam_step)
        after = float(sess.run(adam_w))
    manual_conv = np.array([[.5,-1.5],[-1.5,.5]], dtype=np.float32)
    assert np.allclose(values["rgb_output"].squeeze(), manual_conv)
    assert np.array_equal(values["valid_stride3"].squeeze(), [[81,108],[270,297]])
    assert np.array_equal(values["pooled"].squeeze(), [[6,8],[3,4]])
    assert np.array_equal(values["negative_pool"].squeeze(), [[-1,-3],[-7,-9]])
    z = np.array([2.,1.,0.],dtype=np.float64)
    p = np.exp(z-z.max())/np.exp(z-z.max()).sum()
    assert np.allclose(values["ce"], [-np.log(p[0])])
    report = {
        "tensorflow_version":tensorflow.__version__, "seed":SEED,
        "rgb_input":rgb.squeeze(0).tolist(), "rgb_kernel":kernel[:,:,:,0].tolist(),
        "rgb_bias":.5, "rgb_output":values["rgb_output"].squeeze().tolist(),
        "valid_stride3":values["valid_stride3"].squeeze().tolist(),
        "same_stride2":values["same_stride2"].squeeze().tolist(),
        "same_even":values["same_even"].squeeze().tolist(),
        "pool_input":pool_input.tolist(), "pool_output":values["pooled"].squeeze().tolist(),
        "pool_gradient":values["pool_gradient"].squeeze().tolist(),
        "negative_pool":values["negative_pool"].squeeze().tolist(),
        "softmax":values["softmax"].squeeze().tolist(),
        "cross_entropy":float(values["ce"][0]),
        "cross_entropy_gradient":values["ce_gradient"].squeeze().tolist(),
        "dropout_input":[2.,4.,6.,8.], "dropout_keep05":values["dropout"].squeeze().tolist(),
        "keep08_nonzero":int(np.count_nonzero(values["keep08"])),
        "keep08_surviving_value":float(values["keep08"].max()),
        "rate08_nonzero":int(np.count_nonzero(values["rate08"])),
        "rate08_surviving_value":float(values["rate08"].max()),
        "truncated_mean":float(values["truncated"].mean()),
        "truncated_std":float(values["truncated"].std()),
        "truncated_min":float(values["truncated"].min()),
        "truncated_max":float(values["truncated"].max()),
        "reshape":values["reshape"].tolist(), "transpose":values["transpose"].tolist(),
        "adam_gradient":.3, "adam_lr":1e-4, "adam_before":before, "adam_after":after,
    }
    np.savez_compressed(out/"micro-arrays.npz", rgb=rgb, kernel=kernel,
                        truncated=values["truncated"], keep08=values["keep08"],
                        rate08=values["rate08"])
    write_json(out/"micro-results.json", report)
    return report


def train(out_dir, steps=20000, seed=SEED, data_path=None):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    data = load_data(data_path)
    tx, ty = data["train"]
    vx, vy = data["validation"]
    sx, sy = data["test"]
    model = build_model(seed)
    rng = np.random.RandomState(seed)
    permutation = rng.permutation(len(tx))
    position = 0
    milestones = sorted(set([n for n in [0,100,500,1000,2000,5000,10000,15000,20000]
                              if n <= steps] + [steps]))
    params = model["params"]
    report = {
        "status":"running", "seed":seed, "updates_requested":steps, "batch_size":50,
        "learning_rate":1e-4, "keep_probability_train":.5,
        "keep_probability_evaluation":1., "tensorflow_version":tensorflow.__version__,
        "numpy_version":np.__version__, "threads":{"intra_op":2,"inter_op":1},
        "data":{name:{"count":len(y),"class_counts":np.bincount(y,minlength=10).tolist()}
                for name,(_,y) in data.items()},
        "split":"Original 60,000 training rows: rows 0:5000 validation; rows 5000:60000 train. Official 10,000 test rows kept for final evaluation.",
        "sampling":"Seeded permutation of the 55,000 training indices; reshuffle after each complete pass.",
        "parameters":[{"name":n,"shape":v.shape.as_list(),"count":int(np.prod(v.shape.as_list()))}
                      for n,v in params.items()],
        "shape_by_layer":{n:v.shape.as_list() for n,v in model["layers"].items()},
        "history":[], "training_batch_loss":[], "source_training_updates":20000,
    }
    report["parameter_count"] = sum(p["count"] for p in report["parameters"])
    started = time.perf_counter()
    with session_for(model) as sess:
        sess.run(model["initializer"])
        initial = sess.run(params)
        np.savez_compressed(out/"initial-conv1.npz",W1=initial["W1"],b1=initial["b1"])
        report["initial_parameter_stats"] = {
            n:{"min":float(v.min()),"max":float(v.max()),"mean":float(v.mean()),
               "std":float(v.std())} for n,v in initial.items()}
        def record(update):
            train_score,_ = evaluate(sess,model,tx[:1000],ty[:1000])
            val_score,_ = evaluate(sess,model,vx,vy)
            rec={"updates":update,"train_fixed1000":train_score,"validation5000":val_score,
                 "elapsed_seconds":round(time.perf_counter()-started,3)}
            report["history"].append(rec)
            layers = sess.run(model["layers"],{model["x"]:sx[:1],model["keep"]:1.})
            np.savez_compressed(out/f"layers-{update:05d}.npz",**layers)
            write_json(out/"training-progress.json",report)
            print(json.dumps({"milestone":rec}),flush=True)
        record(0)
        for update in range(1,steps+1):
            if position == len(tx):
                permutation = rng.permutation(len(tx))
                position = 0
            ids = permutation[position:position+50]
            position += 50
            feed={model["x"]:tx[ids],model["y"]:one_hot(ty[ids]),model["keep"]:.5}
            if update == 1:
                before = sess.run(params)
                loss,grads,_ = sess.run([model["loss"],model["gradients"],model["train_op"]],feed)
                after = sess.run(params)
                first={"updates":1,"loss_with_dropout":float(loss),
                       "training_indices":ids.tolist(),
                       "original_mnist_train_indices":(ids+5000).tolist(),"parameters":{}}
                for (name,_),grad in zip(params.items(),grads):
                    delta=after[name]-before[name]
                    first["parameters"][name]={
                        "gradient_l2":float(np.linalg.norm(grad.astype(np.float64))),
                        "change_l2":float(np.linalg.norm(delta.astype(np.float64))),
                        "before_first8":before[name].ravel()[:8].tolist(),
                        "gradient_first8":grad.ravel()[:8].tolist(),
                        "after_first8":after[name].ravel()[:8].tolist(),
                    }
                write_json(out/"first-update.json",first)
            else:
                _,loss=sess.run([model["train_op"],model["loss"]],feed)
            if update == 1 or update % 100 == 0:
                report["training_batch_loss"].append({"updates":update,"loss":float(loss)})
            if update in milestones:
                record(update)
        weights=sess.run(params)
        np.savez_compressed(out/"model-final.npz",**weights)
        test_score,test_logits=evaluate(sess,model,sx,sy)
        train_full_score,_=evaluate(sess,model,tx,ty)
        val_score,val_logits=evaluate(sess,model,vx,vy)
        predictions=test_logits.argmax(axis=1)
        confusion=np.zeros((10,10),dtype=np.int64)
        np.add.at(confusion,(sy,predictions),1)
        a=test_logits.astype(np.float64)
        max_a=a.max(axis=1)
        numpy_ce=max_a+np.log(np.exp(a-max_a[:,None]).sum(axis=1))-a[np.arange(len(sy)),sy]
        probabilities=np.exp(a-max_a[:,None])
        probabilities/=probabilities.sum(axis=1,keepdims=True)
        no_drop_a=sess.run(model["logits"],{model["x"]:sx[:64],model["keep"]:1.})
        no_drop_b=sess.run(model["logits"],{model["x"]:sx[:64],model["keep"]:1.})
        drop_a=sess.run(model["logits"],{model["x"]:sx[:64],model["keep"]:.5})
        drop_b=sess.run(model["logits"],{model["x"]:sx[:64],model["keep"]:.5})
        report.update({
            "status":"complete","updates_completed":steps,"image_presentations":steps*50,
            "equivalent_training_passes":steps*50/len(tx),
            "elapsed_seconds_including_evaluation":round(time.perf_counter()-started,3),
            "train55000":train_full_score,"validation5000":val_score,"test10000":test_score,
            "test_errors":int(np.count_nonzero(predictions!=sy)),
            "test_error_indices":np.flatnonzero(predictions!=sy).tolist(),
            "confusion_matrix":confusion.tolist(),
            "per_class_recall":(confusion.diagonal()/confusion.sum(axis=1)).tolist(),
            "independent_numpy_test_cross_entropy":float(numpy_ce.mean()),
            "numpy_tf_test_cross_entropy_difference":float(numpy_ce.mean()-test_score["cross_entropy"]),
            "same_weights_repeat_first64":{
                "keep1_max_logit_difference":float(np.max(np.abs(no_drop_a-no_drop_b))),
                "keep05_max_logit_difference":float(np.max(np.abs(drop_a-drop_b))),
                "keep1_accuracy":float(np.mean(no_drop_a.argmax(1)==sy[:64])),
                "keep05_accuracy_draw1":float(np.mean(drop_a.argmax(1)==sy[:64])),
                "keep05_accuracy_draw2":float(np.mean(drop_b.argmax(1)==sy[:64]))},
            "displayed_feature_image":{"split":"test","index":0,"label":int(sy[0]),
                                       "prediction":int(predictions[0])},
            "first_wrong_indices":np.flatnonzero(predictions!=sy)[:16].tolist(),
        })
        np.savez_compressed(out/"predictions.npz",test_logits=test_logits,test_labels=sy,
                            test_predictions=predictions,test_probabilities=probabilities,
                            validation_logits=val_logits,validation_labels=vy,
                            confusion_matrix=confusion)
        write_json(out/"results.json",report)
        write_json(out/"training-progress.json",report)
    print(json.dumps({"status":"complete","updates":steps,"test":test_score,
                      "errors":report["test_errors"],"seconds":report["elapsed_seconds_including_evaluation"]}),flush=True)
    return report

def infer(out_dir, weights_path, data_path=None):
    out=Path(out_dir)
    out.mkdir(parents=True,exist_ok=True)
    data=load_data(data_path)
    model=build_model()
    with session_for(model) as sess:
        sess.run(model["initializer"])
        restore_weights(sess,model,weights_path)
        score,logits=evaluate(sess,model,*data["test"])
    write_json(out/"saved-weight-inference.json",score)
    np.save(out/"saved-weight-test-logits.npy",logits)
    print(json.dumps(score),flush=True)
    return score

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=["micro","train","infer"])
    parser.add_argument("--steps",type=int,default=20000)
    parser.add_argument("--seed",type=int,default=SEED)
    parser.add_argument("--data",type=Path,default=BASE/"data"/"mnist.npz")
    parser.add_argument("--out",type=Path,default=BASE/"outputs")
    parser.add_argument("--weights",type=Path,default=BASE/"outputs"/"model-final.npz")
    args=parser.parse_args()
    if args.mode=="micro":
        print(json.dumps(micro_examples(args.out),ensure_ascii=False,indent=2))
    elif args.mode=="train":
        train(args.out,args.steps,args.seed,args.data)
    else:
        infer(args.out,args.weights,args.data)

if __name__=="__main__":
    main()
