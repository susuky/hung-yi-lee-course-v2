"""Executable versions of the 2017 Introduction slides and Morvan's network."""
from pathlib import Path
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
import json
import shutil
import tempfile
from contextlib import contextmanager
import numpy as np
import tensorflow.compat.v1 as tf
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

tf.disable_v2_behavior()
ROOT = Path(__file__).resolve().parent
CONFIG = tf.ConfigProto(intra_op_parallelism_threads=2, inter_op_parallelism_threads=1)

@contextmanager
def event_workspace(destination):
    """TF 2.16.1's Windows event I/O needs an ASCII path.
    Events are written normally by FileWriter, then copied to the lesson folder.
    """
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    for old_event in destination.glob("events.out.tfevents.*"):
        old_event.unlink()
    previous_cwd = Path.cwd()
    with tempfile.TemporaryDirectory(prefix="tf2017-events-") as temporary:
        try:
            os.chdir(temporary)
            yield temporary
            for event_file in Path(temporary).glob("events.out.tfevents.*"):
                shutil.copy2(event_file, destination / event_file.name)
        finally:
            os.chdir(previous_cwd)

def session_and_types():
    graph = tf.Graph()
    with graph.as_default():
        a = tf.constant([[3, 3]], name="row")
        b = tf.constant([[2], [2]], name="column")
        product = tf.matmul(a, b, name="product")
        values = [tf.constant(2, tf.int32), tf.constant(2., tf.float32),
                  tf.constant(2., tf.float64), tf.constant(True, tf.bool)]
    session = tf.Session(graph=graph, config=CONFIG)
    explicit = session.run(product).tolist()
    session.close()
    with tf.Session(graph=graph, config=CONFIG) as session:
        contextual = session.run(product).tolist()
        dtypes = [{"name": value.dtype.name, "value": session.run(value).item()}
                  for value in values]
    return {"symbolic": str(product), "shape": product.shape.as_list(),
            "explicit_session": explicit, "with_session": contextual, "dtypes": dtypes}

def scopes():
    graph = tf.Graph()
    with graph.as_default():
        with tf.name_scope("a_name_scope"):
            initializer = tf.constant_initializer(value=1)
            var1 = tf.get_variable("var1", [1], tf.float32, initializer)
            var2 = tf.Variable([2.], name="var2", dtype=tf.float32)
            var21 = tf.Variable([2.1], name="var2", dtype=tf.float32)
            var22 = tf.Variable([2.2], name="var2", dtype=tf.float32)
        with tf.variable_scope("a_variable_scope") as scope:
            var3 = tf.get_variable("var3", [1], tf.float32,
                                   tf.constant_initializer(value=3))
            scope.reuse_variables()
            var3_reuse = tf.get_variable("var3")
            var4 = tf.Variable([4.], name="var4")
            var4_reuse = tf.Variable([4.], name="var4")
        variables = [var1, var2, var21, var22, var3, var3_reuse, var4, var4_reuse]
        initializer = tf.global_variables_initializer()
        change3 = tf.assign_add(var3, [5.])
        change4 = tf.assign(var4, [77.])
    with tf.Session(graph=graph, config=CONFIG) as session:
        session.run(initializer)
        before = [{"name": v.name, "value": session.run(v).tolist()} for v in variables]
        session.run([change3, change4])
        after = [{"name": v.name, "value": session.run(v).tolist()} for v in variables]
    return {"before": before, "after": after, "get_variable_reuses_object": var3 is var3_reuse,
            "Variable_reuses_object": var4 is var4_reuse}

def initialization_order():
    graph = tf.Graph()
    with graph.as_default():
        early = tf.global_variables_initializer()
        late = tf.Variable(7., name="created_after_initializer")
        correct = tf.global_variables_initializer()
        reset_to_99 = tf.assign(late, 99.)
    with tf.Session(graph=graph, config=CONFIG) as session:
        session.run(early)
        try:
            session.run(late)
        except tf.errors.FailedPreconditionError as error:
            early_error = type(error).__name__
        session.run(correct)
        initial = float(session.run(late))
        session.run(reset_to_99)
        changed = float(session.run(late))
        session.run(correct)
        reset = float(session.run(late))
    return {"early_initializer_error": early_error, "initialized": initial,
            "after_assign": changed, "after_second_initialization": reset}

def feeding():
    graph = tf.Graph()
    with graph.as_default():
        input1 = tf.placeholder(tf.float32, name="input1")
        input2 = tf.placeholder(tf.float32, name="input2")
        product = tf.multiply(input1, input2)
        fixed = tf.placeholder(tf.float32, [None, 1], name="batch_of_columns")
        doubled = fixed * 2
    with tf.Session(graph=graph, config=CONFIG) as session:
        original = session.run(product, {input1: [7.], input2: [2.]}).tolist()
        other = session.run(product, {input1: [3., 4.], input2: [5., 6.]}).tolist()
        columns = session.run(doubled, {fixed: [[1.], [2.], [3.]]}).tolist()
        try:
            session.run(doubled, {fixed: [1., 2., 3.]})
        except ValueError as error:
            shape_error = type(error).__name__
    return {"original_7_times_2": original, "new_values_same_graph": other,
            "shape_None_1": columns, "flat_input_error": shape_error}

def one_gradient_step():
    graph = tf.Graph()
    with graph.as_default():
        x = tf.constant([[1.], [2.]], tf.float32)
        y = tf.constant([[1.], [2.]], tf.float32)
        weight = tf.Variable([[.5]], name="weight")
        bias = tf.Variable([[.1]], name="bias")
        pred = tf.matmul(x, weight) + bias
        loss = tf.reduce_mean(tf.square(y - pred))
        gradient = tf.gradients(loss, [weight, bias])
        step = tf.train.GradientDescentOptimizer(.1).minimize(loss)
        init = tf.global_variables_initializer()
    with tf.Session(graph=graph, config=CONFIG) as session:
        session.run(init)
        before = session.run([pred, loss, *gradient])
        session.run(step)
        after = session.run([weight, bias, pred, loss])
    np.testing.assert_allclose([before[1], before[2][0, 0], before[3][0, 0]],
                               [.485, -2.2, -1.3], atol=1e-6)
    np.testing.assert_allclose([after[0][0, 0], after[1][0, 0]], [.72, .23], atol=1e-6)
    return {"predictions_before": before[0].tolist(), "loss_before": float(before[1]),
            "gradient_weight": before[2].tolist(), "gradient_bias": before[3].tolist(),
            "weight_after": after[0].tolist(), "bias_after": after[1].tolist(),
            "predictions_after": after[2].tolist(), "loss_after": float(after[3])}

def summary_independence(output):
    output = Path(output).resolve()
    result = {}
    for kind in ["scalar", "histogram"]:
        graph = tf.Graph()
        with graph.as_default():
            summary = (tf.summary.scalar("only_loss", tf.constant(.25)) if kind == "scalar"
                       else tf.summary.histogram("only_weights", tf.constant([-.2, 0., .8])))
        with event_workspace(output / kind) as active_log:
            with tf.Session(graph=graph, config=CONFIG) as session:
                writer = tf.summary.FileWriter(active_log, graph=graph)
                writer.add_summary(session.run(summary), global_step=0)
                writer.flush()
                writer.close()
            event = EventAccumulator(active_log).Reload()
            tags = event.Tags()
            result[kind] = {"scalars": tags["scalars"], "histograms": tags["histograms"],
                            "graph_saved": tags["graph"]}
    assert result["scalar"]["scalars"] == ["only_loss"]
    assert result["scalar"]["histograms"] == []
    assert result["histogram"]["scalars"] == []
    assert result["histogram"]["histograms"] == ["only_weights"]
    return result

def add_layer(inputs, in_size, out_size, activation=None, name="layer", bias_value=.1):
    with tf.name_scope(name):
        weights = tf.Variable(tf.random_normal([in_size, out_size]), name="weights")
        biases = tf.Variable(tf.zeros([1, out_size]) + bias_value, name="biases")
        affine = tf.matmul(inputs, weights) + biases
        outputs = affine if activation is None else activation(affine)
    return outputs, weights, biases

def train_parabola(output, bias_value=.1, seed=2017, steps=1000):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    random = np.random.RandomState(seed)
    x = np.linspace(-1, 1, 300, dtype=np.float32)[:, None]
    noise = random.normal(0, .05, x.shape).astype(np.float32)
    y = x * x - .5 + noise
    graph = tf.Graph()
    with graph.as_default():
        tf.set_random_seed(seed)
        with tf.name_scope("inputs"):
            xs = tf.placeholder(tf.float32, [None, 1], name="x_input")
            ys = tf.placeholder(tf.float32, [None, 1], name="y_input")
        hidden, w1, b1 = add_layer(xs, 1, 10, tf.nn.relu, "hidden", bias_value)
        pred, w2, b2 = add_layer(hidden, 10, 1, None, "output", bias_value)
        loss = tf.reduce_mean(tf.reduce_sum(tf.square(ys - pred), axis=1), name="mse")
        step = tf.train.GradientDescentOptimizer(.1).minimize(loss)
        tf.summary.scalar("training/mse", loss)
        for name, value in [("hidden/weights", w1), ("hidden/biases", b1),
                            ("output/weights", w2), ("output/biases", b2),
                            ("hidden/activations", hidden)]:
            tf.summary.histogram(name, value)
        summaries = tf.summary.merge_all()
        init = tf.global_variables_initializer()
    log, snapshots = [], {}
    with event_workspace(output / "logs") as active_log:
        with tf.Session(graph=graph, config=CONFIG) as session:
            session.run(init)
            writer = tf.summary.FileWriter(active_log, graph=graph)
            feed = {xs: x, ys: y}
            for completed in range(steps + 1):
                if completed:
                    session.run(step, feed)
                if completed % 10 == 0 or completed == steps:
                    log.append({"updates": completed, "mse": float(session.run(loss, feed))})
                if completed in [0, 1, 10, 100, 500, steps]:
                    snapshots[str(completed)] = session.run(pred, feed).ravel().tolist()
                if completed % 50 == 0 or completed == steps:
                    writer.add_summary(session.run(summaries, feed), completed)
            weights = session.run([w1, b1, w2, b2])
            hidden_values = session.run(hidden, feed)
            writer.flush()
            writer.close()
        event = EventAccumulator(active_log, size_guidance={"scalars": 0}).Reload()
        event_tags = event.Tags()
        scalar_events = [{"step": v.step, "value": v.value} for v in event.Scalars("training/mse")]
    np.savez_compressed(output / "network.npz", x=x, y=y, noise=noise, w1=weights[0],
                        b1=weights[1], w2=weights[2], b2=weights[3], hidden=hidden_values)
    result = {"seed": seed, "steps": steps, "learning_rate": .1, "bias_initial": bias_value,
              "shapes": {"x": [300, 1], "hidden": [300, 10], "prediction": [300, 1]},
              "parameters": 31, "loss_log": log, "snapshots": snapshots,
              "tensorboard_tags": event_tags,
              "tensorboard_scalar_events": len(scalar_events),
              "tensorboard_scalar_values": scalar_events}
    (output / "training.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    assert log[-1]["mse"] < log[0]["mse"]
    return result

def optimizer_steps():
    result = {}
    for name in ["SGD", "Momentum", "RMSProp", "Adam"]:
        graph = tf.Graph()
        with graph.as_default():
            weight = tf.Variable(0., name="weight")
            loss = tf.square(weight - 3.)
            optimizers = {"SGD": lambda: tf.train.GradientDescentOptimizer(.1),
                          "Momentum": lambda: tf.train.MomentumOptimizer(.1, .9),
                          "RMSProp": lambda: tf.train.RMSPropOptimizer(.1),
                          "Adam": lambda: tf.train.AdamOptimizer(.1)}
            update = optimizers[name]().minimize(loss)
            init = tf.global_variables_initializer()
        values = [0.]
        with tf.Session(graph=graph, config=CONFIG) as session:
            session.run(init)
            for _ in range(20):
                session.run(update)
                values.append(float(session.run(weight)))
        result[name] = values
    return result

def run_all(output=ROOT / "outputs"):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    result = {"runtime": {"tensorflow": tf.__version__, "numpy": np.__version__},
              "sessions": session_and_types(), "scopes": scopes(),
              "initialization": initialization_order(), "feed": feeding(),
              "gradient": one_gradient_step(),
              "summary": summary_independence(output / "summary-examples"),
              "optimizer": optimizer_steps()}
    (output / "mechanisms.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    standard = train_parabola(output / "bias-point-one", bias_value=.1)
    zero = train_parabola(output / "bias-zero", bias_value=0.)
    print(json.dumps({"mechanisms": "passed", "bias_point_one_final_mse": standard["loss_log"][-1]["mse"],
                      "bias_zero_final_mse": zero["loss_log"][-1]["mse"]}), flush=True)
    return result, standard, zero

if __name__ == "__main__":
    run_all()
