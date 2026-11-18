import os
os.environ["KERAS_BACKEND"] = "torch"  # 放在 import keras 前
from pathlib import Path
import json, time, platform
import numpy as np
import torch
import keras
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
torch.set_num_threads(2)
keras.utils.set_random_seed(2017)
ROOT = Path.cwd()
if ROOT.name == "notebooks":
    ROOT = ROOT.parent
OUT = ROOT / "experiments/output/20261114-keras-mnist"
FIG = ROOT / "assets/figures/20261114-keras-mnist"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
print("Python", platform.python_version(), "Keras", keras.__version__,
      "backend", keras.backend.backend(), "PyTorch", torch.__version__)

with np.load(ROOT / "sources/data/keras-mnist-2017/mnist.npz", allow_pickle=False) as data:
    raw_train, labels_train = data["x_train"], data["y_train"]
    raw_test, labels_test = data["x_test"], data["y_test"]
print("original train:", raw_train.shape, labels_train.shape)
print("original test:", raw_test.shape, labels_test.shape)
print("dtype/range:", raw_train.dtype, int(raw_train.min()), int(raw_train.max()))
print("first training label:", int(labels_train[0]))

flat_train = raw_train.reshape(-1, 784).astype("float32") / 255.0
flat_test = raw_test.reshape(-1, 784).astype("float32") / 255.0
all_y = keras.utils.to_categorical(labels_train, 10)
y_test = keras.utils.to_categorical(labels_test, 10)
x_train, x_valid = flat_train[:50000], flat_train[50000:]
y_train, y_valid = all_y[:50000], all_y[50000:]
print("train:", x_train.shape, y_train.shape)
print("valid:", x_valid.shape, y_valid.shape)
print("test:", flat_test.shape, y_test.shape)
print("first one-hot:", y_train[0].astype(int).tolist())
print("updates per epoch:", len(x_train) // 100)
print("updates over 20 epochs:", 20 * (len(x_train) // 100))

fig, axes = plt.subplots(2, 5, figsize=(10, 4.4), constrained_layout=True)
for i, ax in enumerate(axes.flat):
    ax.imshow(raw_train[i], cmap="gray", vmin=0, vmax=255)
    ax.set_title(f"train[{i}], label={labels_train[i]}")
    ax.axis("off")
fig.suptitle("MNIST: the first ten training images")
fig.savefig(FIG / "01-training-digits.png", dpi=160)
plt.close(fig)
print("Saved the first ten training images.")

model = keras.Sequential([
    keras.Input(shape=(784,)),
    keras.layers.Dense(500, activation="sigmoid", name="hidden_1"),
    keras.layers.Dense(500, activation="sigmoid", name="hidden_2"),
    keras.layers.Dense(10, activation="softmax", name="digits"),
], name="lecture2017_mnist")
model.summary()
parameters = []
for layer in model.layers:
    kernel, bias = layer.get_weights()
    row = {"layer":layer.name, "kernel":list(kernel.shape),
           "bias":list(bias.shape), "parameters":layer.count_params()}
    parameters.append(row)
    print(row)
print("total parameters:", model.count_params())

model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.001),
              loss="categorical_crossentropy", metrics=["accuracy"])
before = model.predict(x_train[:4], verbose=0)
correct_p = before[np.arange(4), labels_train[:4]]
per_example_ce = -np.log(correct_p)
keras_ce = keras.ops.convert_to_numpy(
    keras.losses.categorical_crossentropy(y_train[:4], before))
print("labels:", labels_train[:4].tolist())
print("correct-class probabilities:", correct_p.tolist())
print("manual CE:", per_example_ce.tolist())
print("Keras CE:", keras_ce.tolist())
print("mean CE:", float(per_example_ce.mean()))

started = time.perf_counter()
history = model.fit(x_train, y_train, batch_size=100, epochs=20,
                    validation_data=(x_valid, y_valid), shuffle=True, verbose=2)
training_seconds = time.perf_counter() - started
hist = {k:[float(x) for x in v] for k,v in history.history.items()}
print("training seconds:", training_seconds)
print("optimizer updates:", int(keras.ops.convert_to_numpy(model.optimizer.iterations)))
print("last epoch:", {k:v[-1] for k,v in hist.items()})

epochs = np.arange(1, 21)
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
for key, name, color in [("loss","train","#126782"),("val_loss","validation","#d55e00")]:
    axes[0].plot(epochs, hist[key], marker="o", ms=3, label=name, color=color)
for key, name, color in [("accuracy","train","#126782"),("val_accuracy","validation","#d55e00")]:
    axes[1].plot(epochs, 100*np.array(hist[key]), marker="o", ms=3, label=name, color=color)
axes[0].set(xlabel="Epoch", ylabel="Mean cross-entropy")
axes[1].set(xlabel="Epoch", ylabel="Accuracy (%)")
for ax in axes:
    ax.set_xticks([1,5,10,15,20])
    ax.grid(alpha=.2)
    ax.legend()
fig.suptitle("784 - 500 sigmoid - 500 sigmoid - 10 softmax")
fig.savefig(FIG / "02-training-history.png", dpi=160)
plt.close(fig)
print("Saved all 20 epochs of training and validation history.")

test_scores = {k:float(v) for k,v in model.evaluate(
    flat_test, y_test, batch_size=100, verbose=0, return_dict=True).items()}
probabilities = model.predict(flat_test, batch_size=100, verbose=0)
predictions = probabilities.argmax(axis=1)
wrong = np.flatnonzero(predictions != labels_test)
print("test:", test_scores)
print("correct / total:", int(np.sum(predictions == labels_test)), len(labels_test))
print("test[0] label / prediction:", int(labels_test[0]), int(predictions[0]))
print("test[0] probabilities:", probabilities[0].tolist())
print("first 12 error indices:", wrong[:12].tolist())
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"width_ratios":[1,2]}, constrained_layout=True)
axes[0].imshow(raw_test[0], cmap="gray", vmin=0, vmax=255)
axes[0].set_title(f"test[0]: true={labels_test[0]}, predicted={predictions[0]}")
axes[0].axis("off")
axes[1].bar(np.arange(10), probabilities[0], color="#126782")
axes[1].set(xlabel="Digit", ylabel="Predicted probability", xticks=np.arange(10), ylim=(0,1.02))
fig.savefig(FIG / "03-one-prediction.png", dpi=160, bbox_inches="tight", pad_inches=.12)
plt.close(fig)

fig, axes = plt.subplots(3, 4, figsize=(9, 7), constrained_layout=True)
for index, ax in zip(wrong[:12], axes.flat):
    ax.imshow(raw_test[index], cmap="gray", vmin=0, vmax=255)
    ax.set_title(f"test[{index}]\ntrue {labels_test[index]}, predicted {predictions[index]}\np={probabilities[index,predictions[index]]:.3f}", fontsize=10)
    ax.axis("off")
fig.suptitle("First twelve test errors (dataset order)")
fig.savefig(FIG / "04-test-errors.png", dpi=160)
plt.close(fig)
print("These images are selected by dataset order, using predictions != labels.")

model_path = OUT / "lecture2017-mnist.keras"
model.save(model_path)
restored = keras.saving.load_model(model_path)
restored_probabilities = restored.predict(flat_test[:10], verbose=0)
reload_difference = float(np.max(np.abs(probabilities[:10]-restored_probabilities)))
print("model:", model_path.relative_to(ROOT).as_posix())
print("maximum probability difference after reloading:", reload_difference)
print("restored optimizer updates:", int(keras.ops.convert_to_numpy(restored.optimizer.iterations)))
results = {
    "source_video":"Lx3l4lOrquw", "executed_at":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),
    "environment":{"python":platform.python_version(),"keras":keras.__version__,"backend":keras.backend.backend(),"torch":torch.__version__,"cpu_threads":2},
    "seed":2017, "architecture":[784,500,500,10], "activations":["sigmoid","sigmoid","softmax"],
    "data_split":{"train":50000,"validation":10000,"test":10000},
    "batch_size":100,"epochs":20,"optimizer":"Adam","learning_rate":.001,
    "parameters":parameters,"total_parameters":model.count_params(),
    "training_seconds":training_seconds,"history":hist,
    "optimizer_updates":int(keras.ops.convert_to_numpy(model.optimizer.iterations)),
    "initial_correct_probabilities":correct_p.tolist(),"initial_per_example_ce":per_example_ce.tolist(),
    "test":test_scores,"test_correct":int(np.sum(predictions==labels_test)),
    "example":{"index":0,"label":int(labels_test[0]),"prediction":int(predictions[0]),"probabilities":probabilities[0].tolist()},
    "first_errors":[{"index":int(i),"label":int(labels_test[i]),"prediction":int(predictions[i]),"probability":float(probabilities[i,predictions[i]])} for i in wrong[:12]],
    "reload_max_probability_difference":reload_difference,
    "model_path":model_path.relative_to(ROOT).as_posix()
}
(OUT / "results.json").write_text(json.dumps(results,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
print("Saved results.json.")

small_x = np.array([[1.,0.],[0.,1.],[1.,1.]])
small_kernel = np.array([[1.,-1.],[2.,3.]])
small_bias = np.array([.5,-.5])
row_outputs = np.stack([row @ small_kernel + small_bias for row in small_x])
batch_outputs = small_x @ small_kernel + small_bias
print("inputs:", small_x.tolist())
print("kernel:", small_kernel.tolist())
print("bias:", small_bias.tolist())
print("one at a time:", row_outputs.tolist())
print("one matrix multiplication:", batch_outputs.tolist())
results["matrix_example"] = {"X":small_x.tolist(),"kernel":small_kernel.tolist(),
                            "bias":small_bias.tolist(),"output":batch_outputs.tolist()}
(OUT / "results.json").write_text(json.dumps(results,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")

reference_ten = model.predict(flat_test[:10], batch_size=10, verbose=0)
model.save(model_path)
same_batch_model = keras.saving.load_model(model_path)
same_batch_ten = same_batch_model.predict(flat_test[:10], batch_size=10, verbose=0)
same_batch_difference = float(np.max(np.abs(reference_ten-same_batch_ten)))
print("same-batch maximum probability difference:",same_batch_difference)
print("saved / reloaded predicted digits:",
      reference_ten.argmax(axis=1).tolist(),same_batch_ten.argmax(axis=1).tolist())
results["reload_same_batch_max_probability_difference"] = same_batch_difference
results["reload_same_batch_predictions"] = same_batch_ten.argmax(axis=1).tolist()
(OUT / "results.json").write_text(json.dumps(results,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
