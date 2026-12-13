# -*- coding: utf-8 -*-
"""ML2021 Colab and PyTorch companion examples. Run from the project root.

Sources: https://speech.ee.ntu.edu.tw/~hylee/ml/ml2021-course-data/hw/Colab/Google_Colab_Tutorial.pdf
Notebook: notebooks/colab-notebook-workflow-2021.ipynb
"""

# %% 1
from pathlib import Path
import json
import math
import os
import platform
import torch
from IPython import get_ipython
from IPython.core.interactiveshell import InteractiveShell

ip = get_ipython() or InteractiveShell.instance()
MAX_DIM = 0
KEEPDIM = False
IMAGE_BATCH = 512
IMAGE_HEIGHT = 244
IMAGE_WIDTH = 244
torch.manual_seed(7)
original_cwd = Path.cwd()
lab_root = original_cwd / "experiments" / "output" / "colab-notebook-workflow-2021"
lab_root.mkdir(parents=True, exist_ok=True)
results = {"python": platform.python_version(), "torch": torch.__version__}
print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("Output directory:", lab_root)

# %% 2
runtime_dir = lab_root / "runtime-demo"
child_dir = runtime_dir / "child"
saved_dir = lab_root / "saved-demo" / "ML2021"
child_dir.mkdir(parents=True, exist_ok=True)
saved_dir.mkdir(parents=True, exist_ok=True)
os.chdir(runtime_dir)
print("Before !cd:", Path.cwd().name)

# %% 3
ip.system("cd child")
print("After !cd:", Path.cwd().name)
results["shell_cd_kept_parent"] = Path.cwd() == runtime_dir

# %% 4
ip.run_line_magic("cd", "child")
print("After %cd:", Path.cwd().name)
results["magic_cd_entered_child"] = Path.cwd() == child_dir
ip.run_line_magic("cd", "..")

# %% 5
Path("result.txt").write_text("first copy in runtime-demo", encoding="utf-8")
first_path = Path("result.txt").resolve()
os.chdir(saved_dir)
Path("result.txt").write_text("second copy in saved-demo/ML2021", encoding="utf-8")
second_path = Path("result.txt").resolve()
print(first_path.relative_to(lab_root), "->", first_path.read_text(encoding="utf-8"))
print(second_path.relative_to(lab_root), "->", second_path.read_text(encoding="utf-8"))
results["relative_files"] = [
    {"path": str(p.relative_to(lab_root)), "text": p.read_text(encoding="utf-8")}
    for p in (first_path, second_path)
]
try:
    saved_dir.mkdir()
except FileExistsError:
    print("ML2021 already exists; its existing files are still here.")
os.chdir(original_cwd)

# %% 6
score = 3
answer = score * 2
score = 10
print("Before rerunning answer = score * 2:", answer)
answer = score * 2
print("After rerunning:", answer)
results["cell_state"] = {"before_recompute": 6, "after_recompute": answer}

# %% 7
x = torch.tensor([[1, 2, 3], [5, 6, 4]])
global_max = torch.max(x)
print(x)
print("maximum:", global_max.item(), "shape:", tuple(global_max.shape))
results["global_max"] = global_max.item()

# %% 8
b = torch.tensor([[1, 2, 7], [5, 6, 4]])
values, indices = torch.max(b, dim=MAX_DIM, keepdim=KEEPDIM)
print("input:", b.tolist())
print("dim:", MAX_DIM, "keepdim:", KEEPDIM)
print("values:", values.tolist(), "shape:", tuple(values.shape))
print("indices:", indices.tolist(), "dtype:", indices.dtype)
results["chosen_reduction"] = {
    "dim": MAX_DIM, "keepdim": KEEPDIM,
    "values": values.tolist(), "indices": indices.tolist(),
    "shape": list(values.shape)
}

# %% 9
reductions = []
for dim in (0, 1):
    for keepdim in (False, True):
        v, i = torch.max(b, dim=dim, keepdim=keepdim)
        row = {"dim": dim, "keepdim": keepdim, "values": v.tolist(),
               "indices": i.tolist(), "shape": list(v.shape)}
        reductions.append(row)
        print(row)
results["all_reductions"] = reductions

# %% 10
y = torch.tensor([[2, 4, 6], [1, 3, 5]])
pairwise = torch.max(x, y)
print("x:", x.tolist())
print("y:", y.tolist())
print("elementwise maximum:", pairwise.tolist())
results["elementwise_max"] = pairwise.tolist()

# %% 11
a = torch.arange(20.0).reshape(4, 5)
p = (torch.empty(5, dtype=a.dtype), torch.empty(5, dtype=torch.long))
calls = [
    ("max(a, 0)", lambda: torch.max(a, 0)),
    ("max(input=a, dim=0)", lambda: torch.max(input=a, dim=0)),
    ("max(a, 0, False)", lambda: torch.max(a, 0, False)),
    ("max(a, 0, keepdim=True)", lambda: torch.max(a, 0, keepdim=True)),
    ("max(a, 0, False, out=p)", lambda: torch.max(a, 0, False, out=p)),
]
valid_calls = []
for name, call in calls:
    v, i = call()
    item = {"call": name, "values": v.tolist(), "indices": i.tolist(),
            "shape": list(v.shape)}
    valid_calls.append(item)
    print(item)
results["valid_max_calls"] = valid_calls

# %% 12
invalid_calls = [
    ("max(a, 0, False, p)", lambda: torch.max(a, 0, False, p)),
    ("max(a, True)", lambda: torch.max(a, True)),
]
invalid_results = []
for name, call in invalid_calls:
    try:
        call()
    except TypeError as e:
        row = {"call": name, "error": type(e).__name__, "message": str(e).splitlines()[0]}
        invalid_results.append(row)
        print(row)
results["invalid_max_calls"] = invalid_results

# %% 13
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
model = torch.nn.Linear(5, 1).to(device)
with torch.no_grad():
    model.weight.fill_(1.0)
    model.bias.zero_()
input_vector = torch.tensor([1., 2., 3., 4., 5.], device=device)
output = model(input_vector)
print("model:", next(model.parameters()).device, "input:", input_vector.device)
print("output:", output.detach().cpu().tolist(), "shape:", tuple(output.shape))
results["device_example"] = {"device": str(device), "output": output.detach().cpu().tolist(),
                             "shape": list(output.shape)}

# %% 14
left = torch.arange(20.).reshape(4, 5)
right = torch.arange(20.).reshape(5, 4)
try:
    left + right
except RuntimeError as e:
    print(type(e).__name__ + ":", str(e))
    results["shape_error"] = str(e)
aligned = right.transpose(0, 1)
added = left + aligned
with_batch_axis = added.unsqueeze(0)
restored = with_batch_axis.squeeze(0)
print("aligned:", tuple(aligned.shape))
print("sum:", added.tolist())
print("unsqueeze(0):", tuple(with_batch_axis.shape), "squeeze(0):", tuple(restored.shape))
results["shape_example"] = {"aligned": list(aligned.shape), "sum": added.tolist(),
                            "with_batch_axis": list(with_batch_axis.shape)}

# %% 15
bytes_per_value = torch.tensor(0, dtype=torch.float32).element_size()
memory_rows = []
for batch in (IMAGE_BATCH, 128, 32, 1):
    count = batch * 3 * IMAGE_HEIGHT * IMAGE_WIDTH
    byte_count = count * bytes_per_value
    row = {"batch": batch, "values": count, "bytes": byte_count,
           "MiB": byte_count / (1024 ** 2)}
    memory_rows.append(row)
    print(row)
results["input_memory"] = memory_rows

# %% 16
tiny_images = torch.arange(10 * 3 * 4 * 4, dtype=torch.float32).reshape(10, 3, 4, 4)
one_image = tiny_images[0]
one_batch = one_image.unsqueeze(0)
loader = torch.utils.data.DataLoader(tiny_images, batch_size=4, shuffle=False)
batch_shapes = [list(batch.shape) for batch in loader]
print("one image:", tuple(one_image.shape))
print("one-image batch:", tuple(one_batch.shape))
print("DataLoader batches:", batch_shapes)
results["batch_example"] = {"one_image": list(one_image.shape),
                            "one_batch": list(one_batch.shape), "batches": batch_shapes}

# %% 17
logits = torch.zeros((5, 5), dtype=torch.float64)
labels_float = torch.Tensor([1, 2, 3, 4, 0])
criterion = torch.nn.CrossEntropyLoss()
try:
    criterion(logits, labels_float)
except RuntimeError as e:
    print(type(e).__name__ + ":", str(e))
    results["class_index_dtype_error"] = str(e)
labels = labels_float.long()
loss = criterion(logits, labels)
print("labels dtype:", labels.dtype)
print("cross entropy:", loss.item())
print("hand calculation log(5):", math.log(5))
results["class_index_loss"] = {"labels": labels.tolist(), "loss": loss.item(),
                              "hand_log_5": math.log(5)}

# %% 18
probability_targets = torch.nn.functional.one_hot(labels, num_classes=5).to(logits.dtype)
probability_loss = criterion(logits, probability_targets)
print("target shape:", tuple(probability_targets.shape))
print("target dtype:", probability_targets.dtype)
print("row sums:", probability_targets.sum(dim=1).tolist())
print("probability-target loss:", probability_loss.item())
results["probability_target_loss"] = probability_loss.item()

# %% 19
results["settings"] = {"max_dim": MAX_DIM, "keepdim": KEEPDIM,
                       "image_batch": IMAGE_BATCH, "image_height": IMAGE_HEIGHT,
                       "image_width": IMAGE_WIDTH}
result_path = lab_root / "results.json"
result_path.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print("Saved:", result_path)
print("Read back global max:", json.loads(result_path.read_text(encoding="utf-8"))["global_max"])
