from pathlib import Path
import urllib.request
destination=Path("data/mnist.npz")
destination.parent.mkdir(exist_ok=True)
if not destination.exists():
    with urllib.request.urlopen("https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz",timeout=120) as response:
        destination.write_bytes(response.read())
print(destination)
