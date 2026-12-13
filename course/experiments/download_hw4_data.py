"""Download the three original files linked in the official HW4 Colab."""
from pathlib import Path
import argparse
import urllib.request
import shutil

FILES = {
    "training_label.txt": "1dPHIl8ZnfDz_fxNd2ZeBYedTat2lfxcO",
    "training_nolabel.txt": "1x1rJOX_ETqnOZjdMAbEE2pqIjRNa8xcc",
    "testing_data.txt": "16CtnQwSDCob9xmm6EdHHR7PNFNiOrQ30",
}

def download(output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, ident in FILES.items():
        path = output_dir / name
        if path.exists():
            print("already available:", path)
            continue
        url = "https://drive.google.com/uc?export=download&id=" + ident
        request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        print("downloading", name, flush=True)
        with urllib.request.urlopen(request, timeout=180) as response, path.open("wb") as f:
            shutil.copyfileobj(response, f)
        print(name, path.stat().st_size, "bytes", flush=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("data"))
    download(parser.parse_args().output_dir)
