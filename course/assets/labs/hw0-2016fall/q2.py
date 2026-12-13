"""HW0 Q2: rotate an image by 180 degrees and write ans2.png."""
from pathlib import Path
import argparse
from PIL import Image

def rotate_image(input_path, output_path="ans2.png"):
    with Image.open(input_path) as image:
        rotated = image.transpose(Image.Transpose.ROTATE_180)
        rotated.save(output_path, format="PNG")
    return Path(output_path)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_path")
    args = parser.parse_args()
    rotate_image(args.input_path)

if __name__ == "__main__":
    main()
