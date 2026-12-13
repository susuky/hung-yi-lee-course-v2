"""HW0 Q1: sort one zero-based column and write ans1.txt."""
from pathlib import Path
import argparse

def sorted_column(input_path, column):
    if column < 0:
        raise ValueError("column must be zero or greater")
    with Path(input_path).open(encoding="utf-8") as f:
        values = [float(line.split()[column]) for line in f if line.strip()]
    return sorted(values)

def write_answer(values, output_path="ans1.txt"):
    text = ",".join(format(value, ".12g") for value in values) + "\n"
    Path(output_path).write_text(text, encoding="utf-8", newline="\n")
    return text

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("column", type=int)
    parser.add_argument("input_path")
    args = parser.parse_args()
    write_answer(sorted_column(args.input_path, args.column))

if __name__ == "__main__":
    main()
