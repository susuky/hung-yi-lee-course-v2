"""A small, explicit preprocessing example for the linked sentence-completion HW.

Run: python preprocess_example.py training/*.TXT --encoding utf-8 > training.txt
This implements the rules described in the accompanying lesson.
"""
import argparse
import glob
import re
from pathlib import Path


def preprocess(text):
    text = text.replace('\r', '').replace('\t', ' ')
    text = re.sub(r'\[[^\]]*\]', ' ', text, flags=re.S)
    text = re.sub(r'-+', ' ', text)
    text = re.sub(r'[.!?;()"]', '\n', text)
    for piece in text.splitlines():
        words = re.findall(r'[a-z0-9]+', piece.lower())
        if len(words) >= 2:
            yield '<s> ' + ' '.join(words) + ' </s>'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('inputs', nargs='+', help='File names or glob patterns')
    parser.add_argument('--encoding', default='utf-8')
    args = parser.parse_args()
    files = sorted({name for pattern in args.inputs for name in glob.glob(pattern)})
    if not files:
        parser.error('No input file matched the supplied paths.')
    for name in files:
        for sentence in preprocess(Path(name).read_text(encoding=args.encoding)):
            print(sentence)


if __name__ == '__main__':
    main()
