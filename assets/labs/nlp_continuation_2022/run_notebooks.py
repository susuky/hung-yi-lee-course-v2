"""Execute the bundled notebooks with standard nbclient and their local data."""
from pathlib import Path
import argparse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--group', choices=['a', 'b', 'all'], default='all')
    parser.add_argument('--setting', choices=['default', 'custom', 'all'], default='all')
    parser.add_argument('--kernel', default='python3')
    parser.add_argument('--timeout', type=int, default=1800)
    args = parser.parse_args()
    import nbformat
    from nbclient import NotebookClient
    lab = Path(__file__).resolve().parent
    destination = lab / 'executed'
    destination.mkdir(exist_ok=True)
    groups = ['a', 'b'] if args.group == 'all' else [args.group]
    settings = ['default', 'custom'] if args.setting == 'all' else [args.setting]
    for group in groups:
        for setting in settings:
            name = f'nlp-{group}-{setting}.ipynb'
            notebook = nbformat.read(lab / name, as_version=4)
            NotebookClient(notebook, timeout=args.timeout, kernel_name=args.kernel,
                           resources={'metadata': {'path': str(lab)}}).execute()
            nbformat.write(notebook, destination / name)
            print('Executed', destination / name, flush=True)


if __name__ == '__main__':
    main()
