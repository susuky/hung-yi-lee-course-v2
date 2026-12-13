"""Execute both editable Span notebooks with the current Python kernel."""
from pathlib import Path
import json
import sys
import time

import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager

ROOT = Path(__file__).resolve().parents[3]
PREFIX = '20261123-linear-span-uploads-full'


def main():
    rows = []
    for setting in ['default', 'custom']:
        relative = f'notebooks/{PREFIX}-{setting}.ipynb'
        path = ROOT / relative
        nb = nbformat.read(path, as_version=4)
        manager = KernelManager(kernel_name='python3')
        manager.kernel_spec.argv = [sys.executable, '-m', 'ipykernel_launcher', '-f', '{connection_file}']
        started = time.perf_counter()
        NotebookClient(nb, timeout=120, km=manager,
                       resources={'metadata': {'path': str(ROOT)}}).execute()
        errors = [o for c in nb.cells if c.cell_type == 'code'
                  for o in c.outputs if o.output_type == 'error']
        cells = [c for c in nb.cells if c.cell_type == 'code']
        assert not errors
        assert all(c.execution_count is not None for c in cells)
        nbformat.write(nb, path)
        rows.append({'setting': setting, 'path': relative, 'status': 'PASS',
                     'total_cells': len(nb.cells), 'code_cells': len(cells),
                     'executed_code_cells': len(cells), 'errors': len(errors),
                     'html_outputs': sum('text/html' in o.get('data', {})
                                         for c in cells for o in c.outputs),
                     'seconds': time.perf_counter() - started})
        print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
    report = {'status': 'PASS', 'notebooks': rows, 'total_executed_code_cells': sum(r['code_cells'] for r in rows),
              'total_html_outputs': sum(r['html_outputs'] for r in rows),
              'errors': 0, 'calculation': 'Exact Fraction calculations from each notebook CONFIG; Run All recomputes all four groups.',
              'execution_python': sys.executable}
    output = ROOT / 'sources' / 'notes' / f'{PREFIX}-notebook-execution.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(str(output), flush=True)


if __name__ == '__main__':
    main()
