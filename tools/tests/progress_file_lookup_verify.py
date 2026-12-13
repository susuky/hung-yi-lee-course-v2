"""Compare cached production lookups with the existing path-containment rules."""
from pathlib import Path
import sys
import tempfile

ROOT = (Path(__file__).resolve().parents[2] / 'course')
sys.path.insert(0, str(ROOT.parent / 'tools'))
from build_progress import local_file, local_files


def verify():
    with tempfile.TemporaryDirectory(prefix='lecture-progress-') as temporary:
        base = Path(temporary)
        root = base / 'site'
        (root / 'sub').mkdir(parents=True)
        (root / 'inside.txt').write_text('inside', encoding='utf-8')
        (root / 'sub' / 'figure.svg').write_text('<svg/>', encoding='utf-8')
        (base / 'outside.txt').write_text('outside', encoding='utf-8')
        examples = ['', None, [], 'https://example.test/a', '../outside.txt',
                    'inside.txt', 'sub/figure.svg', 'sub/../inside.txt',
                    'sub', 'missing.txt', 'missing-dir/file.txt', 'inside.txt/file.txt']
        symlinks = 0
        try:
            (root / 'external-link').symlink_to(base / 'outside.txt')
            (root / 'internal-link').symlink_to(root / 'inside.txt')
            (root / 'external-folder').symlink_to(base, target_is_directory=True)
            examples.extend(['external-link', 'internal-link', 'external-folder/outside.txt'])
            symlinks = 3
        except OSError:
            pass
        lookup = local_files(root)
        for value in examples:
            expected = local_file(root, value)
            assert lookup(value) == expected, (value, expected)
            assert lookup(value) == expected, ('repeated', value, expected)
        assert lookup('inside.txt')
        assert not lookup('../outside.txt')
        print(f'PASS: {len(examples)} paths, repeated lookups, {symlinks} symbolic-link cases', flush=True)


if __name__ == '__main__':
    verify()
