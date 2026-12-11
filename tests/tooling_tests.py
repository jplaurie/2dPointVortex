"""Smoke-test the generator, plotting notebooks, and movie renderer.

Requires the optional plotting/movie dependencies documented in README.md.
Run from the repository root: python3 tests/tooling_tests.py build/release
"""
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from PIL import Image


def checked(command, **kwargs):
    result = subprocess.run([str(arg) for arg in command], text=True, capture_output=True,
                            timeout=120, **kwargs)
    assert result.returncode == 0, result.stdout + result.stderr
    return result


def execute_notebook(path, replacements):
    notebook = json.loads(Path(path).read_text())
    sources = [''.join(cell['source']) for cell in notebook['cells']
               if cell['cell_type'] == 'code']
    namespace = {}
    for source in sources:
        for old, new in replacements.items():
            source = source.replace(old, new)
        exec(compile(source, str(path), 'exec'), namespace)
    namespace['plt'].close('all')


def main(build):
    repo = Path.cwd()
    build = Path(build).resolve()
    with tempfile.TemporaryDirectory(prefix='point_vortex_tooling_test_') as temporary:
        root = Path(temporary)
        os.environ['MPLCONFIGDIR'] = str(root / 'mplconfig')
        os.environ['MPLBACKEND'] = 'Agg'
        for geometry in ('infinite', 'periodic_x', 'periodic', 'disk'):
            directory = root / geometry
            initial = directory / 'nested/initial.dat'
            checked([build / 'point_vortex_initial', '--geometry', geometry, '--case', 'random',
                     '--count', '6', '--min-separation', '.05', '--output', initial])
            params = root / (geometry + '.params')
            params.write_text(f'boundaryCondition {geometry}\ninitialCondition file\n'
                              f'initialConditionFile {initial}\n'
                              'integrator rk4\ntimeStep 0.00001\nendTime 0.00002\noutputTime 0.00001\n'
                              'numThreads 1\n'
                              f'runDirectory {directory}\n')
            checked([build / 'point_vortex_cpu', params])
            figures = directory / 'figures'
            configuration = figures / 'vortices.pdf'
            diagnostics = figures / 'diagnostics.pdf'
            movie = figures / 'vortices.mp4'
            notebook_settings = {
                "RUN_DIRECTORY = ROOT / 'runs/default'":
                    f'RUN_DIRECTORY = Path({str(directory)!r})',
                'USE_TEX = True': 'USE_TEX = False',
            }
            execute_notebook(repo / 'scripts/vortices.ipynb', {
                **notebook_settings,
                'FRAMES = [-1]': 'FRAMES = [0, -1]',
            })
            execute_notebook(repo / 'scripts/diagnostics.ipynb', notebook_settings)
            checked([sys.executable, repo / 'scripts/movie_vortices.py',
                     '--run-dir', directory, '--frames', '0', '-1', '--dpi', '50', '--fps', '4',
                     '--output', movie, '--no-tex'])
            assert configuration.stat().st_size > 100
            assert diagnostics.stat().st_size > 100
            assert movie.stat().st_size > 100
            print(f'{geometry}: generator, notebooks, and movie passed', flush=True)

        # Bad data and empty selections must fail before destroying an existing movie.
        movie_script = repo / 'scripts/movie_vortices.py'
        unordered = root / 'unordered.csv'
        unordered.write_text('time,x,y,circulation\n1,0,0,1\n0,0,0,1\n')
        empty = root / 'empty.csv'
        empty.write_text('time,frame,x,y,circulation\n')
        sentinel = root / 'protected.mp4'
        sentinel.write_text('existing movie')
        for trajectory, error in ((unordered, 'not ordered'), (empty, 'no saved vortex')):
            result = subprocess.run(
                [sys.executable, str(movie_script), '--input', str(trajectory),
                 '--output', str(sentinel), '--no-tex'],
                text=True, capture_output=True, timeout=30)
            assert result.returncode != 0 and error in result.stderr, result.stderr
            assert sentinel.read_text() == 'existing movie'

        # Time-only CSVs remain usable and an explicit frame list controls playback order.
        time_only = root / 'time_only.csv'
        with (root / 'disk/trajectory.csv').open(newline='') as stream:
            rows = list(csv.DictReader(stream))
        with time_only.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=['time', 'x', 'y', 'circulation'],
                                    extrasaction='ignore')
            writer.writeheader()
            writer.writerows(dict(row, circulation='0') for row in rows)
        linked_output = root / 'linked.mp4'
        os.link(time_only, linked_output)
        original = time_only.read_bytes()
        result = subprocess.run(
            [sys.executable, str(movie_script), '--input', str(time_only),
             '--output', str(linked_output), '--no-tex'],
            text=True, capture_output=True, timeout=30)
        assert result.returncode != 0 and 'must differ' in result.stderr, result.stderr
        assert time_only.read_bytes() == original

        gif = root / 'time_only.gif'
        checked([sys.executable, movie_script, '--input', time_only, '--geometry', 'disk',
                 '--frames', '-1', '0', '--output', gif, '--dpi', '50', '--no-tex'])
        with Image.open(gif) as animation:
            assert animation.n_frames == 2

        for args in (['0'], ['-1'], ['3junk'], ['2', '0'], ['2', 'bad']):
            result = subprocess.run([str(build / 'point_vortex_benchmark'), *args],
                                    capture_output=True, timeout=30)
            assert result.returncode == 1
    print('all tooling tests passed')


if __name__ == '__main__':
    main(sys.argv[1])
