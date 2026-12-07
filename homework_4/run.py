"""Reproduce HW4 empirical results from bundled, checksum-verified inputs."""
from pathlib import Path
import argparse
import gzip
import hashlib
import json
import platform
import sys

ROOT = Path(__file__).resolve().parent


def check_inputs():
    manifest = json.loads((ROOT / 'data_manifest.json').read_text())
    for entry in manifest['files']:
        data = (ROOT / entry['path']).read_bytes()
        if hashlib.sha256(data).hexdigest() != entry['sha256']:
            raise ValueError(f"Input checksum mismatch: {entry['path']}")
        if 'uncompressed_sha256' in entry:
            if hashlib.sha256(gzip.decompress(data)).hexdigest() != entry['uncompressed_sha256']:
                raise ValueError('Uncompressed fairness data checksum mismatch')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--part', choices=['all', 'q2', 'q3'], default='all')
    parser.add_argument('--jobs', type=int, default=4, help='Parallel bootstrap workers')
    parser.add_argument('--bootstrap-reps', type=int, default=1000)
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'results')
    a = parser.parse_args()
    if a.jobs < 1 or a.bootstrap_reps < 2:
        parser.error('jobs must be positive and bootstrap-reps at least 2')
    check_inputs()
    a.output_dir.mkdir(parents=True, exist_ok=True)
    if a.part in ['all', 'q2']:
        from q2_att import run
        run(ROOT / 'data', a.output_dir, a.bootstrap_reps, a.jobs)
    if a.part in ['all', 'q3']:
        from q3_fairness import run
        run(ROOT / 'data' / 'fairness_data.csv.gz', a.output_dir)
    import numpy, pandas, scipy, sklearn, matplotlib, joblib
    metadata = {
        'python': sys.version.split()[0], 'platform': platform.platform(),
        'part': a.part, 'bootstrap_reps': a.bootstrap_reps, 'jobs': a.jobs,
        'libraries': {m.__name__: m.__version__ for m in
                      [numpy, pandas, scipy, sklearn, matplotlib, joblib]},
    }
    (a.output_dir / 'run_metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print('Results:', a.output_dir.resolve())


if __name__ == '__main__':
    main()
