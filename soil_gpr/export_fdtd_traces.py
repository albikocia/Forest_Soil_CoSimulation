"""Export genuine gprMax receiver Ey samples from daily HDF5 outputs.

Run from the forest_soil_cosim project folder with its Python virtual environment:
    python export_fdtd_traces.py

This reads outputs/example/gprmax_inputs/soil_day_XXX.h5 and creates
outputs/example/fdtd_traces/day_XXX.csv plus manifest.json.  It does not
modify source HDF5 files or the older preview_traces/ directory.
"""

import argparse
import csv
import json
import math
import re
from pathlib import Path

import h5py


def export(input_dir: Path, output_dir: Path, expected_days: int = 14) -> None:
    candidates = list(input_dir.glob('soil_day_*.h5'))
    matched = []
    for path in candidates:
        match = re.fullmatch(r'soil_day_(\d{3})\.h5', path.name)
        if match:
            matched.append((int(match.group(1)), path))
    matched.sort()

    days = [day for day, _ in matched]
    expected = list(range(1, expected_days + 1))
    if days != expected:
        raise RuntimeError(
            f'Expected daily gprMax HDF5 files for days 1 through {expected_days}. '
            f'Found days: {days}. Look inside {input_dir}'
        )

    # Validate all sources before creating any output files.
    metadata = []
    for day, path in matched:
        with h5py.File(path, 'r') as hf:
            if 'rxs/rx1/Ey' not in hf:
                raise RuntimeError(f'Missing rxs/rx1/Ey in {path}')
            dataset = hf['rxs/rx1/Ey']
            if dataset.ndim != 1 or dataset.shape[0] == 0:
                raise RuntimeError(f'Unexpected receiver data shape: {path}: {dataset.shape}')
            dt = float(dataset.attrs.get('SampleInterval', hf.attrs.get('dt', 0)))
            offset = float(dataset.attrs.get('TimeSampleOffset', 0))
            if not math.isfinite(dt) or dt <= 0 or not math.isfinite(offset):
                raise RuntimeError(f'Invalid time metadata in {path}')
            metadata.append({
                'day': day,
                'source_file': path.name,
                'n_samples': int(dataset.shape[0]),
                'dt_seconds': dt,
                'time_offset_seconds': offset,
                'component': 'Ey',
                'receiver': 'rx1',
                'source': 'gprMax FDTD HDF5',
            })

    output_dir.mkdir(parents=True, exist_ok=True)
    for (day, path), info in zip(matched, metadata):
        with h5py.File(path, 'r') as hf:
            values = hf['rxs/rx1/Ey'][:]
        destination = output_dir / f'day_{day:03d}.csv'
        with destination.open('w', newline='', encoding='utf-8') as stream:
            writer = csv.writer(stream)
            writer.writerow(['time_ns', 'Ey_field'])
            for idx, amp in enumerate(values):
                t_ns = (info['time_offset_seconds'] + idx * info['dt_seconds']) * 1e9
                writer.writerow([f'{t_ns:.12g}', f'{float(amp):.9g}'])
        print(f'Exported Day {day:02d}: {len(values)} genuine FDTD samples -> {destination}')

    (output_dir / 'manifest.json').write_text(
        json.dumps({'description': 'Genuine gprMax HDF5 receiver Ey exports; NOT preview traces',
                    'cases': metadata}, indent=2),
        encoding='utf-8',
    )
    print(f'\nSuccess: {len(matched)} days exported to {output_dir}')
    print('The original .h5 files and the preview_traces folder were not modified.')


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path, default=root / 'outputs/example/gprmax_inputs')
    parser.add_argument('--output-dir', type=Path, default=root / 'outputs/example/fdtd_traces')
    parser.add_argument('--expected-days', type=int, default=14)
    args = parser.parse_args()
    if args.expected_days < 1:
        parser.error('--expected-days must be positive')
    export(args.input_dir, args.output_dir, args.expected_days)


if __name__ == '__main__':
    main()
