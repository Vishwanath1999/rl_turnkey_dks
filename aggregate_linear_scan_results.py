import csv
from pathlib import Path

base = Path('/Users/viswanathansankar/Library/CloudStorage/OneDrive-DanmarksTekniskeUniversitet/Experiment Codes')
source_dir = base / 'data' / '17 Aug data'
out_dir = base / 'rl_fpgs_results'
result_dir = base / 'rl_fpgs_results' / '17 Aug'

cases = [
    ('fast', source_dir / 'data_bw_fast.csv', result_dir / 'soliton_test_results_fast.csv'),
    ('slow', source_dir / 'data_bw_slow.csv', result_dir / 'soliton_test_results_slow.csv'),
    ('slowww', source_dir / 'data_bw_slowww.csv', result_dir / 'soliton_test_results_slowww.csv'),
]

for suffix, data_path, result_path in cases:
    with data_path.open(newline='') as f:
        data_rows = list(csv.DictReader(f))

    with result_path.open(newline='') as f:
        result_rows = list(csv.DictReader(f))

    test_map = {int(row['test_number']): str(row['result']).strip() for row in result_rows}

    scan_id = 0
    prev_time = None
    for row in data_rows:
        t = float(row['time_ms'])
        if prev_time is not None and t < prev_time:
            scan_id += 1
        elif prev_time is None:
            scan_id = 1
        row['scan_id'] = str(scan_id)
        row['scan_result'] = test_map.get(scan_id, '')
        prev_time = t

    fieldnames = list(data_rows[0].keys()) if data_rows else []
    if 'scan_id' not in fieldnames:
        fieldnames.extend(['scan_id'])
    if 'scan_result' not in fieldnames:
        fieldnames.extend(['scan_result'])

    output_path = out_dir / f'data_bw_{suffix}_with_scan_result.csv'
    with output_path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(data_rows)

    print(f'Created: {output_path}')
    print(f'  scans found: {max(int(r["scan_id"]) for r in data_rows) if data_rows else 0}')
    print(f'  pass count: {sum(1 for r in data_rows if r.get("scan_result") == "PASS")}')
    print(f'  fail count: {sum(1 for r in data_rows if r.get("scan_result") == "FAIL")}')
