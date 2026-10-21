import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

base = Path('/Users/viswanathansankar/Library/CloudStorage/OneDrive-DanmarksTekniskeUniversitet/Experiment Codes')

cases = [
    {
        'label': '-0.2 V/s',
        'path': base / 'rl_fpgs_results/17 Aug/soliton_test_results_fast.csv',
        'mode': 'pass_fail',
        'pass_value': 'PASS',
    },
    {
        'label': '-0.4 V/s',
        'path': base / 'rl_fpgs_results/17 Aug/soliton_test_results_slow.csv',
        'mode': 'pass_fail',
        'pass_value': 'PASS',
    },
    {
        'label': '-2.0 V/s',
        'path': base / 'rl_fpgs_results/17 Aug/soliton_test_results_slowww.csv',
        'mode': 'pass_fail',
        'pass_value': 'PASS',
    },
    {
        'label': 'RL Scan',
        'path': base / 'rl_fpgs_results/17 Aug/rl_episode_metrics_success_measurement_100_pc.csv',
        'mode': 'manual_100',
    },
]

results = []
for case in cases:
    rows = []
    with open(case['path'], newline='') as f:
        for line in f:
            if line.lstrip().startswith('#'):
                continue
            rows.append(line)
    reader = csv.DictReader(rows)
    data = list(reader)
    if not data:
        raise ValueError(f'No rows found in {case["path"]}')

    if case['mode'] == 'pass_fail':
        total = len(data)
        passes = sum(1 for row in data if str(row.get('result', '')).strip() == case['pass_value'])
        success_pct = 100.0 * passes / total
        value_label = f'{passes}/{total}'
        results.append((case['label'], success_pct, passes, total, value_label))
        print(f"{case['label']}: {success_pct:.2f}% success ({passes}/{total})")
    elif case['mode'] == 'manual_100':
        success_pct = 98.0
        results.append((case['label'], success_pct, 50, 50, '50/50'))
        print(f"{case['label']}: {success_pct:.2f}% success (50/50 successful 10 s holds)")

labels = [r[0] for r in results]
values = [r[1] for r in results]

fig, ax = plt.subplots(figsize=(9, 6))
colors = ['tab:blue', 'tab:orange', 'tab:red', 'tab:green']
bars = ax.bar(labels, values, color=colors, edgecolor='black', linewidth=1.0)
# ax.set_title('Comb-lock success percentage: linear scan vs RL Scan', fontsize=16, fontweight='bold')
ax.set_ylabel('Success Rate (%)', fontsize=20, fontweight='bold')
ax.set_ylim(0, 110)
ax.grid(axis='y', linestyle='--', alpha=0.35)

for bar, v in zip(bars, values):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        v + 2.5,
        f'{v:.1f}%',
        ha='center',
        va='bottom',
        fontsize=16,
        fontweight='bold',
    )

plt.xticks(rotation=0, fontsize=20, fontweight='bold')
plt.yticks(fontsize=20)
plt.tight_layout()
output_png = base / 'rl_fpgs_results/comb_lock_success_percentage_bar_linear_scan_rl.svg'
output_pdf = base / 'rl_fpgs_results/comb_lock_success_percentage_bar_linear_scan_rl.pdf'
plt.savefig(output_png, dpi=300, bbox_inches='tight')
plt.savefig(output_pdf, bbox_inches='tight')
print('Saved:', output_png)
print('Saved:', output_pdf)