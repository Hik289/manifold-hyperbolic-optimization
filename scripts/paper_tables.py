"""Print the four main-text tables of the paper from the saved records; no training is run."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT/'results/revision'
TABLES = ROOT/'analysis/tables'
DRIFT = {'static': 'Static', 'heterogeneous': 'Heterogeneous', 'smooth2': 'Smooth 2×',
         'smooth5': 'Smooth 5×', 'smooth8': 'Smooth 8×', 'abrupt8': 'Abrupt 8×'}
TREES = {'binary': 'Binary', '4ary': '4-ary', '8ary': '8-ary', 'variable': 'Variable branching'}


def final(run_id):
    return json.loads((RUNS/run_id/'result.json').read_text())['final']


def records(name):
    with (TABLES/name).open(newline='') as f:
        return {row['run']: row for row in csv.DictReader(f)}


def show(title, header, body):
    print(f'\n{title}\n')
    print('| ' + ' | '.join(header) + ' |')
    print('| :--- |' + ' ---: |'*(len(header)-1))
    for row in body:
        print('| ' + ' | '.join(row) + ' |')


def drift():
    body = []
    for key, name in DRIFT.items():
        fixed, ours = (100*final(f'mechanism_{key}_independent_lorentz_3_{m}')['test_distortion']
                       for m in ('B3', 'B5'))
        body.append([name, f'{fixed:.2f}', f'{ours:.2f}', f'{100*(fixed-ours)/fixed:.1f}%'])
    show('Table 1. Held-out distortion (%) on drifting hierarchies after 2000 updates.',
         ['Condition', 'Fixed-K', 'HyperbolicMomentum', 'Reduction'], body)


def grid():
    found = {key: [] for key in TREES}
    for run in sorted(RUNS.glob('synthetic_*_product_lorentz_*_B5')):
        ours = final(run.name)['distortion_fixed_pairs']
        fixed = final(run.name[:-2]+'B3')['distortion_fixed_pairs']
        found[run.name.split('_')[1]].append(100*(fixed-ours)/fixed)
    found['all'] = [r for key in TREES for r in found[key]]
    body = [[TREES.get(key, 'All families'), f'{sum(r > 0 for r in v)}/{len(v)}',
             f'{sum(v)/len(v):.2f}', f'{max(v):.2f}'] for key, v in found.items()]
    show('Table 2. Tree reconstruction grid: wins of HyperbolicMomentum over Fixed-K '
         'and relative reduction (%) in final distortion.',
         ['Tree family', 'Wins', 'Mean reduction', 'Max reduction'], body)


def heterogeneity():
    runs = records('table4_heterogeneity.csv')
    body = []
    for method, name in [('B3', 'Fixed-K'), ('B4', 'Learned-K'), ('B5', 'HyperbolicMomentum')]:
        row = runs[f'het_br_{method}']
        curvatures = ', '.join(f'{float(row[f"K_g{g}"]):.2f}' for g in range(4))
        body.append([name, f'{100*float(row["final_distortion"]):.2f}', curvatures])
    show('Table 3. Final distortion (%) and learned curvatures of four groups with '
         'branching factors 2, 8, 32, 128.', ['Method', 'Distortion', 'Learned curvatures'], body)


def step_size():
    runs = records('table3_rho_sweep.csv')
    steps = [('1e_3', '1e-3'), ('1e_2', '1e-2'), ('1e_1', '1e-1')]
    body = [[name] + [f'{100*float(runs[f"rho{s}_{method}"]["final_distortion"]):.2f}' for s, _ in steps]
            for method, name in [('B4', 'Learned-K'), ('B5', 'HyperbolicMomentum')]]
    body.append(['Curvature spread of HyperbolicMomentum']
                + [f'{float(runs[f"rho{s}_B5"]["K_std"]):.2f}' for s, _ in steps])
    fixed = 100*float(runs['rho_B3_base']['final_distortion'])
    show(f'Table 4. Final distortion (%) on variable-branching trees after 1000 updates for '
         f'curvature step sizes rho; Fixed-K reaches {fixed:.2f}.',
         ['Curvature step'] + [label for _, label in steps], body)


if __name__ == '__main__':
    drift()
    grid()
    heterogeneity()
    step_size()
