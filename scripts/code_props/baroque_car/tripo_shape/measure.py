"""Measure a Tripo car, so that build.py --tripo can rebuild it crisp.

    python measure.py --glb baroque_car.glb --work out/tripo_shape
    python ../build.py --tripo out/tripo_shape --out out/car
"""
import argparse, os, shutil, subprocess, sys
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument('--glb', required=True, help='the Tripo model after prep_prop.py'); ap.add_argument('--work', required=True, help='folder for the measurements'); ap.add_argument('--from-step', type=int, default=1, help='start again at this step')
a = ap.parse_args(); here = os.path.dirname(os.path.abspath(__file__)); os.makedirs(a.work, exist_ok=True); dst = os.path.join(a.work, 'tripo.glb')
if a.from_step == 1 and os.path.abspath(a.glb) != os.path.abspath(dst): shutil.copyfile(a.glb, dst)
for i, s in enumerate(('s1_maps', 's2_smooth', 's3_gold', 's4_rays', 's5_body', 's6_end_maps', 's7_ends', 's8_sheets'), 1):
    if i >= a.from_step: print(f'--- step {i}: {s}', flush=True); subprocess.run([sys.executable, os.path.join(here, s+'.py')], cwd=a.work, check=True)
