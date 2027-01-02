"""One rule for all loose hair (Physics Director; fitted on the high updo and the long loose hair).
Stiffness .0265 along a curve: full from the scalp to 22% of the strand, falling straight to SOFT by 35%, SOFT to the tip.
SOFT = .03 * (length / 57 cm)^3, length = the group's median strand length: droop under own weight goes with length^3 / stiffness,
so every length hangs alike. Friction 1.0 (static and kinetic). Collision radius per group: 2.1 cm, but .5 for thin face strands.

rule.py SETTINGS.json group=cm ...     e.g.  rule.py updo.json face=28 waves=65     writes the curves into the file"""
import json
import sys


def soft(cm):
    return round(.03 * (cm / 57) ** 3, 5)


def curve(cm):
    return [[0, 1], [.22, 1], [.35, soft(cm)], [1, soft(cm)]]


if __name__ == '__main__':
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    with open(sys.argv[1], encoding='utf-8') as f:
        c = json.load(f)
    for a in sys.argv[2:]:
        g, cm = a.split('=')
        c['groups'][g].update(bend=.0265, curve=curve(float(cm)))
        print(g, cm, 'cm', c['groups'][g]['curve'])
    with open(sys.argv[1], 'w', encoding='utf-8', newline='\n') as f:
        json.dump(c, f, indent=1, allow_nan=False)
        f.write('\n')
