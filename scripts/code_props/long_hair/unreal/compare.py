"""compare.py NEW OLD...: one film against others with the same movement (numbers from film.bin and report.json).
Sudden moves: a guide point's second difference over 0.05 s steps, guides over 1 and 3 cm (only films with the same step can be
compared on these). Difference: where guides are, seen from the head.
Braids and gold: bones and cuffs of the two films against each other."""
import work
import json
import sys
import numpy as np
import grav

WHEN = (('still at start', 0, 1), ('hold 1', 2.6, 3.8), ('hold 2', 6.3, 7.5), ('walk', 8.6, 10.2), ('fast turn', 10.2, 11.2), ('after', 11.2, 13.5))


def load(t):
    R = json.load(open(f'shots/{t}/report.json'))
    F = R['trials']['film']['frames']
    Q, N, G = grav.frames(f'shots/{t}/film.bin')
    H = np.stack([(Q[i] - np.array(F[i][2][:3])) @ grav.quat(F[i][2][3:]) for i in range(len(F))])
    return R, Q, H, N, G, np.array([x[0] for x in F]), np.r_[0, np.cumsum(N)[:-1]]


def main(tags):
    D = {t: load(t) for t in tags}
    for t, (R, Q, H, N, G, T, f) in D.items():
        print(f'== {t}: {len(T)} steps of {T[1] - T[0]:.3f} s')
        for g in np.unique(G):
            m = np.where(G == g)[0]
            J = np.linspace(0, N[m[0]] - 1, 15).round().astype(int)
            X = np.stack([Q[:, f[i] + J] for i in m], 1)
            a = np.linalg.norm(X[2:] - 2 * X[1:-1] + X[:-2], axis=-1).max(2)
            s = T[1:-1]
            c = lambda p, q, cm: int((a[(s >= p) & (s < q)].max(0) > cm).sum())
            print(f'  group {g}, {len(m)} guides, over 1 / 3 cm:', ', '.join(f'{n} {c(p, q, 1)}/{c(p, q, 3)}' for n, p, q in WHEN))
    new = tags[0]
    for t in tags[1:]:
        A, B = D[new], D[t]
        f, N, G, T = A[6], A[3], A[4], A[5]
        print(f'== {new} against {t}; same settings after Play starts: {A[0]["base"] == B[0]["base"]} {A[0]["abase"] == B[0]["abase"]}')
        step = (len(A[5]) / len(B[5]), len(B[5]) / len(A[5]))  # films saved at different rates: compare the moments both have
        sa, sb = (max(1, round(x)) for x in step)
        T = T[::sa]
        d = np.linalg.norm(A[2][::sa] - B[2][::sb], axis=-1)
        for g in np.unique(G):
            m = np.where(G == g)[0]
            x = np.stack([d[:, f[i]:f[i] + N[i]].max(1) for i in m], 1)
            print(f'  group {g}: guides more than 1 cm apart:', ', '.join(f'{n} {int((x[(T >= p) & (T < q)].max(0) > 1).sum())}' for n, p, q in WHEN),
                  f'| at the start median {np.median(x[0]):.2f} largest {x[0].max():.2f} | whole film median {np.median(x.max(0)):.2f} largest {x.max():.2f} cm')
        for i in A[0]['rig_frames']:
            o = [np.array([y[k] for y in A[0]['rig_frames'][i]])[:, :, :3] - np.array([y[k] for y in B[0]['rig_frames'][i]])[:, :, :3] for k in (0, 1)]
            print(f'  braid {i}: bones at most {np.linalg.norm(o[0], axis=-1).max():.2f} cm apart, gold {np.linalg.norm(o[1], axis=-1).max():.2f} cm')


if __name__ == '__main__':
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1:])
