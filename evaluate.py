"""Before / after on photos that were not used for training."""
import argparse, os, numpy as np, torch, cv2
from common import KP, Net, load_weights, S
from data import Crops, Data, CJ
ap = argparse.ArgumentParser(); ap.add_argument('--data', default='/content/data'); ap.add_argument('--new', default='/content/limbnet.pt'); ap.add_argument('--old', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'limbnet_v1.pt')); ap.add_argument('--n', type=int, default=1500); ap.add_argument('--report', default='/content/report.txt'); A = ap.parse_args(); dev = 'cuda' if torch.cuda.is_available() else 'cpu'
def fit(im, c, L): M = np.float32([[S / L, 0, S / 2 - S / L * c[0]], [0, S / L, S / 2 - S / L * c[1]]]); return cv2.warpAffine(im, M, (S, S), flags=cv2.INTER_AREA if S < L else cv2.INTER_LINEAR, borderValue=(114, 114, 114)), M
rng = np.random.RandomState(0); val = Crops(A.data, 'oival'); D = Data(A.data); jobs = []
for c, n in enumerate(('足', '脚', '腕', '手')):
    ids = np.where(val.r['box'][:, 0, 0] == c)[0]; rng.shuffle(ids)
    for i in ids[:A.n // 4]: b = val.r['box'][i, 0]; jobs.append((n, *fit(val.img(i), [(b[1] + b[3]) / 2, (b[2] + b[4]) / 2], 1.35 * max(b[3] - b[1], b[4] - b[2])), None))
ids = D.test_c.copy(); rng.shuffle(ids); cnt = 0
for i in ids:
    k = D.coco.r['kp'][i, 0]
    for s in (0, 1):
        for c, lim in ((CJ[2], '腕の関節'), (CJ[12], '脚の関節')):
            if (k[s, c, 2] == 1).all() and np.ptp(k[s, c, :2], 0).max() > 60: p = k[s, c, :2]; L = 1.5 * np.ptp(p, 0).max(); im, M = fit(D.coco.img(i), (p.min(0) + p.max(0)) / 2, L); jobs.append((lim, im, M, [(1 + j, *(M[:, :2] @ k[s, j, :2] + M[:, 2])) for j in c])); cnt += 1
    if cnt > A.n: break
res = {}
for name, path in (('いまのモデル', A.old), ('新しいモデル', A.new)):
    m = load_weights(Net(), path).to(dev).eval(); r = {}
    for a in range(0, len(jobs), 64):
        part = jobs[a:a + 64]
        with torch.no_grad(): o = torch.sigmoid(m(torch.from_numpy(np.stack([j[1] for j in part])).to(dev).permute(0, 3, 1, 2).float())[:, :17]).cpu().numpy()
        for (k, im, M, gt), y in zip(part, o):
            if gt is None:
                leg, arm = float((y[13:16].max(0) > .5).mean()), float((y[10:13].max(0) > .5).mean()); want = k in ('足', '脚'); got = None if max(leg, arm) < .012 else leg > arm; r.setdefault(k, []).append(1 if got == want else 0 if got is None else -1)
            else:
                for ch, x, yy in gt: q = y[ch]; j = np.unravel_index(q.argmax(), q.shape); r.setdefault(k, []).append(float(np.hypot(j[1] * 4 + 2 - x, j[0] * 4 + 2 - yy)) / S * 100 if q.max() > .1 else 100.)
    res[name] = r
out = ['体の一部だけの写真（学習に使っていないもの）        ' + '   →   '.join(res)]
for k in ('足', '脚', '腕', '手'):
    if k in res['新しいモデル']: out.append(f'  {k}：' + '   →   '.join(f"正しい {np.mean(np.array(r[k]) == 1) * 100:3.0f}%  取り違え {np.mean(np.array(r[k]) == -1) * 100:3.0f}%  わからない {np.mean(np.array(r[k]) == 0) * 100:3.0f}%" for r in res.values()) + f"   （{len(res['新しいモデル'][k])} 枚）")
out.append('関節の位置（画像の大きさに対するずれ。小さいほどよい）')
for k in ('腕の関節', '脚の関節'):
    if k in res['新しいモデル']: out.append(f'  {k}：' + '   →   '.join(f"ずれの中央値 {np.median(r[k]):4.1f}%  大きなずれ {np.mean(np.array(r[k]) > 15) * 100:3.0f}%" for r in res.values()))
print('\n' + '\n'.join(out)); open(A.report, 'w').write('\n'.join(out) + '\n')
