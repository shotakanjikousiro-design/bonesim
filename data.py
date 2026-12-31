"""Crops from prepare.py → batches (decoding on the CPU, everything else on the GPU)."""
import math, random, threading, queue, numpy as np, cv2, torch
from concurrent.futures import ThreadPoolExecutor
from common import BN, J, ENDS, S
import render
cv2.setNumThreads(1)
CH = [('ua', 'fa', 'hd'), ('ua', 'fa', 'hd'), ('fa', 'hd'), ('fa', 'hd'), ('ua',), ('fa',), ('hd',), ('th', 'sh', 'ft'), ('th', 'sh', 'ft'), ('sh', 'ft'), ('sh', 'ft'), ('sh', 'ft'), ('th', 'sh'), ('sh',), ('ft',), ('ft',)]
CJ = [sorted({J.index(e) for b in c for e in ENDS[b]}) for c in CH]


class Crops:
    def __init__(s, d, name): s.buf = np.memmap(f'{d}/{name}.bin', np.uint8, 'r'); z = np.load(f'{d}/{name}.npz'); s.r = {k: z[k] for k in z.files}; s.off = s.r.pop('off')
    def __len__(s): return len(s.off) - 1
    def img(s, i): return cv2.cvtColor(cv2.imdecode(np.asarray(s.buf[s.off[i]:s.off[i + 1]]), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


class Data:
    def __init__(s, d, held=0.):
        s.coco, s.oi, s.neg = Crops(d, 'coco'), Crops(d, 'oi'), Crops(d, 'neg'); z = np.load(f'{d}/syn.npz'); s.syn = {k: z[k] for k in z.files}; s.sim = np.memmap(f'{d}/syn_img.bin', np.uint8, 'r').reshape(-1, 256, 256, 4)
        s.cls = s.oi.r['box'][:, 0, 0].astype(int); s.by = [np.where(s.cls == c)[0] for c in range(5)]; s.mix = (.43, .23, .25)
        test = s.coco.r['img'] % 40 == 0; s.train_c, s.test_c = np.where(~test)[0], np.where(test)[0]
        # people with a visible foot or bare hand count more: those are the close-ups the app has to get right
        k = s.coco.r['kp'][:, 0]; w = 1. + 1.5 * (k[:, :, J.index('toe'), 2] == 1).any(1) + .5 * (k[:, :, J.index('hand'), 2] == 1).any(1); w = w[s.train_c]; s.cum = np.cumsum(w / w.sum())

    def one(s, R):
        """→ kind, picture, alpha, label row, centre, size, angle"""
        u = R.random(); z6 = lambda p: np.full((p, 2, 6), np.nan, np.float32); row = dict(kp=np.zeros((3, 2, 9, 3), np.float32), head=np.zeros((3, 3), np.float32), size=np.ones(3, np.float32), ign=np.zeros((10, 4), np.float32), z=z6(3), vis=np.zeros((2, 6, 11), np.int8), box=np.full((6, 5), -1, np.float32)); alpha = None
        if u < s.mix[0]:
            i = int(s.train_c[min(len(s.cum) - 1, np.searchsorted(s.cum, R.random()))]); im = s.coco.img(i); r = s.coco.r
            for n in ('kp', 'head', 'size', 'ign', 'z'): row[n] = r[n][i]
            return (0, im, None, row, *s.frame(R, row['kp'][0], row['head'][0], float(row['size'][0]), im.shape))
        if u < s.mix[0] + s.mix[1]:
            c = R.choices(range(5), (.36, .24, .16, .16, .08))[0]; c = c if len(s.by[c]) else int(R.choice([k for k in range(5) if len(s.by[k])])); i = int(R.choice(s.by[c])); im = s.oi.img(i); row['box'] = s.oi.r['box'][i]; b = row['box'][0]; L = max(b[3] - b[1], b[4] - b[2]); size = L * R.uniform(1.05, 2.3); row['size'][:] = L
            return 1, im, None, row, [(b[1] + b[3]) / 2 + R.gauss(0, .1) * size, (b[2] + b[4]) / 2 + R.gauss(0, .1) * size], size, R.uniform(-180, 180) if R.random() < .4 else R.gauss(0, 18)
        if u < sum(s.mix):
            i = R.randrange(len(s.sim)); q = s.sim[i]; row['kp'][0] = s.syn['kp'][i]; row['z'][0] = s.syn['z'][i]; row['vis'] = s.syn['vis'][i]; row['size'][:] = 256
            return 2, np.ascontiguousarray(q[:, :, 2::-1]), np.ascontiguousarray(q[:, :, 3]), row, [128 + R.gauss(0, 18), 128 + R.gauss(0, 18)], 256 * R.uniform(.6, 1.45), R.uniform(-180, 180) if R.random() < .5 else 0.
        im = s.neg.img(R.randrange(len(s.neg))); H, W = im.shape[:2]; return 3, im, None, row, [R.uniform(.2, .8) * W, R.uniform(.2, .8) * H], R.uniform(.3, 1.1) * max(W, H), R.uniform(-180, 180) if R.random() < .3 else R.gauss(0, 10)

    @staticmethod
    def frame(R, kp, head, size, shape):
        """a limb of this person, or the person"""
        H, W = shape[:2]; pts = None
        if R.random() < .74:
            o = [kp[s, c, :2] for c in CJ for s in (0, 1) if (kp[s, c, 2] == 1).all()]; o = [q for q in o if np.ptp(q, 0).max() > (13 if len(q) == 2 else 24)]
            if o: pts = R.choice(o)
        if pts is not None:
            lo, hi = pts.min(0), pts.max(0); L = max((hi - lo).max(), .12 * size) * R.uniform(1.25, 2.6); return [(lo[0] + hi[0]) / 2 + R.gauss(0, .12) * L, (lo[1] + hi[1]) / 2 + R.gauss(0, .12) * L], L, R.uniform(-180, 180) if R.random() < .42 else R.gauss(0, 18)
        v = kp[kp[..., 2] == 1][:, :2]; v = v if len(v) else np.array([[W / 2, H / 2]], np.float32); q = v[R.randrange(len(v))]; m = v.mean(0); c = q * .4 + m * .6; return [c[0] + R.gauss(0, .08) * size, c[1] + R.gauss(0, .08) * size], size * R.uniform(.55, 1.6), R.gauss(0, 14) if R.random() < .85 else R.uniform(-180, 180)

    def background(s, R): im = s.neg.img(R.randrange(len(s.neg))); H, W = im.shape[:2]; n = max(24, int(min(H, W) * R.uniform(.45, 1))); y, x = R.randrange(H - n + 1), R.randrange(W - n + 1); return cv2.resize(im[y:y + n, x:x + n], (S, S), interpolation=cv2.INTER_AREA if n > S else cv2.INTER_LINEAR)

    def batch(s, B, seed, train=True):
        """numpy arrays; pictures are cut to the needed region and scaled on the CPU (cheap: they are small)"""
        R = random.Random(seed); X = np.zeros((B, S, S, 3), np.uint8); Ms = np.zeros((B, 2, 3), np.float32); fl = np.zeros(B, bool); kind = np.zeros(B, np.int64); rows = []
        for n in range(B):
            k, im, al, row, c, size, rot = s.one(R); flip = R.random() < .5; z = S / size; a = math.radians(rot); ca, sa = math.cos(a) * z, math.sin(a) * z; f = -1 if flip else 1; M = np.array([[f * ca, -f * sa, 0], [sa, ca, 0]], np.float32)
            if R.random() < (.7 if k == 2 else .25): t = R.uniform(-math.pi, math.pi); q = R.uniform(1, 1.25); Q = np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]]); M[:, :2] = M[:, :2] @ (Q @ np.diag([q, 1 / q]) @ Q.T).astype(np.float32)
            M[:, 2] = S / 2 - M[:, :2] @ np.array(c, np.float32); fg = cv2.INTER_AREA if z < .6 else cv2.INTER_LINEAR; o = cv2.warpAffine(im, M, (S, S), flags=fg)
            m = cv2.warpAffine(al if al is not None else np.full(im.shape[:2], 255, np.uint8), M, (S, S), flags=fg); bg = s.background(R) if k == 2 or R.random() < .5 else np.full((S, S, 3), 114 if R.random() < .5 else [R.randrange(256) for _ in range(3)], np.uint8)
            if al is not None and R.random() < .35: sh = cv2.GaussianBlur(np.roll(m, (R.randrange(-24, 25), R.randrange(-24, 25)), (0, 1)), (0, 0), R.uniform(4, 11))[..., None] / 255.; bg = (bg * (1 - R.uniform(.2, .55) * sh)).astype(np.uint8)
            if al is not None and R.random() < .5: # skin-like fine detail borrowed from a photo
                e = s.background(R).astype(np.float32); o = np.clip(o + (e - cv2.GaussianBlur(e, (0, 0), R.uniform(3, 12))).mean(2, keepdims=True) * R.uniform(.2, .9), 0, 255).astype(np.uint8)
            w = m[..., None].astype(np.float32) / 255.; X[n] = (o * w + bg * (1 - w)).astype(np.uint8) if al is not None else np.where(m[..., None] > 127, o, bg); Ms[n] = M; fl[n] = flip; kind[n] = k; rows.append(row)
        out = {k: np.stack([r[k] for r in rows]) for k in rows[0]}; out.update(M=Ms, flip=fl, kind=kind); return X, out


class Loader:
    """batches prepared ahead by worker processes"""
    def __init__(s, d, B, workers, seed): s.dl = iter(torch.utils.data.DataLoader(_Stream(d, B, seed), batch_size=None, num_workers=workers, prefetch_factor=6 if workers else None))
    def next(s, dev, gen):
        X, b = next(s.dl); b = {k: v.to(dev, non_blocking=True) for k, v in b.items()}; x = X.to(dev, non_blocking=True).permute(0, 3, 1, 2).float(); T = render.targets(b, dev); return render.photo(x, gen), T


class _Stream(torch.utils.data.IterableDataset):
    def __init__(s, d, B, seed): s.d, s.B, s.seed, s.D = d, B, seed, None
    def __iter__(s):
        wi = torch.utils.data.get_worker_info(); w, n = (wi.id, wi.num_workers) if wi else (0, 1); s.D = s.D or Data(s.d); k = w
        while True: X, b = s.D.batch(s.B, s.seed * 1000003 + k); k += n; yield torch.from_numpy(X), {q: torch.from_numpy(v) for q, v in b.items()}
