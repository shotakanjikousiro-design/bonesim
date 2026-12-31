"""Download the public data and turn it into compact crops with labels (runs once, resumable).

  COCO 2017 keypoints   people with hand-made joint labels           annotations CC BY 4.0, photos: Flickr terms
  Open Images V7        boxes of single arms, legs, hands, feet      annotations CC BY 4.0, photos CC BY 2.0
  synth_*.tar           limbs rendered from the app's own body model CC BY-SA 2.1 JP (BodyParts3D)
"""
import os, sys, io, json, csv, math, time, random, zipfile, tarfile, argparse, subprocess, collections
import numpy as np, cv2
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from common import KP, BN, J, ENDS, LEN
cv2.setNumThreads(1)
ap = argparse.ArgumentParser(); ap.add_argument('--data', default='/content/data'); ap.add_argument('--smoke', action='store_true', help='tiny run on local test files'); ap.add_argument('--max-people', type=int, default=110000)
ap.add_argument('--oi-images', type=int, default=42000); ap.add_argument('--neg', type=int, default=20000); ap.add_argument('--pose-model', default=''); ap.add_argument('--kit', default=os.path.dirname(os.path.abspath(__file__)))
A = ap.parse_args() if __name__ == '__main__' else ap.parse_args([]); D = A.data; os.makedirs(D, exist_ok=True); T0 = time.time()
say = lambda *m: print(f'[{(time.time() - T0) / 60:5.1f} 分]', *m, flush=True)
COCO_IMG = 'http://images.cocodataset.org/zips/train2017.zip'; COCO_ANN = 'http://images.cocodataset.org/annotations/annotations_trainval2017.zip'
OI = 'https://storage.googleapis.com/openimages/'; OI_BOX = OI + 'v6/oidv6-train-annotations-bbox.csv'; OI_VAL = OI + 'v5/validation-annotations-bbox.csv'; OI_NAMES = OI + 'v7/oidv7-class-descriptions-boxable.csv'
OI_IMG = os.environ.get('OI_IMG') or 'https://open-images-dataset.s3.amazonaws.com/{split}/{id}.jpg'
MAXP, MAXI, MAXB, SIDE = 3, 10, 6, 320


def fetch(url, path, tries=4):
    """many connections at once: a single one from Colab to the COCO server gives only about 1 MB/s"""
    if os.path.exists(path + '.ok'): return path
    import urllib.request as U; name = url.split('/')[-1]; P = 8 << 20
    try:
        n = int(U.urlopen(U.Request(url, method='HEAD'), timeout=60).headers['Content-Length']); f = os.open(path, os.O_RDWR | os.O_CREAT); os.ftruncate(f, n); done = 0; mark = time.time()
        def part(a):
            for i in range(10):
                try:
                    with U.urlopen(U.Request(url, headers={'Range': f'bytes={a}-{min(n, a + P) - 1}'}), timeout=60) as r: assert r.status == 206, 'no ranges'; b = r.read()
                    if len(b) == min(n, a + P) - a: os.pwrite(f, b, a); return len(b)
                except AssertionError: raise
                except Exception: time.sleep(1 + i)
            raise IOError(f'part at {a}')
        with ThreadPoolExecutor(48) as ex:
            for k in ex.map(part, range(0, n, P)):
                done += k
                if time.time() - mark > 60: mark = time.time(); say(f'  {name}  {done / 1e9:.1f} / {n / 1e9:.1f} GB')
        os.close(f); assert done == n; open(path + '.ok', 'w').write('ok'); return path
    except Exception as e: say('並行ダウンロードが使えないので、1本で取得します', name, repr(e)[:120])
    if os.path.exists(path): os.remove(path)
    for i in range(tries):
        r = subprocess.run(['curl', '-L', '--fail', '-sS', '--retry', '3', '-C', '-', '-o', path, url])
        if r.returncode in (0, 33): open(path + '.ok', 'w').write('ok'); return path
        say('ダウンロードをやり直します', name, 'code', r.returncode); time.sleep(5)
    raise SystemExit(f'ダウンロードできませんでした: {url}')


class Store:
    """JPEG bytes back to back in one file + one row of labels per crop"""
    def __init__(s, name): s.name = name; s.f = open(f'{D}/{name}.bin', 'wb+'); s.off, s.rows = [0], collections.defaultdict(list)
    def __len__(s): return len(s.off) - 1
    def add(s, jpg, **row): s.f.seek(s.off[-1]); s.f.write(jpg); s.off.append(s.off[-1] + len(jpg)); [s.rows[k].append(v) for k, v in row.items()]
    def get(s, i): s.f.seek(s.off[i]); return s.f.read(s.off[i + 1] - s.off[i])
    def save(s): s.f.flush(); np.savez(f'{D}/{s.name}.npz', off=np.array(s.off, np.int64), **{k: np.stack(v) for k, v in s.rows.items()}); say(s.name, len(s), '枚', round(s.off[-1] / 1e9, 2), 'GB')


def cut(im, x0, y0, x1, y1):
    """crop (clipped to the photo) with the long side at most SIDE px → jpeg, scale, corner"""
    H, W = im.shape[:2]; x0, y0, x1, y1 = max(0, int(x0)), max(0, int(y0)), min(W, int(math.ceil(x1))), min(H, int(math.ceil(y1)))
    if x1 - x0 < 24 or y1 - y0 < 24: return None
    c = im[y0:y1, x0:x1]; k = min(1., SIDE / max(c.shape[:2]))
    if k < 1: c = cv2.resize(c, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    ok, j = cv2.imencode('.jpg', c, [cv2.IMWRITE_JPEG_QUALITY, 90]); return j.tobytes(), k, x0, y0, c.shape[1], c.shape[0]


# ---------------------------------------------------------------- COCO: people
CK = dict(shoulder=(5, 6), elbow=(7, 8), wrist=(9, 10), hip=(11, 12), knee=(13, 14), ankle=(15, 16))
def coco_person(a):
    """→ kp[2 sides][9 joints] = x, y, state (1 visible, -1 unsure, 0 not there), head"""
    k = np.array(a['keypoints'], np.float32).reshape(17, 3); kp = np.zeros((2, 9, 3), np.float32)
    for n, ids in CK.items():
        for s in (0, 1): x, y, v = k[ids[s]]; kp[s, J.index(n)] = [x, y, 1 if v == 2 else -1 if v == 1 else 0]
    f = k[:5]; m = f[:, 2] > 0; hd = [*f[m, :2].mean(0), 1 if (f[:, 2] == 2).sum() >= 2 else -1] if m.any() else [0, 0, 0]
    return kp, np.array(hd, np.float32)


def coco_job(q):
    raw, anns, iid, limit = q; im = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR); out = []
    if im is None: return out
    H, W = im.shape[:2]; P = [(a, *coco_person(a)) for a in anns if a['num_keypoints'] > 0 and not a['iscrowd']]; U = [a['bbox'] for a in anns if a['num_keypoints'] == 0 or a['iscrowd']]
    for a, kp, hd in P:
        x, y, w, h = a['bbox']; size = max(w, h)
        if a['num_keypoints'] < 4 or size < 72: continue
        m = .14 * size + 6; c = cut(im, x - m, y - m, x + w + m, y + h + m)
        if c is None: continue
        jpg, k, x0, y0, cw, ch = c; near = sorted(((b, bk, bh) for b, bk, bh in P if b is not a and b['bbox'][0] < x + w + m and b['bbox'][0] + b['bbox'][2] > x - m and b['bbox'][1] < y + h + m and b['bbox'][1] + b['bbox'][3] > y - m), key=lambda t: -t[0]['area'])
        KP_ = np.zeros((MAXP, 2, 9, 3), np.float32); HD = np.zeros((MAXP, 3), np.float32); SZ = np.zeros(MAXP, np.float32); IG = np.zeros((MAXI, 4), np.float32); ni = 0
        for i, (b, bk, bh) in enumerate([(a, kp, hd), *near[:MAXP - 1]]):
            KP_[i] = bk; HD[i] = bh; SZ[i] = max(b['bbox'][2:]) * k
        for b in [t[0]['bbox'] for t in near[MAXP - 1:]] + [u for u in U if u[0] < x + w + m and u[0] + u[2] > x - m and u[1] < y + h + m and u[1] + u[3] > y - m]:
            if ni < MAXI - 4: IG[ni] = [(b[0] + b[2] / 2 - x0) * k, (b[1] + b[3] / 2 - y0) * k, .62 * max(b[2:]) * k, 0]; ni += 1
        KP_[..., 0] = (KP_[..., 0] - x0) * k; KP_[..., 1] = (KP_[..., 1] - y0) * k; HD[:, 0] = (HD[:, 0] - x0) * k; HD[:, 1] = (HD[:, 1] - y0) * k
        out.append((jpg, dict(wh=np.array([cw, ch], np.int32), kp=KP_, head=HD, size=SZ, ign=IG, z=np.full((MAXP, 2, 6), np.nan, np.float32), img=np.int64(iid))))
    return out


_pose = None
def pose_job(q):
    """heel, toe and hand are not labelled in COCO: take them from MediaPipe Pose where it agrees with the COCO joints"""
    global _pose
    jpg, kp, size = q
    if _pose is None:
        import mediapipe as mp; from mediapipe.tasks import python as mpp; from mediapipe.tasks.python import vision
        _pose = (mp, vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(base_options=mpp.BaseOptions(model_asset_path=A.pose_model), running_mode=vision.RunningMode.IMAGE, num_poses=1)))
    im = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR); H, W = im.shape[:2]; mp, det = _pose
    r = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(im[:, :, ::-1]))); add = np.zeros((2, 3, 3), np.float32); z = np.full((2, 6), np.nan, np.float32)
    add[:, :, 2] = -2                                  # -2 = nothing known
    if not r.pose_landmarks: return add, z
    l = np.array([[p.x * W, p.y * H, p.visibility or 0] for p in r.pose_landmarks[0]], np.float32); w = np.array([[p.x, p.y, p.z] for p in r.pose_world_landmarks[0]], np.float32); tol = .07 * size
    B = dict(shoulder=11, elbow=13, wrist=15, hip=23, knee=25, ankle=27, heel=29, toe=31)
    for s in (0, 1):
        ok = lambda n: kp[s, J.index(n), 2] != 0 and np.hypot(*(kp[s, J.index(n), :2] - l[B[n] + s, :2])) < tol
        W3 = {n: w[i + s] for n, i in B.items()}; W3['hand'] = (w[17 + s] + w[19 + s]) / 2
        if ok('ankle'):
            for j, n in enumerate(('heel', 'toe')): p = l[B[n] + s]; add[s, 1 + j] = [p[0], p[1], 1 if p[2] > .6 and kp[s, J.index('ankle'), 2] == 1 else -1]
        if ok('wrist'): p = (l[17 + s] + l[19 + s]) / 2; add[s, 0] = [p[0], p[1], 1 if p[2] > .6 and kp[s, J.index('wrist'), 2] == 1 else -1]
        for i, b in enumerate(BN[:6]):
            a, c = ENDS[b]; good = ok('ankle') if b == 'ft' else ok('wrist') if b == 'hd' else ok(a) and ok(c)
            if good: z[s, i] = np.clip((W3[a][2] - W3[c][2]) / (np.linalg.norm(W3[a] - W3[c]) + 1e-6), -1, 1)
    return add, z


def do_coco():
    if os.path.exists(f'{D}/coco.npz'): return say('COCO は準備済み')
    say('COCO をダウンロードします（約18 GB）'); ann = fetch(COCO_ANN, f'{D}/coco_ann.zip'); zf = fetch(COCO_IMG, f'{D}/coco_img.zip')
    with zipfile.ZipFile(ann) as z: js = json.load(z.open('annotations/person_keypoints_train2017.json'))
    by = collections.defaultdict(list); keep = ('keypoints', 'num_keypoints', 'iscrowd', 'bbox', 'area')
    for a in js['annotations']: by[a['image_id']].append({k: a[k] for k in keep})
    names = {i['id']: i['file_name'] for i in js['images']}; del js
    ids = [i for i, L in by.items() if any(a['num_keypoints'] >= 4 and max(a['bbox'][2:]) >= 72 and not a['iscrowd'] for a in L)]; random.Random(0).shuffle(ids); none = [i for i in names if i not in by]; random.Random(1).shuffle(none)
    say('人の写った写真', len(ids), '枚、人のいない写真', len(none), '枚'); st = Store('coco'); z = zipfile.ZipFile(zf); n = 0
    def feed():
        for i in ids: yield z.read('train2017/' + names[i]), by[i], i, 0
    with ProcessPoolExecutor(os.cpu_count()) as ex:
        it = feed(); going = True; said = 0
        while going and n < A.max_people:
            part = [q for _, q in zip(range(512), it)]; going = len(part) == 512
            for res in ex.map(coco_job, part, chunksize=16):
                for jpg, row in res: st.add(jpg, **row); n += 1
            if n // 20000 > said: said = n // 20000; say('人物の切り抜き', n)
        say('人物', n, '人。かかと・つま先・手の点を補います')
        # only people large enough to see a foot or a hand, wrists / ankles labelled
        kp = st.rows['kp']; size = st.rows['size']; want = [i for i in range(n) if size[i][0] > 150 and ((kp[i][0][:, J.index('ankle'), 2] == 1).any() or (kp[i][0][:, J.index('wrist'), 2] == 1).any())]; random.Random(2).shuffle(want); want = want[:52000]; done = 0; t = time.time(); got = set()
        try:
            for a in range(0, len(want), 256):
                ch = want[a:a + 256]
                for i, (add, zz) in zip(ch, ex.map(pose_job, [(st.get(i), kp[i][0], size[i][0]) for i in ch], chunksize=16)):
                    k = kp[i][0]
                    for s in (0, 1):
                        for j, nm in enumerate(('hand', 'heel', 'toe')):
                            if add[s, j, 2] != -2: k[s, J.index(nm)] = add[s, j]; got.add((i, s, j))
                    st.rows['z'][i][0] = zz
                if a // 256 % 20 == 0: say(f'  {a + len(ch)} / {len(want)}')
                if time.time() - t > 60 * 22: say('時間の上限に達したので、ここまでの点を使います'); break
        except Exception as e: say('かかと・つま先の点を補えませんでした。補えた分だけで続けます：', repr(e)[:200])
    # what is still unknown must not be taught as 'not there'
    for i in range(n):
        ig = st.rows['ign'][i]; free = MAXI - 4
        for s in (0, 1):
            k = st.rows['kp'][i][0][s]; an, kn, wr, el = (k[J.index(q)] for q in ('ankle', 'knee', 'wrist', 'elbow')); sz = st.rows['size'][i][0]
            if an[2] != 0 and (i, s, 1) not in got: ig[free + s] = [an[0], an[1], .2 * sz, 1]
            if wr[2] != 0 and (i, s, 0) not in got: ig[free + 2 + s] = [wr[0], wr[1], .15 * sz, 2]
    st.save(); ng = Store('neg')
    def small(raw):
        im = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR); return None if im is None else cut(im, 0, 0, 1e6, 1e6)
    with ThreadPoolExecutor(4) as ex:
        for c in ex.map(small, (z.read('train2017/' + names[i]) for i in none[:A.neg])):
            if c: ng.add(c[0], wh=np.array(c[4:6], np.int32))
    ng.save(); z.close()
    if not A.smoke: os.remove(zf)


# ---------------------------------------------------------------- Open Images: single body parts
CLS = {'Human foot': 0, 'Human leg': 1, 'Human arm': 2, 'Human hand': 3, 'Human face': 4, 'Human head': 5}
def oi_rows(path, mids):
    with open(path, newline='') as f:
        for r in csv.DictReader(f):
            c = mids.get(r['LabelName'])
            if c is not None and r.get('IsGroupOf', '0') != '1' and r.get('IsDepiction', '0') != '1': yield r['ImageID'], c, float(r['XMin']), float(r['YMin']), float(r['XMax']), float(r['YMax'])


def do_oi():
    if os.path.exists(f'{D}/oi.npz') and os.path.exists(f'{D}/oival.npz'): return say('Open Images は準備済み')
    say('Open Images の枠の一覧をダウンロードします（約2 GB）'); nm = fetch(OI_NAMES, f'{D}/oi_names.csv'); mids = {}
    for r in csv.reader(open(nm)):
        if len(r) > 1 and r[1] in CLS: mids[r[0]] = CLS[r[1]]
    assert len(mids) >= 5, mids
    for split, url, quota, name in (('train', OI_BOX, A.oi_images, 'oi'), ('validation', OI_VAL, 2500, 'oival')):
        p = fetch(url, f'{D}/oi_{split}.csv'); by = collections.defaultdict(list)
        for i, c, *b in oi_rows(p, mids): by[i].append((c, *b))
        big = lambda b, m: (b[3] - b[1]) > m or (b[4] - b[2]) > m; R = random.Random(3); cand = {0: [], 1: [], 2: [], 3: [], 4: []}
        for i, B in by.items():
            for c in cand:
                if any(b[0] == c and big(b, .22 if c != 4 else .3) for b in B): cand[c].append(i)
        for c in cand: cand[c].sort(); R.shuffle(cand[c])
        say(split, '大きく写っている写真：', {k: len(cand[v]) for k, v in CLS.items() if v in cand}); pick = []; seen = set()
        for c, share in ((0, .34), (1, .24), (3, .17), (2, .17), (4, .08)):
            new = [i for i in cand[c] if i not in seen][:int(quota * share)]; seen.update(new); pick += [(i, c) for i in new]
        say(split, len(pick), '枚の写真を取得します'); st = Store(name); import urllib.request
        def job(q):
            i, c = q
            for _ in range(3):
                try: raw = urllib.request.urlopen(OI_IMG.format(split=split, id=i), timeout=20).read(); break
                except Exception: raw = None; time.sleep(1)
            if raw is None: return None
            im = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_REDUCED_COLOR_2) if len(raw) > 150000 else cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            if im is None: return None
            H, W = im.shape[:2]; o = []; B = np.array(by[i], np.float32); B[:, 1::2] *= W; B[:, 2::2] *= H
            mine = [b for b in B if b[0] == c and max(b[3] - b[1], b[4] - b[2]) > 60]; mine.sort(key=lambda b: -(b[3] - b[1]) * (b[4] - b[2]))
            for b in mine[:2]:
                m = .55 * max(b[3] - b[1], b[4] - b[2]); q2 = cut(im, b[1] - m, b[2] - m, b[3] + m, b[4] + m)
                if q2 is None: continue
                jpg, k, x0, y0, cw, ch = q2; box = np.full((MAXB, 5), -1, np.float32); near = [b] + [e for e in B if e is not b and e[1] < b[3] + m and e[3] > b[1] - m and e[2] < b[4] + m and e[4] > b[2] - m]
                if len(near) > MAXB: continue          # a crowd: too unclear
                for n2, e in enumerate(near): box[n2] = [e[0], (e[1] - x0) * k, (e[2] - y0) * k, (e[3] - x0) * k, (e[4] - y0) * k]
                o.append((jpg, dict(wh=np.array([cw, ch], np.int32), box=box)))
            return o
        ok = 0; t = time.time()
        with ThreadPoolExecutor(48) as ex:
            for n2, r in enumerate(ex.map(job, pick)):
                if r: ok += 1; [st.add(j, **row) for j, row in r]
                if n2 % 5000 == 4999: say(f'  {n2 + 1} / {len(pick)}（使えた写真 {ok}）')
        assert ok > .3 * len(pick), 'Open Images の写真をほとんど取得できませんでした'
        st.save()
        if split == 'train' and not A.smoke: os.remove(p)


# ---------------------------------------------------------------- rendered limbs
def do_synth():
    if os.path.exists(f'{D}/syn.npz'): return say('合成画像は準備済み')
    tars = [f'{A.kit}/{f}' for f in sorted(os.listdir(A.kit)) if f.startswith('synth') and f.endswith('.tar')]; lab = {}; assert tars, '合成画像（synth_*.tar）が見つかりません'
    for tf in tars:
        with tarfile.open(tf) as t:
            for m in t:
                if m.name.endswith('.jsonl'): lab.update({(q := json.loads(l))['f'].split('/')[-1]: q for l in t.extractfile(m).read().decode().splitlines() if l.strip()})
    rows = collections.defaultdict(list); raw = open(f'{D}/syn_img.bin', 'wb')          # 256×256 colour + transparency, written straight to disk
    for tf in tars:
        with tarfile.open(tf) as t:
            for m in t:
                n = m.name.split('/')[-1]
                if not n.endswith('.webp') or n not in lab: continue
                im = cv2.imdecode(np.frombuffer(t.extractfile(m).read(), np.uint8), cv2.IMREAD_UNCHANGED)
                if im is None or im.shape != (256, 256, 4): continue
                q = lab[n]; kp = np.zeros((2, 9, 3), np.float32); z = np.full((2, 6), np.nan, np.float32); vis = np.zeros((2, 6, 11), np.int8)
                for s, x in enumerate('LR'):
                    k = q['lab'][x]['kp']
                    for j, nm in enumerate(J): v = k[nm]; kp[s, j] = [v[0], v[1], 0 if v[2] <= .02 else {1: 1, 0: 0, -1: -2}[v[3]]]
                    for i, b in enumerate(BN[:6]):
                        a, c = ENDS[b]
                        if k[a][2] > .05 and k[c][2] > .05: z[s, i] = np.clip((k[a][2] - k[c][2]) / LEN[b], -1, 1); vis[s, i] = np.array(q['lab'][x]['bn'][b]) == 1
                raw.write(im.tobytes()); rows['kp'].append(kp); rows['z'].append(z); rows['vis'].append(vis)
    raw.close(); np.savez(f'{D}/syn.npz', **{k: np.stack(v) for k, v in rows.items()}); say('合成画像', len(rows['kp']), '枚')


if __name__ == '__main__':
    do_synth(); do_coco(); do_oi(); say('データの準備が終わりました')
