"""Train the part model. python train.py --minutes 120 ; starts again from the last state when it was interrupted."""
import argparse, copy, math, os, sys, time, torch
from common import Net, load_weights
from data import Loader
import render
ap = argparse.ArgumentParser(); ap.add_argument('--data', default='/content/data'); ap.add_argument('--out', default='/content/limbnet.pt'); ap.add_argument('--init', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'limbnet_v1.pt')); ap.add_argument('--minutes', type=float, default=120); ap.add_argument('--batch', type=int, default=96); ap.add_argument('--lr', type=float, default=2e-3); ap.add_argument('--workers', type=int, default=os.cpu_count()); ap.add_argument('--log', type=int, default=100)
A = ap.parse_args(); dev = 'cuda' if torch.cuda.is_available() else 'cpu'; torch.backends.cudnn.benchmark = True
if dev == 'cpu': print('注意：GPU が使われていません。「ランタイム」→「ランタイムのタイプを変更」で GPU を選んでください', flush=True); torch.set_num_threads(2)
m = load_weights(Net(), A.init).to(dev).to(memory_format=torch.channels_last); ema = copy.deepcopy(m).eval(); bb = [p for n, p in m.named_parameters() if n.startswith('bb')]; hd = [p for n, p in m.named_parameters() if not n.startswith('bb')]
opt = torch.optim.AdamW([dict(params=bb, lr=A.lr * .5, k=.5), dict(params=hd, lr=A.lr, k=1.)], weight_decay=2e-2); sc = torch.amp.GradScaler(dev, enabled=dev == 'cuda'); it, used, turn = 0, 0., 0; state = A.out + '.state'
for q in sorted((q for q in (state + '0', state + '1') if os.path.exists(q)), key=os.path.getmtime, reverse=True):      # two files in turn: one is always whole
    try: q = torch.load(q, map_location=dev, weights_only=True); m.load_state_dict(q['m']); ema.load_state_dict(q['e']); opt.load_state_dict(q['o']); it, used, turn = q['it'], q['used'], q['turn']; print(f'続きから再開します（{used:.0f} 分まで終了）', flush=True); break
    except Exception as e: print('途中経過のファイルが壊れているので、1つ前を使います', repr(e)[:80], flush=True)
def save(): global turn; turn += 1; torch.save(ema.state_dict(), A.out); torch.save(dict(m=m.state_dict(), e=ema.state_dict(), o=opt.state_dict(), it=it, used=used, turn=turn), state + str(turn % 2))
dl = Loader(A.data, A.batch, A.workers, 1 + it); gen = torch.Generator(device=dev).manual_seed(1 + it); m.train(); t0 = time.time(); base = used; run = None; last = time.time(); seen = bad = 0
while used < A.minutes:
    fr = used / A.minutes; lr = min(1, (it + 1) / 300) * (.5 * (1 + math.cos(math.pi * fr)) * .99 + .01)
    for g in opt.param_groups: g['lr'] = A.lr * g['k'] * lr
    x, T = dl.next(dev, gen); x = x.to(memory_format=torch.channels_last)
    with torch.autocast(dev, dtype=torch.float16 if dev == 'cuda' else torch.bfloat16, enabled=dev == 'cuda'): o = m(x)
    l, parts = render.loss(o, *T); opt.zero_grad(set_to_none=True); sc.scale(l).backward(); sc.unscale_(opt); torch.nn.utils.clip_grad_norm_(m.parameters(), 5.); sc.step(opt); sc.update(); it += 1; seen += A.batch; d = min(.9995, (1 + it) / (10 + it))
    used = base + (time.time() - t0) / 60
    if not torch.isfinite(l):
        bad += 1; assert bad < 200, '学習がうまく進みません（値が発散）。この画面の文字をそのまま知らせてください'
        continue
    bad = 0
    with torch.no_grad():
        for a, b in zip(ema.state_dict().values(), m.state_dict().values()): a.lerp_(b, 1 - d) if a.dtype.is_floating_point else a.copy_(b)
    v = torch.tensor([l.item(), *parts]); run = v if run is None else run * .98 + v * .02
    if it % A.log == 0: print(f'{used:6.1f} / {A.minutes:.0f} 分  {seen / (time.time() - t0):5.0f} 枚/秒  誤差 {run[0]:.3f}  (関節 {run[1]:.2f} 範囲 {run[2]:.2f} 奥行き {run[3]:.2f} 左右 {run[4]:.3f} 枠 {run[5]:.2f})', flush=True)
    if time.time() - last > 360: save(); last = time.time()
save(); print('学習が終わりました', flush=True)
