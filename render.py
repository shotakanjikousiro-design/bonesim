"""Batch of crops → network input and targets, on the GPU: geometry, compositing, colour changes, label maps."""
import math, torch, torch.nn.functional as F
from common import KP, BN, J, ENDS, RAD, S, G

EA = [J.index(ENDS[b][0]) for b in BN[:6]]; EC = [J.index(ENDS[b][1]) for b in BN[:6]]; RD = [RAD[b] for b in BN[:6]]
FOOT_CH = [KP.index('heel'), KP.index('toe'), 10 + BN.index('ft')]; HAND_CH = [KP.index('hand'), 10 + BN.index('hd')]
ARM_KP = [KP.index(k) for k in ('shoulder', 'elbow', 'wrist', 'hand')]; LEG_KP = [KP.index(k) for k in ('knee', 'ankle', 'heel', 'toe')]


def grid(dev):
    y, x = torch.meshgrid(torch.arange(G, device=dev) + .5, torch.arange(G, device=dev) + .5, indexing='ij'); return x.float(), y.float()


def warp(img, M, fill, size=S):
    """img B×C×H×W (float), M B×2×3 source px → output px; returns the warped picture and where it is valid"""
    B, C, H, W = img.shape; A = torch.eye(3, device=img.device).repeat(B, 1, 1); A[:, :2] = M; I = torch.linalg.inv(A)
    y, x = torch.meshgrid(torch.arange(size, device=img.device) + .5, torch.arange(size, device=img.device) + .5, indexing='ij'); p = torch.stack([x, y, torch.ones_like(x)], -1).float()
    q = torch.einsum('bij,hwj->bhwi', I[:, :2], p); g = torch.stack([q[..., 0] / W * 2 - 1, q[..., 1] / H * 2 - 1], -1)
    return F.grid_sample(img, g, mode='bilinear', padding_mode='zeros', align_corners=False), q


def seg(ax, ay, bx, by, x, y):
    dx, dy = bx - ax, by - ay; t = (((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy + 1e-6)).clamp(0, 1); return torch.hypot(x - ax - t * dx, y - ay - t * dy), t


def targets(b, dev):
    """b: kp B×P×2×9×3, head B×P×3, size B×P, ign B×I×4, z B×P×2×6, vis B×2×6×11 | absent, kind B, box B×K×5, M, flip"""
    M, flip, kind = b['M'], b['flip'], b['kind']; B = M.shape[0]; X, Y = grid(dev); k = G / S; T = torch.zeros(B, 24, G, G, device=dev); W = torch.ones(B, 17, G, G, device=dev); ZW = torch.zeros(B, 7, G, G, device=dev)
    sc = torch.linalg.det(M[:, :, :2]).abs().sqrt() * k; tr = lambda p: (torch.einsum('bij,b...j->b...i', M[:, :, :2], p) + M[:, :, 2].view(B, *([1] * (p.dim() - 2)), 2)) * k
    # ---- joints ----
    kp, st = tr(b['kp'][..., :2]), b['kp'][..., 2]; size = b['size'] * sc[:, None]; sig = (.021 * size).clamp(1.2, 2.5)
    def dots(c, state, sg, sz):            # …×2, … → gaussian and 'unsure' mask
        dx, dy = X - c[..., 0, None, None], Y - c[..., 1, None, None]; d2 = dx * dx + dy * dy; g = torch.exp(-d2 / (2 * sg[..., None, None] ** 2)); g = torch.where((dx.abs() <= .5) & (dy.abs() <= .5), torch.ones_like(g), g)
        return g * (state == 1)[..., None, None], (d2 < (.05 * sz[..., None, None]).clamp(min=3.) ** 2) & (state == -1)[..., None, None]
    g, u = dots(kp, st, sig[:, :, None, None].expand_as(st), size[:, :, None, None].expand_as(st)); T[:, 1:10] = g.amax((1, 2)); W[:, 1:10] *= 1 - u.any(2).any(1).float()
    hc = tr(b['head'][..., :2]); g, u = dots(hc, b['head'][..., 2], sig, size); T[:, 0] = g.amax(1); W[:, 0] *= 1 - u.any(1).float()
    # ---- bones ----
    a, c = kp[:, :, :, EA], kp[:, :, :, EC]; sa, sc2 = st[:, :, :, EA], st[:, :, :, EC]; z = b['z']; zk = torch.isfinite(z); z0 = torch.nan_to_num(z); L = torch.hypot(*(c - a).unbind(-1)); full = L / (1 - z0 * z0).clamp(min=.1225).sqrt()
    r = (torch.tensor(RD, device=dev) * full).clamp(min=1.); d, t = seg(a[..., 0, None, None], a[..., 1, None, None], c[..., 0, None, None], c[..., 1, None, None], X, Y); m = d < r[..., None, None]
    syn = (kind == 2)
    if 'vis' in b: v = torch.gather(b['vis'].float()[:, None].expand(-1, z.shape[1], -1, -1, -1).flatten(0, 3), 1, (t * 10).round().long().flatten(0, 3).flatten(1)).view_as(t) > .5
    both = ((sa == 1) & (sc2 == 1))[..., None, None]; some = ((sa != 0) | (sc2 != 0))[..., None, None] & ~both
    if 'vis' in b: s5 = syn.view(-1, 1, 1, 1, 1, 1); first = torch.zeros_like(both); first[:, 0] = True; both = torch.where(s5, first & v, both.expand_as(m)); some = torch.where(s5, torch.zeros_like(m), some.expand_as(m))
    pos = m & both; uns = (d < 1.3 * r[..., None, None]) & some & ~pos
    T[:, 10:16] = pos.any(2).any(1).float(); W[:, 10:16] *= 1 - (uns.any(2).any(1) & ~pos.any(2).any(1)).float()
    pz = (pos & zk[..., None, None]).float(); zs = torch.where(flip[:, None, None, None], z0, z0); T[:, 17:23] = (pz * zs[..., None, None]).sum((1, 2)) / pz.sum((1, 2)).clamp(min=1); ZW[:, :6] = (pz.sum((1, 2)) > 0).float()
    lf = pos[:, :, 0].any(1).any(1); rt = pos[:, :, 1].any(1).any(1); left = torch.where(flip[:, None, None], rt, lf); T[:, 23] = left.float(); ZW[:, 6] = (lf ^ rt).float()
    # ---- trunk: shoulders and hips ----
    q = kp[:, :, :, [0, 4]]; qs = st[:, :, :, [0, 4]]; nq = (qs == 1).sum((2, 3)); poly = torch.stack([q[:, :, 0, 0], q[:, :, 1, 0], q[:, :, 1, 1], q[:, :, 0, 1]], 2); nx = poly.roll(-1, 2)
    y1, y2, x1, x2 = poly[..., 1, None, None], nx[..., 1, None, None], poly[..., 0, None, None], nx[..., 0, None, None]; dy = y2 - y1; cr = ((y1 > Y) != (y2 > Y)) & (X < x1 + (Y - y1) / torch.where(dy.abs() < 1e-6, torch.full_like(dy, 1e-6), dy) * (x2 - x1)); ins = cr.sum(2) % 2 == 1
    e, _ = seg(x1, y1, x2, y2, X, Y); ins = ins | (e.amin(2) < 1.2); full4 = (nq >= 3) & (qs != 0).all(-1).all(-1); T[:, 16] = (ins & full4[..., None, None]).any(1).float()
    mid = q[:, :, :, 0].mean(2); shw = torch.hypot(*(q[:, :, 0, 0] - q[:, :, 1, 0]).unbind(-1)); part = (qs != 0).any(-1).any(-1) & ~full4; cen = (q * (qs != 0)[..., None]).sum((2, 3)) / (qs != 0).sum((2, 3)).clamp(min=1)[..., None]
    rr = torch.maximum(1.7 * shw, .35 * size); W[:, 16] *= 1 - ((torch.hypot(X - cen[..., 0, None, None], Y - cen[..., 1, None, None]) < rr[..., None, None]) & part[..., None, None]).any(1).float() * (1 - T[:, 16])
    # ---- regions without labels ----
    ig = b['ign']; ic = tr(ig[..., :2]); im = torch.hypot(X - ic[..., 0, None, None], Y - ic[..., 1, None, None]) < ig[..., 2, None, None] * sc[:, None, None, None]; im = im & (ig[..., 2] > 0)[..., None, None]
    for grp, chs in ((0, list(range(17))), (1, FOOT_CH), (2, HAND_CH)): mk = (im & (ig[..., 3] == grp)[..., None, None]).any(1); W[:, chs] *= 1 - mk[:, None].float() * (1 - (T[:, chs] > .5).float() * (grp != 0))
    if syn.any(): # the rendered body has no usable head or trunk
        near = ((kp[:, 0, :, [0, 4]] > -.35 * G) & (kp[:, 0, :, [0, 4]] < 1.35 * G)).all(-1).any(-1).any(-1) & syn; W[near, 0] = 0; W[near, 16] = 0
    # ---- Open Images: boxes only ----
    oi = kind == 1; mil = None
    if oi.any():
        W[oi] = 0; T[oi] = 0; ZW[oi] = 0; A = torch.eye(3, device=dev).repeat(B, 1, 1); A[:, :2] = M; I = torch.linalg.inv(A)[:, :2]; src = torch.einsum('bij,hwj->bhwi', I, torch.stack([X / k, Y / k, torch.ones_like(X)], -1))
        bx = b['box']; cls = bx[..., 0]; cx, cy, hw, hh = (bx[..., 1] + bx[..., 3]) / 2, (bx[..., 2] + bx[..., 4]) / 2, (bx[..., 3] - bx[..., 1]).clamp(min=1) / 2, (bx[..., 4] - bx[..., 2]).clamp(min=1) / 2
        ux, uy = (src[:, None, ..., 0] - cx[..., None, None]) / hw[..., None, None], (src[:, None, ..., 1] - cy[..., None, None]) / hh[..., None, None]; ell = ux * ux + uy * uy; has = lambda c: ((cls == c) & oi[:, None])[..., None, None]; box = (ux.abs() < 1) & (uy.abs() < 1)
        inb = lambda *cs: torch.stack([(box & has(c)).any(1) for c in cs]).any(0); core = lambda c, f: ((ell < f) & has(c)).any(1)
        arms, legs, faces = inb(2, 3), inb(0, 1), inb(4, 5)
        def put(mask, chs, val): mm = mask[:, None].float(); T[:, chs] = torch.where(mm > 0, torch.full_like(T[:, chs], val), T[:, chs]); W[:, chs] = torch.maximum(W[:, chs], mm)
        armch, legch = ARM_KP + [10, 11, 12], LEG_KP + [13, 14, 15]
        put(core(0, .8) & ~arms, armch + [0, 16], 0.); put(core(1, .6) & ~arms, armch + [0], 0.); put(core(3, .8) & ~legs, legch + [0], 0.); put(core(2, .6) & ~legs, legch + [0], 0.); put(core(4, .8) & ~legs & ~arms, armch + legch, 0.)
        put(core(0, .3) & ~arms, [15], 1.); put(core(3, .3) & ~legs, [12], 1.)
        fc = tr(torch.stack([cx, cy], -1)); fg, _ = dots(fc, (cls == 4) & oi[:, None], sig[:, :1].expand_as(cls).clamp(min=2.), size[:, :1].expand_as(cls)); near = ((torch.hypot(X - fc[..., 0, None, None], Y - fc[..., 1, None, None]) < 5) & has(4)).any(1); T[:, 0] = torch.where(near, fg.amax(1), T[:, 0]); W[:, 0] = torch.maximum(W[:, 0], near.float())
        on = lambda c: (box & has(c)); mil = [(on(1), [13, 14, 15]), (on(2), [10, 11, 12])]          # somewhere in the box there is a leg / an arm
    return T, W, ZW, mil


def blur1d(x, k):                         # x B×C×H×W, k B×n (same kernel for all channels), along the last axis
    B, C, H, W = x.shape; n = k.shape[1]; return F.conv2d(F.pad(x, (n // 2, n // 2, 0, 0), mode='replicate').reshape(1, B * C, H, W + 2 * (n // 2)), k.repeat_interleave(C, 0).view(B * C, 1, 1, n), groups=B * C).view(B, C, H, W)


def photo(x, g):
    """colour, light, blur (also the streaks of a moving phone), noise, coarse pixels, a covered patch"""
    B = x.shape[0]; dev = x.device; U = lambda a, b, *s: torch.rand(B, *s, device=dev, generator=g) * (b - a) + a; P = lambda p: torch.rand(B, 1, 1, 1, device=dev, generator=g) < p
    x = x * U(.5, 1.45, 1, 1, 1) + U(-30, 30, 1, 1, 1); m = x.mean(1, keepdim=True); x = m + (x - m) * U(.3, 1.5, 1, 1, 1); x = x * U(.86, 1.14, 3, 1, 1); c = x.mean((1, 2, 3), keepdim=True); x = c + (x - c) * U(.7, 1.3, 1, 1, 1)
    r = torch.arange(-6, 7, device=dev).float(); sg = U(.3, 2., 1); k = torch.exp(-r ** 2 / (2 * sg ** 2)); k = k / k.sum(1, keepdim=True); y = blur1d(blur1d(x, k).transpose(2, 3), k).transpose(2, 3); x = torch.where(P(.3), y, x)
    ln = U(1, 6, 1); k = (r.abs() <= ln).float(); k = k / k.sum(1, keepdim=True); h = torch.rand(B, 1, 1, 1, device=dev, generator=g) < .5; mb = torch.where(h, blur1d(x, k), blur1d(x.transpose(2, 3), k).transpose(2, 3)); x = torch.where(P(.22), mb, x)
    lo = F.interpolate(F.interpolate(x, scale_factor=.4, mode='area'), size=x.shape[2:], mode='bilinear', align_corners=False); x = torch.where(P(.14), lo, x)
    x = x + torch.randn(x.shape, device=dev, generator=g) * U(0, 13, 1, 1, 1) * P(.4); gr = x.mean(1, keepdim=True).expand_as(x); x = torch.where(P(.06), gr, x)
    cx, cy, w = U(0, S, 1, 1), U(0, S, 1, 1), U(14, 60, 1, 1); yy, xx = torch.meshgrid(torch.arange(x.shape[2], device=dev), torch.arange(x.shape[3], device=dev), indexing='ij'); pt = ((xx - cx).abs() < w) & ((yy - cy).abs() < w); x = torch.where(pt[:, None] & P(.1), U(0, 255, 3, 1, 1), x)
    return x.clamp(0, 255)


def loss(o, T, W, ZW, mil=None):
    n = o.shape[0]; o = o.float(); h, t, w = o[:, :10], T[:, :10], W[:, :10]; p = torch.sigmoid(h).clamp(1e-4, 1 - 1e-4); pos = (t > .99).float(); lp = -(1 - p) ** 2 * torch.log(p) * pos; ln = -(1 - t) ** 4 * p ** 2 * torch.log(1 - p) * (1 - pos); lk = ((lp + ln) * w).sum() / (pos * w).sum().clamp(min=n)
    b, tb, wb = o[:, 10:17], T[:, 10:17], W[:, 10:17]; lb = (F.binary_cross_entropy_with_logits(b, tb, reduction='none') * (1 + 2 * tb) * wb).mean(); pb, tt = torch.sigmoid(b) * wb, tb * wb; dice = 1 - (2 * (pb * tt).sum((2, 3)) + 1) / (pb.sum((2, 3)) + tt.sum((2, 3)) + 1); lb = lb * 6 + dice.mean() * 1.5
    z = torch.tanh(o[:, 17:23]); lz = ((z - T[:, 17:23]).abs() * ZW[:, :6]).sum() / ZW[:, :6].sum().clamp(min=1); ls = (F.binary_cross_entropy_with_logits(o[:, 23], T[:, 23], reduction='none') * ZW[:, 6]).sum() / ZW[:, 6].sum().clamp(min=1); lm = o.new_zeros(())
    for box, chs in mil or []:
        i, j = torch.nonzero(box.flatten(2).any(-1), as_tuple=True)
        if len(i): v = torch.sigmoid(o[i][:, chs]).amax(1).flatten(1) * box[i, j].flatten(1); lm = lm - torch.log(v.topk(24, 1).values.mean(1).clamp(min=1e-4)).sum() / n
    return lk + lb + .6 * lz + .3 * ls + .5 * lm, tuple(float(v.detach()) for v in (lk, lb, lz, ls, lm))
