"""Shared definitions: joints, bones, the network."""
import math, torch, torch.nn as nn, torch.nn.functional as F, timm

KP = ['head', 'shoulder', 'elbow', 'wrist', 'hand', 'hip', 'knee', 'ankle', 'heel', 'toe']
BN = ['ua', 'fa', 'hd', 'th', 'sh', 'ft', 'tr']
J = KP[1:]                                        # joints that exist on both sides
ENDS = dict(ua=('shoulder', 'elbow'), fa=('elbow', 'wrist'), hd=('wrist', 'hand'), th=('hip', 'knee'), sh=('knee', 'ankle'), ft=('heel', 'toe'))
RAD = dict(ua=.17, fa=.15, hd=.42, th=.2, sh=.15, ft=.2)   # half width of a bone's area, in bone lengths
LEN = dict(ua=.275, fa=.255, hd=.085, th=.395, sh=.374, ft=.23)
S, G = 224, 56                                    # network input / output size while training


class Sep(nn.Module):
    def __init__(s, i, o):
        super().__init__(); s.d = nn.Conv2d(i, i, 3, 1, 1, groups=i, bias=False); s.b1 = nn.BatchNorm2d(i); s.p = nn.Conv2d(i, o, 1, bias=False); s.b2 = nn.BatchNorm2d(o)

    def forward(s, x): return F.relu6(s.b2(s.p(F.relu6(s.b1(s.d(x))))))


class Net(nn.Module):
    """MobileNetV3-Large + small decoder; 24 maps at a quarter of the input size (logits)."""
    def __init__(s, C=24, w=80):
        super().__init__(); s.bb = timm.create_model('mobilenetv3_large_100', features_only=True, pretrained=False)
        ch = s.bb.feature_info.channels()[1:]; s.lat = nn.ModuleList([nn.Sequential(nn.Conv2d(c, w, 1, bias=False), nn.BatchNorm2d(w)) for c in ch]); s.ctx = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(ch[-1], w, 1), nn.ReLU6())
        s.up = nn.ModuleList([Sep(w, w) for _ in range(3)]); s.fin = Sep(w, w); s.out = nn.Conv2d(w, C, 1)
        s.register_buffer('mean', torch.tensor([123.675, 116.28, 103.53]).view(1, 3, 1, 1)); s.register_buffer('std', torch.tensor([58.395, 57.12, 57.375]).view(1, 3, 1, 1))

    def forward(s, x):
        f = s.bb((x - s.mean) / s.std)[1:]; y = s.lat[3](f[3]) + s.ctx(f[3])
        for i in (2, 1, 0): y = s.up[i](F.interpolate(y, scale_factor=2., mode='nearest') + s.lat[i](f[i]))
        return s.out(s.fin(y))


def load_weights(m, path):
    sd = torch.load(path, weights_only=True, map_location='cpu'); m.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in sd.items()}); return m
