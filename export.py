"""Weights → models/limbnet.onnx for the app (16-bit weights), checked against PyTorch."""
import argparse, os, numpy as np, torch, onnx, onnxruntime as ort, zipfile
from onnx import numpy_helper, TensorProto, helper
from common import Net, load_weights
ap = argparse.ArgumentParser(); ap.add_argument('--pt', default='/content/limbnet.pt'); ap.add_argument('--out', default='/content/limbnet_new.onnx'); ap.add_argument('--report', default='/content/report.txt'); A = ap.parse_args(); m = load_weights(Net(), A.pt).eval()
torch.onnx.export(m, (torch.rand(1, 3, 192, 192) * 255,), '/tmp/t.onnx', input_names=['image'], output_names=['maps'], dynamic_axes={'image': {2: 'h', 3: 'w'}, 'maps': {2: 'H', 3: 'W'}}, opset_version=17, dynamo=False)
g = onnx.load('/tmp/t.onnx'); gr = g.graph; new, casts = [], []
for t in gr.initializer:
    a = numpy_helper.to_array(t)
    if t.data_type == TensorProto.FLOAT and a.size > 64: new.append(numpy_helper.from_array(a.astype(np.float16), t.name + '_h')); casts.append(helper.make_node('Cast', [t.name + '_h'], [t.name], to=TensorProto.FLOAT, name='c_' + t.name))
    else: new.append(t)
del gr.initializer[:]; gr.initializer.extend(new); nodes = list(gr.node); del gr.node[:]; gr.node.extend(casts + nodes)
for n in gr.node: n.doc_string = ''
onnx.checker.check_model(g); onnx.save(g, A.out); s = ort.InferenceSession(A.out, providers=['CPUExecutionProvider']); worst = 0
for hw in ((192, 192), (256, 160), (160, 256), (224, 192)):
    x = torch.rand(1, 3, *hw) * 255
    with torch.no_grad(): worst = max(worst, float(np.abs(torch.sigmoid(m(x)).numpy() - 1 / (1 + np.exp(-s.run(None, {'image': x.numpy()})[0]))).max()))
assert worst < .05, worst
with zipfile.ZipFile(A.out.replace('.onnx', '.zip'), 'w', zipfile.ZIP_DEFLATED) as z:
    z.write(A.out, 'limbnet_new.onnx'); half = A.out.replace('.onnx', '_half.pt'); torch.save({k: v.half() if v.is_floating_point() else v for k, v in m.state_dict().items()}, half); z.write(half, 'limbnet_new.pt')
    if os.path.exists(A.report): z.write(A.report, 'report.txt')
print('書き出しました', A.out, round(os.path.getsize(A.out) / 1e6, 1), 'MB、変換の誤差', round(worst, 4))
