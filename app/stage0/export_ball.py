"""Export the trained ball network (data/ballset/ball_net.pkl) to ONNX (app/static/ball_net.onnx) and check that onnxruntime gives the same numbers as JAX."""
import os, pickle, sys
import numpy as np
import onnx
from onnx import helper as H, TensorProto as T
import onnxruntime as ort
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_ball import CH, DATA, ROOT, STRIDE, forward

def build(P):
    nodes, inits = [], []
    def conv(name, x, out, act=True):
        for k in ("w", "b"):
            inits.append(onnx.numpy_helper.from_array(np.asarray(P[name][k], np.float32), f"{name}_{k}"))
        s = STRIDE.get(name, 1)
        nodes.append(H.make_node("Conv", [x, f"{name}_w", f"{name}_b"], [out if not act else out + "_c"], kernel_shape=[3, 3], pads=[1, 1, 1, 1], strides=[s, s]))
        if act:
            nodes.append(H.make_node("Relu", [out + "_c"], [out]))
        return out
    inits.append(onnx.numpy_helper.from_array(np.array([1, 1, 2, 2], np.float32), "two"))
    def up(x, out):
        nodes.append(H.make_node("Resize", [x, "", "two"], [out], mode="nearest", coordinate_transformation_mode="asymmetric", nearest_mode="floor"))
        return out
    a = conv("d1b", conv("d1", "x", "a0"), "a")
    b = conv("d2b", conv("d2", a, "b0"), "b")
    c = conv("d3b", conv("d3", b, "c0"), "c")
    nodes.append(H.make_node("Concat", [up(c, "cu"), b], ["cb"], axis=1))
    v = conv("u2", "cb", "v")
    nodes.append(H.make_node("Concat", [up(v, "vu"), a], ["va"], axis=1))
    conv("out", conv("u1", "va", "w"), "heat", False)
    g = H.make_graph(nodes, "ball", [H.make_tensor_value_info("x", T.FLOAT, [1, 9, "h", "w"])], [H.make_tensor_value_info("heat", T.FLOAT, [1, 1, "h2", "w2"])], inits)
    m = H.make_model(g, opset_imports=[H.make_opsetid("", 13)])
    m.ir_version = 8
    onnx.checker.check_model(m)
    return m

if __name__ == "__main__":
    P = pickle.load(open(os.path.join(DATA, "ball_net.pkl"), "rb"))
    out = os.path.join(ROOT, "app", "static", "ball_net.onnx")
    onnx.save(build(P), out)
    x = np.random.default_rng(0).random((1, 9, 64, 96), np.float32) - 0.5
    a = ort.InferenceSession(out, providers=["CPUExecutionProvider"]).run(None, {"x": x})[0][0, 0]
    b = np.asarray(forward(P, x))[0]
    print("size", os.path.getsize(out) // 1000, "kB; largest difference from JAX", float(np.abs(a - b).max()))
