import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

# Input [1, 128, 256] -> Reshape to [128, 256] -> Gemm(transB=1, W=[128, 256], bias=[128]) -> Relu -> [128, 128]
M, K, N = 128, 256, 128
rng = np.random.default_rng(42)

shape_np = np.array([M, K], dtype=np.int64)
w_np = (rng.standard_normal((N, K)) * 0.05).astype(np.float16)  # transposed: [N, K]
b_np = (rng.standard_normal((N,)) * 0.01).astype(np.float16)

shape_init = numpy_helper.from_array(shape_np, name="target_shape")
w_init = numpy_helper.from_array(w_np, name="W_T")
b_init = numpy_helper.from_array(b_np, name="bias")

X = helper.make_tensor_value_info("X", TensorProto.FLOAT16, [1, M, K])
shape_vi = helper.make_tensor_value_info("target_shape", TensorProto.INT64, [2])
W_vi = helper.make_tensor_value_info("W_T", TensorProto.FLOAT16, [N, K])
bias_vi = helper.make_tensor_value_info("bias", TensorProto.FLOAT16, [N])
Y = helper.make_tensor_value_info("Y", TensorProto.FLOAT16, [M, N])

reshape_node = helper.make_node("Reshape", ["X", "target_shape"], ["A_2d"])
gemm_node = helper.make_node(
    "Gemm",
    ["A_2d", "W_T", "bias"],
    ["gemm_out"],
    alpha=1.0,
    beta=1.0,
    transA=0,
    transB=1,
)
relu_node = helper.make_node("Relu", ["gemm_out"], ["Y"])

graph = helper.make_graph(
    [reshape_node, gemm_node, relu_node],
    "mlp_block",
    [X, shape_vi, W_vi, bias_vi],
    [Y],
    initializer=[shape_init, w_init, b_init],
)
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
onnx.checker.check_model(model)
onnx.save(model, "build/test.onnx")
print("Wrote build/test.onnx with Reshape + Gemm(transB=1) + Relu")
