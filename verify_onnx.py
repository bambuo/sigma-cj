#!/usr/bin/env python3
"""verify_onnx.py — 校验导出的 ONNX 模型与仓颉侧预测一致"""
import numpy as np
import onnxruntime as ort

sess = ort.InferenceSession("data/vol_model.onnx", providers=["CPUExecutionProvider"])
lines = open("data/onnx_check.txt").read().split()
feats = [float(x) for x in lines[:-2]]
cj_pred = float(lines[-1])

out = float(np.asarray(sess.run(None, {"input": [feats]})[0]).flatten()[0])

print(f"仓颉 predict (log): {cj_pred}")
print(f"ONNX 输出     (log): {out}")
diff = abs(out - cj_pred)
rel = diff / max(abs(cj_pred), 1e-9)
print(f"绝对差: {diff}  相对差: {rel}")
# 容差：388 棵树叶权/阈值 float32 化的预期累积误差 ~0.1% 量级
print("PASS" if rel < 1e-3 else "FAIL（超出 float32 预期精度）")
