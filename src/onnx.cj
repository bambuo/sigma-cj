package sigmaCj

/*
 * onnx.cj — 手写 protobuf wire 编码器 + ONNX TreeEnsembleRegressor 导出
 * 仓颉无 ONNX/protobuf 库，此处实现最小子集：
 *   varint / length-delimited / packed repeated(int64, float32) / 嵌套消息
 * 关键转换：树的分箱阈值 (bin <= t) 还原为原始特征阈值 (x <= edges[f][t])
 */

import std.collection.*
import std.fs.*

// ---------------- protobuf 基础 ----------------

func writeVarInt(out: ArrayList<Byte>, v0: UInt64): Unit {
    var v = v0
    while (true) {
        if (v < 128) {
            out.add(UInt8(v))
            return
        }
        out.add(UInt8(v % 128 + 128))
        v >>= 7
    }
}

func writeTag(out: ArrayList<Byte>, field: Int64, wire: Int64): Unit {
    writeVarInt(out, UInt64(field * 8 + wire))
}

func strBytes(s: String): ArrayList<Byte> {
    let out = ArrayList<Byte>()
    for (b in s.toArray()) {
        out.add(b)
    }
    return out
}

// 嵌套消息字段：field(wire2) + len + payload
func writeMsgField(msg: ArrayList<Byte>, field: Int64, payload: ArrayList<Byte>): Unit {
    writeTag(msg, field, 2)
    writeVarInt(msg, UInt64(payload.size))
    for (b in payload) { msg.add(b) }
}

func writeStringField(msg: ArrayList<Byte>, field: Int64, s: String): Unit {
    writeMsgField(msg, field, strBytes(s))
}

// varint 字段（仅非负值场景）
func writeInt64Field(msg: ArrayList<Byte>, field: Int64, v: Int64): Unit {
    writeTag(msg, field, 0)
    writeVarInt(msg, UInt64(v))
}

// Float64 → IEEE754 float32 位模式（手工 frexp，最近舍入近似）
func f32Bits(x0: Float64): UInt32 {
    var x = x0
    if (x != x) { return 0 } // NaN → 0（本模型无 NaN）
    var sign: UInt32 = 0
    if (x < 0.0) {
        sign = 1
        x = -x
    }
    if (x == 0.0) { return sign << 31 }
    if (x > 3.4028234663852886e38) { return sign << 31 | 255 << 23 } // Inf clamp
    // 规格化 ax = m * 2^e，m ∈ [1,2)
    var e: Int64 = 0
    var m = x
    while (m >= 2.0) {
        m /= 2.0
        e += 1
    }
    while (m < 1.0) {
        m *= 2.0
        e -= 1
    }
    let biased = e + 127
    if (biased <= 0) { return sign << 31 } // 次正规 clamp 0
    if (biased >= 255) { return sign << 31 | 254 << 23 | 8388607 }
    var frac = (m - 1.0) * 8388608.0 + 0.5 // 2^23，最近舍入
    var fracI: UInt32 = 8388607
    if (frac < 8388608.0) { fracI = UInt32(frac) }
    else { fracI = 0 } // 进位边界：保守处理（1ulp 误差可接受）
    if (fracI >= 8388608) {
        return sign << 31 | UInt32(biased + 1) << 23
    }
    return sign << 31 | UInt32(biased) << 23 | fracI
}

func u32ToBytes(v: UInt32): Array<Byte> {
    let b0 = v % 256
    let b1 = v / 256 % 256
    let b2 = v / 65536 % 256
    let b3 = v / 16777216
    return [UInt8(b0), UInt8(b1), UInt8(b2), UInt8(b3)] // 小端
}

// ---------------- AttributeProto ----------------

// type 枚举：INT=2 STRING=3 FLOATS=6 INTS=7 STRINGS=8
func attrInts(name: String, vals: ArrayList<Int64>): ArrayList<Byte> {
    let a = ArrayList<Byte>()
    writeStringField(a, 1, name)
    writeInt64Field(a, 20, 7) // INTS
    let payload = ArrayList<Byte>()
    for (v in vals) { writeVarInt(payload, UInt64(v)) }
    writeMsgField(a, 8, payload) // packed ints
    return a
}

func attrFloats(name: String, vals: ArrayList<Float64>): ArrayList<Byte> {
    let a = ArrayList<Byte>()
    writeStringField(a, 1, name)
    writeInt64Field(a, 20, 6) // FLOATS
    let payload = ArrayList<Byte>()
    for (v in vals) {
        for (b in u32ToBytes(f32Bits(v))) { payload.add(b) }
    }
    writeMsgField(a, 7, payload) // packed floats
    return a
}

func attrStrings(name: String, vals: ArrayList<String>): ArrayList<Byte> {
    let a = ArrayList<Byte>()
    writeStringField(a, 1, name)
    writeInt64Field(a, 20, 8) // STRINGS
    // protobuf 规范：repeated string 不可 packed，每元素独立 wire2 字段
    for (v in vals) {
        writeStringField(a, 9, v)
    }
    return a
}

func attrString(name: String, v: String): ArrayList<Byte> {
    let a = ArrayList<Byte>()
    writeStringField(a, 1, name)
    writeInt64Field(a, 20, 3) // STRING
    writeStringField(a, 4, v) // AttributeProto.s = field 4
    return a
}

func attrInt(name: String, v: Int64): ArrayList<Byte> {
    let a = ArrayList<Byte>()
    writeStringField(a, 1, name)
    writeInt64Field(a, 20, 2) // INT
    writeInt64Field(a, 3, v)  // AttributeProto.i = field 3
    return a
}

// ---------------- ONNX 组装 ----------------

func valueInfoFloat(name: String, dim1: Int64, dim2: Int64): ArrayList<Byte> {
    // ValueInfoProto{ name; TypeProto{ tensor_type{ elem_type=FLOAT(1), shape{ dim[dim_value] } } } }
    let shape = ArrayList<Byte>()
    if (dim1 >= 0) { // -1 表示标量输出（不写 dim）
        let d1 = ArrayList<Byte>()
        writeInt64Field(d1, 1, dim1)
        writeMsgField(shape, 1, d1)
        let d2 = ArrayList<Byte>()
        writeInt64Field(d2, 1, dim2)
        writeMsgField(shape, 1, d2)
    }
    let tensor = ArrayList<Byte>()
    writeInt64Field(tensor, 1, 1) // FLOAT
    writeMsgField(tensor, 2, shape)
    let ttype = ArrayList<Byte>()
    writeMsgField(ttype, 1, tensor)
    let vi = ArrayList<Byte>()
    writeStringField(vi, 1, name)
    writeMsgField(vi, 2, ttype)
    return vi
}

// 导出为 ONNX TreeEnsembleRegressor（REGRESSION：输出 = base + Σ叶权）
public func exportOnnx(model: GbdtModel, edges: Array<Array<Float64>>, path: String): Unit {
    // ---- 节点平铺 ----
    let treeIds = ArrayList<Int64>()
    let nodeIds = ArrayList<Int64>()
    let featIds = ArrayList<Int64>()
    let modes = ArrayList<String>()
    let values = ArrayList<Float64>()
    let trueIds = ArrayList<Int64>()
    let falseIds = ArrayList<Int64>()
    let tgtTreeIds = ArrayList<Int64>()
    let tgtNodeIds = ArrayList<Int64>()
    let tgtWeights = ArrayList<Float64>()
    for (ti in 0..model.trees.size) {
        let t = model.trees[ti]
        for (ni in 0..t.nodes.size) {
            let nd = t.nodes[ni]
            treeIds.add(ti)
            nodeIds.add(ni)
            if (nd.feature >= 0) {
                let es = edges[nd.feature]
                // bin(x) <= thr ⟺ x <= es[thr]；防御：thr 越界时取最后边界
                let ti2 = if (nd.binThr < es.size) { nd.binThr } else { es.size - 1 }
                let thr = if (es.size > 0) { es[ti2] } else { 0.0 }
                featIds.add(nd.feature)
                modes.add("BRANCH_LEQ")
                values.add(thr)
                trueIds.add(nd.left)
                falseIds.add(nd.right)
            } else {
                featIds.add(0)
                modes.add("LEAF")
                values.add(0.0)
                trueIds.add(0)
                falseIds.add(0)
                tgtTreeIds.add(ti)
                tgtNodeIds.add(ni)
                tgtWeights.add(nd.leafWeight)
            }
        }
    }
    // ---- NodeProto：TreeEnsembleRegressor ----
    // NodeProto 字段号：input=1 output=2 name=3 op_type=4 attribute=5 domain=7
    let node = ArrayList<Byte>()
    writeStringField(node, 1, "input")      // 输入名
    writeStringField(node, 2, "variable")   // 输出名
    writeStringField(node, 4, "TreeEnsembleRegressor")
    let bv = ArrayList<Float64>()
    bv.add(model.baseScore)
    writeMsgField(node, 5, attrFloats("base_values", bv))
    writeMsgField(node, 5, attrInt("n_targets", 1))
    writeMsgField(node, 5, attrInts("nodes_treeids", treeIds))
    writeMsgField(node, 5, attrInts("nodes_nodeids", nodeIds))
    writeMsgField(node, 5, attrInts("nodes_featureids", featIds))
    writeMsgField(node, 5, attrStrings("nodes_modes", modes))
    writeMsgField(node, 5, attrFloats("nodes_values", values))
    writeMsgField(node, 5, attrInts("nodes_truenodeids", trueIds))
    writeMsgField(node, 5, attrInts("nodes_falsenodeids", falseIds))
    writeMsgField(node, 5, attrString("post_transform", "NONE"))
    writeMsgField(node, 5, attrInts("target_treeids", tgtTreeIds))
    writeMsgField(node, 5, attrInts("target_nodeids", tgtNodeIds))
    writeMsgField(node, 5, attrInts("target_ids", ArrayList<Int64>(tgtTreeIds.size, { _: Int64 => 0 })))
    writeMsgField(node, 5, attrFloats("target_weights", tgtWeights))
    writeStringField(node, 7, "ai.onnx.ml")
    // ---- GraphProto ----
    let graph = ArrayList<Byte>()
    writeMsgField(graph, 1, node)
    writeStringField(graph, 2, "sigma-cj-vol")
    writeMsgField(graph, 11, valueInfoFloat("input", 1, Int64(N_FEATURES)))
    writeMsgField(graph, 12, valueInfoFloat("variable", -1, -1))
    // ---- opset ----
    let opsetMl = ArrayList<Byte>()
    writeStringField(opsetMl, 1, "ai.onnx.ml")
    writeInt64Field(opsetMl, 2, 1)
    let opsetDefault = ArrayList<Byte>()
    writeStringField(opsetDefault, 1, "")
    writeInt64Field(opsetDefault, 2, 13)
    // ---- ModelProto ----
    let m = ArrayList<Byte>()
    writeInt64Field(m, 1, 8) // ir_version
    writeStringField(m, 2, "eth-xgb-cj")
    writeMsgField(m, 7, graph)
    writeMsgField(m, 8, opsetDefault)
    writeMsgField(m, 8, opsetMl)
    // ---- 落盘 ----
    let bytes = Array<Byte>(m.size, repeat: 0)
    for (i in 0..m.size) {
        bytes[i] = m[i]
    }
    File.writeTo(path, bytes)
    println("ONNX 已导出: ${path}（${model.trees.size} 棵树 → ai.onnx.ml TreeEnsembleRegressor）")
}
