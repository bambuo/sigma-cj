package sigmaCj

/*
 * gbdt.cj — 手写 XGBoost 风格 GBDT（二分类）
 * 核心：二阶泰勒目标 + 正则化 Ω = γT + ½λΣw² + 直方图分裂加速
 */

import std.collection.*
import std.convert.*
import std.fs.*
import std.math.*
import std.random.*
import std.sort.*

public let N_BINS = 64

// ---------------- 模型结构 ----------------

public struct TreeNode {
    public var feature: Int64 = -1 // -1 = 叶子
    public var binThr: Int64 = 0 // 分箱阈值：bin <= thr 走左
    public var left: Int64 = -1
    public var right: Int64 = -1
    public var leafWeight: Float64 = 0.0

    public init() {}
}

public struct Tree {
    let nodes: Array<TreeNode>

    public init(nodes: Array<TreeNode>) {
        this.nodes = nodes
    }

    // bins: 单样本的分箱特征
    public func predict(bins: Array<Int64>): Float64 {
        var i = 0
        while (true) {
            let nd = nodes[i]
            if (nd.feature < 0) {
                return nd.leafWeight
            }
            if (bins[nd.feature] <= nd.binThr) {
                i = nd.left
            } else {
                i = nd.right
            }
        }
        return 0.0 // unreachable
    }

    // allBins: [feature][sample] 全量分箱表，按样本下标预测（训练期热路径）
    public func predictAt(allBins: Array<Array<Int64>>, sampleIdx: Int64): Float64 {
        var i = 0
        while (true) {
            let nd = nodes[i]
            if (nd.feature < 0) {
                return nd.leafWeight
            }
            if (allBins[nd.feature][sampleIdx] <= nd.binThr) {
                i = nd.left
            } else {
                i = nd.right
            }
        }
        return 0.0 // unreachable
    }
}

public struct GbdtParams {
    public var nRounds: Int64 = 400
    public var eta: Float64 = 0.1 // shrinkage
    public var maxDepth: Int64 = 5
    public var minChildWeight: Float64 = 10.0
    public var regLambda: Float64 = 1.0
    public var gamma: Float64 = 0.05
    public var subsample: Float64 = 0.8
    public var colsample: Float64 = 0.8
    public var earlyStop: Int64 = 50
    public var seed: Int64 = 42
    public var loss: String = "logistic" // "logistic"（二分类）| "squared"（回归）

    public init() {}
}

public class GbdtModel {
    public var trees = ArrayList<Tree>()
    public var baseScore: Float64 = 0.0
    public var featureGain = Array<Float64>(N_FEATURES, repeat: 0.0)
    public var bestRound: Int64 = 0

    public func predictRaw(bins: Array<Int64>): Float64 {
        var s = baseScore
        for (t in trees) {
            s += t.predict(bins)
        }
        return s
    }

    public func predictProb(bins: Array<Int64>): Float64 {
        return sigmoid(predictRaw(bins))
    }
}

func sigmoid(x: Float64): Float64 {
    if (x >= 35.0) { return 1.0 }
    if (x <= -35.0) { return 0.0 }
    return 1.0 / (1.0 + exp(-x))
}

// ---------------- 分箱 ----------------

// 用训练样本估计每个特征的分位数边界（防泄露：只喂训练集）
public func buildBinEdges(train: ArrayList<Sample>): Array<Array<Float64>> {
    let m = train.size
    let edges = Array<Array<Float64>>(N_FEATURES, repeat: Array<Float64>(0, repeat: 0.0))
    for (f in 0..N_FEATURES) {
        let vals = Array<Float64>(m, repeat: 0.0)
        for (i in 0..m) {
            vals[i] = train[i].feats[f]
        }
        sort(vals, lessThan: { a, b => a < b })
        let es = ArrayList<Float64>()
        for (b in 1..N_BINS) {
            let pos = b * m / N_BINS
            let v = vals[pos]
            // 去重相邻等值边界
            if (es.size == 0 || es[es.size - 1] < v) {
                es.add(v)
            }
        }
        edges[f] = es.toArray()
    }
    return edges
}

// 原始特征 → 分箱索引（线性扫边界，够快）
public func binSample(s: Sample, edges: Array<Array<Float64>>): Array<Int64> {
    let bins = Array<Int64>(N_FEATURES, repeat: 0)
    for (f in 0..N_FEATURES) {
        let v = s.feats[f]
        var b: Int64 = 0
        let es = edges[f]
        while (b < es.size && v > es[b]) {
            b += 1
        }
        bins[f] = b
    }
    return bins
}

// ---------------- 单棵树生长（直方图算法） ----------------

// node 帧式：节点索引 + 该节点样本下标
struct NodeFrame {
    var nodeIdx: Int64
    var samples: ArrayList<Int64>

    init(nodeIdx: Int64, samples: ArrayList<Int64>) {
        this.nodeIdx = nodeIdx
        this.samples = samples
    }
}

func growTree(model: GbdtModel, g: Array<Float64>, h: Array<Float64>, bins: Array<Array<Int64>>,
    sampleIdx: ArrayList<Int64>, featMask: Array<Bool>, p: GbdtParams): Tree {
    let nodes = ArrayList<TreeNode>()
    nodes.add(TreeNode())

    // 根帧
    var layer = ArrayList<NodeFrame>()
    layer.add(NodeFrame(0, sampleIdx))

    var d: Int64 = 0
    while (layer.size > 0 && d < p.maxDepth) {
        let next = ArrayList<NodeFrame>()
        for (frame in layer) {
            let node = frame.nodeIdx
            let ss = frame.samples
            // 节点累计梯度
            var G = 0.0
            var H = 0.0
            for (idx in ss) {
                G += g[idx]
                H += h[idx]
            }
            // 直方图找最优分裂
            var bestGain = 0.0 // 门槛 = gamma，见 gain > bestGain + gamma 判定
            var bestFeat: Int64 = -1
            var bestThr: Int64 = -1
            let parentScore = G * G / (H + p.regLambda)
            for (f in 0..N_FEATURES) {
                if (!featMask[f]) { continue }
                let histG = Array<Float64>(N_BINS, repeat: 0.0)
                let histH = Array<Float64>(N_BINS, repeat: 0.0)
                let binsF = bins[f]
                for (idx in ss) {
                    let b = binsF[idx]
                    histG[b] += g[idx]
                    histH[b] += h[idx]
                }
                var GL = 0.0
                var HL = 0.0
                for (b in 0..N_BINS - 1) { // b 为左子树上界
                    GL += histG[b]
                    HL += histH[b]
                    if (HL < p.minChildWeight) { continue }
                    let HR = H - HL
                    if (HR < p.minChildWeight) { continue }
                    let gain = GL * GL / (HL + p.regLambda) + (G - GL) * (G - GL) / (HR + p.regLambda) - parentScore
                    if (gain > bestGain) {
                        bestGain = gain
                        bestFeat = f
                        bestThr = b
                    }
                }
            }
            // 分裂 or 叶子
            if (bestFeat >= 0 && bestGain > p.gamma) {
                let li = nodes.size
                nodes.add(TreeNode())
                let ri = nodes.size
                nodes.add(TreeNode())
                let leftS = ArrayList<Int64>()
                let rightS = ArrayList<Int64>()
                let binsF = bins[bestFeat]
                for (idx in ss) {
                    if (binsF[idx] <= bestThr) {
                        leftS.add(idx)
                    } else {
                        rightS.add(idx)
                    }
                }
                var nd = nodes[node]
                nd.feature = bestFeat
                nd.binThr = bestThr
                nd.left = li
                nd.right = ri
                nodes[node] = nd
                model.featureGain[bestFeat] += bestGain
                if (leftS.size > 0) { next.add(NodeFrame(li, leftS)) }
                if (rightS.size > 0) { next.add(NodeFrame(ri, rightS)) }
            } else {
                var nd = nodes[node]
                nd.feature = -1
                nd.leafWeight = -p.eta * G / (H + p.regLambda)
                nodes[node] = nd
            }
        }
        layer = next
        d += 1
    }
    // 未处理的层（超深度）全部补成叶子
    for (frame in layer) {
        var G = 0.0
        var H = 0.0
        for (idx in frame.samples) {
            G += g[idx]
            H += h[idx]
        }
        var nd = nodes[frame.nodeIdx]
        nd.feature = -1
        nd.leafWeight = -p.eta * G / (H + p.regLambda)
        nodes[frame.nodeIdx] = nd
    }
    return Tree(nodes.toArray())
}

// ---------------- 训练入口 ----------------

// bins: [feature][sample]（全部样本已分箱），trainIdx/valIdx 为下标集合
// targets: 回归目标（loss="squared" 时生效；logistic 模式忽略）
public func trainGbdt(bins: Array<Array<Int64>>, labels: Array<Int64>, targets: Array<Float64>,
    trainIdx: ArrayList<Int64>, valIdx: ArrayList<Int64>, p: GbdtParams): GbdtModel {
    let m = trainIdx.size
    let model = GbdtModel()
    if (p.loss == "squared") {
        // base score = 训练目标均值
        var s = 0.0
        for (i in trainIdx) {
            s += targets[i]
        }
        model.baseScore = s / Float64(m)
    } else {
        // base score = logit(正例率)
        var pos: Int64 = 0
        for (i in trainIdx) {
            pos += labels[i]
        }
        let pr = min(max(Float64(pos) / Float64(m), 1e-6), 1.0 - 1e-6)
        model.baseScore = log(pr / (1.0 - pr))
    }

    let rng = Random(UInt64(p.seed))
    var raw = Array<Float64>(labels.size, repeat: model.baseScore)
    var bestLoss = 1e18
    var bestTreeCount: Int64 = 0
    var roundsNoImprove: Int64 = 0

    for (round in 0..p.nRounds) {
        // 一、二阶梯度
        let g = Array<Float64>(labels.size, repeat: 0.0)
        let hh = Array<Float64>(labels.size, repeat: 0.0)
        if (p.loss == "squared") {
            for (i in 0..labels.size) {
                g[i] = raw[i] - targets[i]
                hh[i] = 1.0
            }
        } else {
            for (i in 0..labels.size) {
                let prob = sigmoid(raw[i])
                g[i] = prob - Float64(labels[i])
                hh[i] = max(prob * (1.0 - prob), 1e-6)
            }
        }
        // 行采样
        let rowIdx = ArrayList<Int64>()
        for (i in trainIdx) {
            if (rng.nextFloat64() < p.subsample) {
                rowIdx.add(i)
            }
        }
        if (rowIdx.size < 10) {
            rowIdx.clear()
            for (i in trainIdx) { rowIdx.add(i) }
        }
        // 列采样
        let featMask = Array<Bool>(N_FEATURES, repeat: false)
        for (f in 0..N_FEATURES) {
            featMask[f] = rng.nextFloat64() < p.colsample
        }
        let tree = growTree(model, g, hh, bins, rowIdx, featMask, p)
        model.trees.add(tree)
        for (i in 0..labels.size) {
            raw[i] += tree.predictAt(bins, i)
        }
        // 验证集损失（logistic: logloss / squared: MSE）+ 早停
        var loss = 0.0
        if (p.loss == "squared") {
            for (i in valIdx) {
                let d = raw[i] - targets[i]
                loss += d * d
            }
        } else {
            for (i in valIdx) {
                let prob = sigmoid(raw[i])
                let y = Float64(labels[i])
                loss += -(y * log(max(prob, 1e-12)) + (1.0 - y) * log(max(1.0 - prob, 1e-12)))
            }
        }
        loss /= Float64(valIdx.size)
        if (loss < bestLoss - 1e-6) {
            bestLoss = loss
            bestTreeCount = model.trees.size
            roundsNoImprove = 0
        } else {
            roundsNoImprove += 1
            if (roundsNoImprove >= p.earlyStop) {
                model.bestRound = bestTreeCount
                break
            }
        }
        if ((round + 1) % 50 == 0) {
            println("round ${round + 1}/${p.nRounds} val_logloss=${loss}")
        }
        model.bestRound = bestTreeCount
    }
    // 截到最优轮
    while (model.trees.size > model.bestRound) {
        model.trees.remove(at: model.trees.size - 1)
    }
    return model
}

// ---------------- 模型持久化 ----------------
// 文本格式：BASE / EDGES(E 行) / TREES(T+N 行) / QUANT（vol 目标分位）

public func saveModel(model: GbdtModel, edges: Array<Array<Float64>>, quantiles: Array<Float64>,
    path: String): Unit {
    let sb = StringBuilder()
    sb.append("BASE ${model.baseScore}\n")
    sb.append("EDGES ${edges.size}\n")
    for (f in 0..edges.size) {
        sb.append("E ${f} ${edges[f].size}")
        for (v in edges[f]) {
            sb.append(" ${v}")
        }
        sb.append("\n")
    }
    sb.append("TREES ${model.trees.size}\n")
    for (t in model.trees) {
        sb.append("T ${t.nodes.size}\n")
        for (nd in t.nodes) {
            sb.append("N ${nd.feature} ${nd.binThr} ${nd.left} ${nd.right} ${nd.leafWeight}\n")
        }
    }
    sb.append("QUANT")
    for (qv in quantiles) {
        sb.append(" ${qv}")
    }
    sb.append("\n")
    File.writeTo(path, sb.toString().toArray())
    println("模型已保存: ${path}（${model.trees.size} 棵树，${edges.size} 特征分箱）")
}

public func loadModel(path: String): (GbdtModel, Array<Array<Float64>>, Array<Float64>) {
    let text = String.fromUtf8(File.readFrom(path))
    let lines = text.split("\n")
    let model = GbdtModel()
    var edges = Array<Array<Float64>>(1, { _ => Array<Float64>(0, repeat: 0.0) })
    var quantiles = Array<Float64>(5, repeat: 0.0)
    var nodes = ArrayList<TreeNode>()
    var readingNodes = false
    for (line in lines) {
        if (line.size == 0) { continue }
        let cols = line.split(" ")
        if (cols[0] == "BASE") {
            model.baseScore = Float64.parse(cols[1])
        } else if (cols[0] == "EDGES") {
            let nEdges = Int64.parse(cols[1])
            edges = Array<Array<Float64>>(nEdges, { _ => Array<Float64>(0, repeat: 0.0) })
        } else if (cols[0] == "E") {
            let f = Int64.parse(cols[1])
            let cnt = Int64.parse(cols[2])
            let es = ArrayList<Float64>()
            for (j in 0..cnt) {
                es.add(Float64.parse(cols[3 + j]))
            }
            edges[f] = es.toArray()
        } else if (cols[0] == "TREES") {
            // 树数量仅作记录
            ()
        } else if (cols[0] == "T") {
            if (nodes.size > 0) {
                model.trees.add(Tree(nodes.toArray()))
            }
            nodes = ArrayList<TreeNode>()
            readingNodes = true
        } else if (cols[0] == "N" && readingNodes) {
            var nd = TreeNode()
            nd.feature = Int64.parse(cols[1])
            nd.binThr = Int64.parse(cols[2])
            nd.left = Int64.parse(cols[3])
            nd.right = Int64.parse(cols[4])
            nd.leafWeight = Float64.parse(cols[5])
            nodes.add(nd)
        } else if (cols[0] == "QUANT") {
            for (j in 0..5) {
                quantiles[j] = Float64.parse(cols[1 + j])
            }
        }
    }
    if (nodes.size > 0) {
        model.trees.add(Tree(nodes.toArray()))
    }
    println("模型已加载: ${path}（${model.trees.size} 棵树）")
    return (model, edges, quantiles)
}
