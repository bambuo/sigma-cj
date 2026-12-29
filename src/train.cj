package sigmaCj

/*
 * train.cj — 时间序列切分 + 训练 + 评估
 * 铁律：按时间先后切分，绝不随机打乱（防未来信息泄露）
 */

import std.collection.*
import std.math.*
import std.sort.*

// 时间序列切分：train 70% / val 15% / test 15%
public struct Split {
    public let trainIdx: ArrayList<Int64>
    public let valIdx: ArrayList<Int64>
    public let testIdx: ArrayList<Int64>

    public init(trainIdx: ArrayList<Int64>, valIdx: ArrayList<Int64>, testIdx: ArrayList<Int64>) {
        this.trainIdx = trainIdx
        this.valIdx = valIdx
        this.testIdx = testIdx
    }
}

public func timeSplit(n: Int64): Split {
    let trainIdx = ArrayList<Int64>()
    let valIdx = ArrayList<Int64>()
    let testIdx = ArrayList<Int64>()
    let a = n * 7 / 10
    let b = n * 85 / 100
    for (i in 0..a) { trainIdx.add(i) }
    for (i in a..b) { valIdx.add(i) }
    for (i in b..n) { testIdx.add(i) }
    return Split(trainIdx, valIdx, testIdx)
}

// 全量样本分箱：返回 [feature][sample]
public func binAll(samples: ArrayList<Sample>, edges: Array<Array<Float64>>): Array<Array<Int64>> {
    let n = samples.size
    let allBins = Array<Array<Int64>>(N_FEATURES, { _ => Array<Int64>(n, repeat: 0) })
    for (i in 0..n) {
        let bins = binSample(samples[i], edges)
        for (f in 0..N_FEATURES) {
            allBins[f][i] = bins[f]
        }
    }
    return allBins
}

// 评估：准确率（跳过中性样本 label=-1）
public func accuracy(model: GbdtModel, allBins: Array<Array<Int64>>, labels: Array<Int64>,
    idx: ArrayList<Int64>): Float64 {
    var hit: Int64 = 0
    var cnt: Int64 = 0
    for (i in idx) {
        if (labels[i] < 0) { continue }
        let p = model.predictProb(binsAt(allBins, i))
        let pred: Int64 = if (p > 0.5) { 1 } else { 0 }
        if (pred == labels[i]) {
            hit += 1
        }
        cnt += 1
    }
    return if (cnt > 0) { Float64(hit) / Float64(cnt) } else { 0.0 }
}

// 取单样本分箱向量
public func binsAt(allBins: Array<Array<Int64>>, i: Int64): Array<Int64> {
    let v = Array<Int64>(N_FEATURES, repeat: 0)
    for (f in 0..N_FEATURES) {
        v[f] = allBins[f][i]
    }
    return v
}

// 评估：AUC（正例 rank 法）
public func auc(model: GbdtModel, allBins: Array<Array<Int64>>, labels: Array<Int64>,
    idx: ArrayList<Int64>, samples: ArrayList<Sample>): Float64 {
    // (prob, label) 对
    let n = idx.size
    let probs = ArrayList<Float64>()
    let labs = ArrayList<Int64>()
    for (i in idx) {
        if (labels[i] < 0) { continue } // 跳过中性样本
        probs.add(model.predictProb(binsAt(allBins, i)))
        labs.add(labels[i])
    }
    if (probs.size < 2) {
        return 0.5
    }
    // 按概率升序排序（下标排序）
    let order = Array<Int64>(probs.size, { j => j })
    let ord = ArrayList<Int64>()
    for (j in order) { ord.add(j) }
    sort(ord, lessThan: { x, y => probs[x] < probs[y] })
    var pos: Int64 = 0
    var neg: Int64 = 0
    var rankSum: Float64 = 0.0
    var r: Int64 = 1
    for (j in ord) {
        if (labs[j] == 1) {
            pos += 1
            rankSum += Float64(r)
        } else {
            neg += 1
        }
        r += 1
    }
    if (pos == 0 || neg == 0) {
        return 0.5
    }
    let np = Float64(pos)
    return (rankSum - np * (np + 1.0) / 2.0) / (np * Float64(neg))
}

// 概率分层：分 10 桶看未来收益单调性（交易价值的关键指标）
public func decileAnalysis(model: GbdtModel, allBins: Array<Array<Int64>>, idx: ArrayList<Int64>,
    samples: ArrayList<Sample>): Unit {
    let n = idx.size
    let pairs = ArrayList<(Float64, Float64)>() // (prob, futureRet)
    for (i in idx) {
        pairs.add((model.predictProb(binsAt(allBins, i)), samples[i].futureRet))
    }
    sort(pairs, lessThan: { a, b => a[0] < b[0] })
    println("\n--- 概率十分位 → 未来收益（单调性）---")
    println("桶   概率区间均值   平均未来收益   胜率")
    for (d in 0..10) {
        let lo = d * n / 10
        var hi = (d + 1) * n / 10
        if (d == 9) { hi = n }
        if (lo >= hi) { continue }
        var pSum = 0.0
        var rSum = 0.0
        var win: Int64 = 0
        for (i in lo..hi) {
            pSum += pairs[i][0]
            rSum += pairs[i][1]
            if (pairs[i][1] > 0.0) { win += 1 }
        }
        let cnt = Float64(hi - lo)
        println("D${d + 1}  ${pSum / cnt}   ${rSum / cnt}   ${Float64(win) / cnt}")
    }
}

// 特征重要性 top N
public func printFeatureImportance(model: GbdtModel, topN: Int64): Unit {
    let idx = Array<Int64>(N_FEATURES, { j => j })
    let order = ArrayList<Int64>()
    for (j in idx) { order.add(j) }
    sort(order, lessThan: { a, b => model.featureGain[a] > model.featureGain[b] })
    println("\n--- 特征重要性 Top ${topN}（累计分裂增益）---")
    var total = 0.0
    for (g in model.featureGain) { total += g }
    var k: Int64 = 0
    for (f in order) {
        if (k >= topN) { break }
        let pct = if (total > 0.0) { model.featureGain[f] / total * 100.0 } else { 0.0 }
        println("${k + 1}. ${FEATURE_NAMES[f]}  ${pct}%")
        k += 1
    }
}

// ---------------- walk-forward 滚动验证 ----------------
// 12 个月训练（尾部 15% 做早停 val）→ 预测未来 3 个月 → 整体前滚
// 每折独立重建分箱边界（只用该折训练段），严格无泄露

public struct WalkForwardReport {
    public let nFolds: Int64
    public let meanAcc: Float64
    public let stdAcc: Float64
    public let meanAuc: Float64
    public let stdAuc: Float64
    public let totalTrades: Int64
    public let meanWinRate: Float64
    public let totalLogRet: Float64
    public let totalNet: Float64
    public let bhNet: Float64
    public let perFold: Array<(Int64, Float64, Float64, Int64, Float64)> // (折, acc, auc, trades, winRate)

    public init(nFolds: Int64, meanAcc: Float64, stdAcc: Float64, meanAuc: Float64, stdAuc: Float64,
        totalTrades: Int64, meanWinRate: Float64, totalLogRet: Float64, totalNet: Float64, bhNet: Float64,
        perFold: Array<(Int64, Float64, Float64, Int64, Float64)>) {
        this.nFolds = nFolds
        this.meanAcc = meanAcc
        this.stdAcc = stdAcc
        this.meanAuc = meanAuc
        this.stdAuc = stdAuc
        this.totalTrades = totalTrades
        this.meanWinRate = meanWinRate
        this.totalLogRet = totalLogRet
        this.totalNet = totalNet
        this.bhNet = bhNet
        this.perFold = perFold
    }
}

public func walkForward(samples: ArrayList<Sample>, ks: ArrayList<Kline>, horizon: Int64,
    p: GbdtParams, q: Float64, warmup: Int64): WalkForwardReport {
    let n = samples.size
    let trainLen: Int64 = 8760 // 12 个月
    let foldLen: Int64 = 2160 // 3 个月
    let valLen: Int64 = trainLen / 7 // 训练尾部早停段
    let labels = Array<Int64>(n, { i => samples[i].label })

    var accs = ArrayList<Float64>()
    var aucs = ArrayList<Float64>()
    var foldRows = ArrayList<(Int64, Float64, Float64, Int64, Float64)>()
    var totalTrades: Int64 = 0
    var winRateSum: Float64 = 0.0
    var foldsWithTrades: Int64 = 0
    var totalLogRet: Float64 = 0.0
    var foldNo: Int64 = 0

    println("\n--- walk-forward：train ${trainLen}（含 val ${valLen}）→ test ${foldLen}，每折交易概率 top ${(1.0 - q) * 100.0}% ---")
    var start = trainLen
    while (start < n) {
        let teEnd = if (start + foldLen < n) { start + foldLen } else { n }
        let trStart = start - trainLen
        let trEnd = start - valLen
        // 索引：训练/验证剔除中性样本（label=-1），测试保留全量（回测现金流真实）
        let trainIdx = ArrayList<Int64>()
        let valIdx = ArrayList<Int64>()
        let testIdx = ArrayList<Int64>()
        for (i in trStart..trEnd) {
            if (labels[i] >= 0) { trainIdx.add(i) }
        }
        for (i in trEnd..start) {
            if (labels[i] >= 0) { valIdx.add(i) }
        }
        for (i in start..teEnd) { testIdx.add(i) }
        // 该折分箱（只用训练段估边界）
        let trainSamples = ArrayList<Sample>()
        for (i in trainIdx) { trainSamples.add(samples[i]) }
        let edges = buildBinEdges(trainSamples)
        let allBins = binAll(samples, edges)
        // 训练 + 评估
        let zeroT = Array<Float64>(labels.size, repeat: 0.0)
        let model = trainGbdt(allBins, labels, zeroT, trainIdx, valIdx, p)
        let acc = accuracy(model, allBins, labels, testIdx)
        let au = auc(model, allBins, labels, testIdx, samples)
        let bt = backtestQuantile(model, allBins, samples, testIdx, horizon, q, 0.0005)
        accs.add(acc)
        aucs.add(au)
        totalTrades += bt.nTrades
        if (bt.nTrades > 0) {
            winRateSum += bt.winRate
            foldsWithTrades += 1
        }
        totalLogRet += bt.logRet
        foldNo += 1
        foldRows.add((foldNo, acc, au, bt.nTrades, bt.winRate))
        println("折${foldNo}: acc=${acc} auc=${au} trades=${bt.nTrades} win=${bt.winRate} 净log=${bt.logRet}（样本 ${trStart}..${teEnd}）")
        start += foldLen
    }

    // 汇总
    let k = Float64(accs.size)
    var mA = 0.0
    var mU = 0.0
    for (i in 0..accs.size) {
        mA += accs[i]
        mU += aucs[i]
    }
    mA /= k
    mU /= k
    var sA = 0.0
    var sU = 0.0
    for (i in 0..accs.size) {
        sA += (accs[i] - mA) * (accs[i] - mA)
        sU += (aucs[i] - mU) * (aucs[i] - mU)
    }
    sA = sqrt(sA / k)
    sU = sqrt(sU / k)
    let meanWin = if (foldsWithTrades > 0) { winRateSum / Float64(foldsWithTrades) } else { 0.0 }
    // B&H：测试区间总跨度首尾 K 线
    let firstK = warmup + trainLen
    let lastK = warmup + n - 1 - horizon
    let bh = ks[lastK].close / ks[firstK].close - 1.0
    return WalkForwardReport(foldNo, mA, sA, mU, sU, totalTrades, meanWin, totalLogRet,
        exp(totalLogRet) - 1.0, bh, foldRows.toArray())
}

public func printWalkForward(r: WalkForwardReport, q: Float64): Unit {
    println("\n===== walk-forward 汇总（分位阈值 q=${q}，双边费 0.1%）=====")
    println("折数: ${r.nFolds}")
    println("各折准确率: 均值 ${r.meanAcc} ± ${r.stdAcc}")
    println("各折 AUC:   均值 ${r.meanAuc} ± ${r.stdAuc}")
    println("总交易: ${r.totalTrades}，有交易折的平均胜率: ${r.meanWinRate}")
    println("累计净收益（扣费）: ${r.totalNet * 100.0}%")
    println("同期买入持有:       ${r.bhNet * 100.0}%")
    println("超额:               ${(r.totalNet - r.bhNet) * 100.0}%")
}

// ---------------- pooled（跨币种合并训练）walk-forward ----------------
// 三币样本按时间步交错拼接（同一时间步的三行相邻），按时间步切折防泄露；
// 每折训练一个 pooled 模型，测试时按币种独立评估/回测（分位阈值按币种内计算）

public func pooledWalkForward(coinSamples: Array<ArrayList<Sample>>, ksArr: Array<ArrayList<Kline>>,
    horizon: Int64, p: GbdtParams, q: Float64, warmup: Int64): Unit {
    let nCoins = coinSamples.size
    let nSteps = coinSamples[0].size
    // 交错拼接：pooled[t * nCoins + c] = 币 c 在时间步 t 的样本
    let pooled = ArrayList<Sample>()
    for (t in 0..nSteps) {
        for (c in 0..nCoins) {
            pooled.add(coinSamples[c][t])
        }
    }
    let labels = Array<Int64>(pooled.size, { i => pooled[i].label })

    let trainLen: Int64 = 8760 // 12 个月（时间步）
    let foldLen: Int64 = 2160 // 3 个月
    let valLen: Int64 = trainLen / 7

    var coinAucSum = Array<Float64>(nCoins, repeat: 0.0)
    var coinLogRet = Array<Float64>(nCoins, repeat: 0.0)
    var coinTrades = Array<Int64>(nCoins, repeat: 0)
    var coinWinSum = Array<Float64>(nCoins, repeat: 0.0)
    var coinWinFolds = Array<Int64>(nCoins, repeat: 0)
    var foldNo: Int64 = 0

    println("\n--- pooled walk-forward：${nCoins} 币 × train ${trainLen} 步（含 val ${valLen}）→ test ${foldLen} 步 ---")
    var start = trainLen
    while (start < nSteps) {
        let teEnd = if (start + foldLen < nSteps) { start + foldLen } else { nSteps }
        // 样本下标 = 时间步 × nCoins
        let trS = (start - trainLen) * nCoins
        let trE = (start - valLen) * nCoins
        let vaE = start * nCoins
        let teS = start * nCoins
        let teE = teEnd * nCoins
        let trainIdx = ArrayList<Int64>()
        let valIdx = ArrayList<Int64>()
        for (i in trS..trE) {
            if (labels[i] >= 0) { trainIdx.add(i) }
        }
        for (i in trE..vaE) {
            if (labels[i] >= 0) { valIdx.add(i) }
        }
        // 分箱 + 训练（pooled 混合样本）
        let trainSamples = ArrayList<Sample>()
        for (i in trainIdx) { trainSamples.add(pooled[i]) }
        let edges = buildBinEdges(trainSamples)
        let allBins = binAll(pooled, edges)
        let zeroT = Array<Float64>(labels.size, repeat: 0.0)
        let model = trainGbdt(allBins, labels, zeroT, trainIdx, valIdx, p)
        // 分币种评估/回测
        var line = "折${foldNo + 1}:"
        for (c in 0..nCoins) {
            let idxC = ArrayList<Int64>()
            var i = teS + c
            while (i < teE) {
                idxC.add(i)
                i += nCoins
            }
            let au = auc(model, allBins, labels, idxC, pooled)
            let bt = backtestQuantile(model, allBins, pooled, idxC, horizon, q, 0.0005)
            coinAucSum[c] += au
            coinLogRet[c] += bt.logRet
            coinTrades[c] += bt.nTrades
            if (bt.nTrades > 0) {
                coinWinSum[c] += bt.winRate
                coinWinFolds[c] += 1
            }
            line = line + "  ${COIN_NAMES[c]} auc=${au} trades=${bt.nTrades} win=${bt.winRate}"
        }
        println(line)
        foldNo += 1
        start += foldLen
    }

    // 汇总（B&H 按各币测试区间首尾）
    println("\n===== pooled 汇总（q=${q}，双边费 0.1%，${foldNo} 折）=====")
    println("币种   AUC均值    净收益(扣费)   买入持有    超额      交易数   平均胜率")
    for (c in 0..nCoins) {
        let mAuc = coinAucSum[c] / Float64(foldNo)
        let net = exp(coinLogRet[c]) - 1.0
        let ks = ksArr[c]
        let bh = ks[nSteps - 1 + warmup + horizon].close / ks[warmup + trainLen].close - 1.0
        let win = if (coinWinFolds[c] > 0) { coinWinSum[c] / Float64(coinWinFolds[c]) } else { 0.0 }
        println("${COIN_NAMES[c]}   ${mAuc}   ${net * 100.0}%  ${bh * 100.0}%  ${(net - bh) * 100.0}%  ${coinTrades[c]}   ${win}")
    }
}

// ---------------- 波动率回归 walk-forward ----------------
// 目标：log(未来 horizon 根已实现波动率)；评估：IC（pearson）+ R²
// 判定标准：IC > 0.25 视为有效信号（GARCH 类基准约 0.3）

// pearson 相关系数
func pearson(xs: Array<Float64>, ys: Array<Float64>): Float64 {
    let n = Float64(xs.size)
    var sx = 0.0
    var sy = 0.0
    var sxy = 0.0
    var sxx = 0.0
    var syy = 0.0
    for (i in 0..xs.size) {
        sx += xs[i]
        sy += ys[i]
        sxy += xs[i] * ys[i]
        sxx += xs[i] * xs[i]
        syy += ys[i] * ys[i]
    }
    let cov = sxy / n - (sx / n) * (sy / n)
    let vx = sxx / n - (sx / n) * (sx / n)
    let vy = syy / n - (sy / n) * (sy / n)
    if (vx < 1e-18 || vy < 1e-18) {
        return 0.0
    }
    return cov / (sqrt(vx) * sqrt(vy))
}

public func volWalkForward(samples: ArrayList<Sample>, ks: ArrayList<Kline>, horizon: Int64,
    p: GbdtParams, warmup: Int64): Unit {
    let n = samples.size
    let labels = Array<Int64>(n, { i => samples[i].label }) // vol 模式全 0 占位
    let targets = Array<Float64>(n, { i => samples[i].target })
    let trainLen: Int64 = 8760
    let foldLen: Int64 = 2160
    let valLen: Int64 = trainLen / 7

    var ics = ArrayList<Float64>()
    var naiveIcs = ArrayList<Float64>()
    var r2s = ArrayList<Float64>()
    var foldNo: Int64 = 0
    // 波动率目标策略逐根收益（折间拼接）
    let stratM = ArrayList<Float64>() // 模型仓位
    let stratN = ArrayList<Float64>() // naive 仓位
    let stratB = ArrayList<Float64>() // B&H
    let fee = 0.0005
    let maxLev = 2.0
    println("\n--- vol walk-forward：目标 log(RV_${horizon}h)，train ${trainLen}（含 val ${valLen}）→ test ${foldLen} ---")
    var start = trainLen
    while (start < n) {
        let teEnd = if (start + foldLen < n) { start + foldLen } else { n }
        let trainIdx = ArrayList<Int64>()
        let valIdx = ArrayList<Int64>()
        let testIdx = ArrayList<Int64>()
        for (i in start - trainLen..start - valLen) { trainIdx.add(i) }
        for (i in start - valLen..start) { valIdx.add(i) }
        for (i in start..teEnd) { testIdx.add(i) }
        let trainSamples = ArrayList<Sample>()
        for (i in trainIdx) { trainSamples.add(samples[i]) }
        let edges = buildBinEdges(trainSamples)
        let allBins = binAll(samples, edges)
        let model = trainGbdt(allBins, labels, targets, trainIdx, valIdx, p)
        // 测试：模型预测 + naive 对照（pred = log 过去24h 已实现波动率 = feats[6] 即 vol_24）
        let preds = Array<Float64>(testIdx.size, repeat: 0.0)
        let naive = Array<Float64>(testIdx.size, repeat: 0.0)
        let acts = Array<Float64>(testIdx.size, repeat: 0.0)
        var k: Int64 = 0
        for (i in testIdx) {
            preds[k] = model.predictRaw(binsAt(allBins, i))
            naive[k] = log(samples[i].feats[6] + 1e-6)
            acts[k] = targets[i]
            k += 1
        }
        let ic = pearson(preds, acts)
        let nIc = pearson(naive, acts)
        // R² = 1 - SSE/SST（对照均值预测）
        var sse = 0.0
        var mAct = 0.0
        for (i in 0..acts.size) { mAct += acts[i] }
        mAct /= Float64(acts.size)
        for (i in 0..acts.size) {
            let d = preds[i] - acts[i]
            sse += d * d
        }
        var sst = 0.0
        for (i in 0..acts.size) {
            let d = acts[i] - mAct
            sst += d * d
        }
        let r2 = if (sst > 1e-18) { 1.0 - sse / sst } else { 0.0 }
        ics.add(ic)
        naiveIcs.add(nIc)
        r2s.add(r2)
        foldNo += 1
        // ---- 波动率目标策略（折内逐根，target = 训练段平均小时波动）----
        var tvSum = 0.0
        for (i in trainIdx) { tvSum += samples[i].feats[6] }
        let tv = tvSum / Float64(trainIdx.size) / sqrt(24.0) // 目标小时波动
        var lastM = 0.0
        var lastN = 0.0
        for (i in testIdx) {
            let t = i + warmup
            if (t + 1 >= ks.size) { break }
            let hr = log(ks[t + 1].close / ks[t].close)
            let pvM = exp(model.predictRaw(binsAt(allBins, i))) / sqrt(24.0)
            let pvN = (samples[i].feats[6] + 1e-6) / sqrt(24.0)
            var posM = tv / pvM
            var posN = tv / pvN
            if (posM > maxLev) { posM = maxLev }
            if (posM < 0.0) { posM = 0.0 }
            if (posN > maxLev) { posN = maxLev }
            if (posN < 0.0) { posN = 0.0 }
            let costM = abs(posM - lastM) * fee
            let costN = abs(posN - lastN) * fee
            stratM.add(posM * hr - costM)
            stratN.add(posN * hr - costN)
            stratB.add(hr)
            lastM = posM
            lastN = posN
        }
        println("折${foldNo}: IC=${ic}（naive ${nIc}，增量 ${ic - nIc}）R²=${r2} 树=${model.trees.size}")
        start += foldLen
    }
    var mIc = 0.0
    var mR2 = 0.0
    var mN = 0.0
    for (i in 0..ics.size) {
        mIc += ics[i]
        mR2 += r2s[i]
        mN += naiveIcs[i]
    }
    mIc /= Float64(foldNo)
    mR2 /= Float64(foldNo)
    mN /= Float64(foldNo)
    var sIc = 0.0
    for (i in 0..ics.size) {
        sIc += (ics[i] - mIc) * (ics[i] - mIc)
    }
    sIc = sqrt(sIc / Float64(foldNo))
    println("\n===== vol walk-forward 汇总（${foldNo} 折）=====")
    println("模型 IC:   ${mIc} ± ${sIc}")
    println("naive IC:  ${mN}（自相关基准）")
    println("增量:      ${mIc - mN}")
    println("R²:        ${mR2}")

    // ---- 波动率目标策略三方对比（年化收益/波动/夏普，含调仓成本）----
    func annStats(rs: ArrayList<Float64>): (Float64, Float64, Float64) {
        let n = Float64(rs.size)
        var m = 0.0
        for (r in rs) { m += r }
        m /= n
        var v = 0.0
        for (r in rs) { v += (r - m) * (r - m) }
        v /= n
        let sd = sqrt(v)
        let annRet = exp(m * 8760.0) - 1.0
        let annVol = sd * sqrt(8760.0)
        let sharpe = if (sd > 1e-12) { m / sd * sqrt(8760.0) } else { 0.0 }
        return (annRet, annVol, sharpe)
    }
    let (rM, vM, sM) = annStats(stratM)
    let (rN, vN, sN) = annStats(stratN)
    let (rB, vB, sB) = annStats(stratB)
    println("\n--- 波动率目标策略（仓位=target/预测波动，上限2x，调仓费0.05%）---")
    println("策略            年化收益     年化波动    夏普")
    println("B&H             ${rB * 100.0}%  ${vB * 100.0}%  ${sB}")
    println("Naive 目标波动  ${rN * 100.0}%  ${vN * 100.0}%  ${sN}")
    println("模型 目标波动   ${rM * 100.0}%  ${vM * 100.0}%  ${sM}")
}

// ---------------- 波动率增强交易系统 walk-forward ----------------
// 每折训练双模型：方向（logistic）+ 波动（squared），四变体对比：
//   A 基线：方向 top (1-q) 做多持有 horizon
//   B 过滤：A + 预测波动 < 当期中位数（含高波动熔断）
//   C 止损：A + 止损距离 = kStop × 预测24h波动（盘中 low 触发即离场）
//   D 全家桶：B + C
public func volStratWalkForward(samplesDir: ArrayList<Sample>, samplesVol: ArrayList<Sample>,
    ks: ArrayList<Kline>, horizon: Int64, pDir: GbdtParams, pVol: GbdtParams,
    q: Float64, warmup: Int64, kStop: Float64): Unit {
    let n = samplesDir.size
    let labels = Array<Int64>(n, { i => samplesDir[i].label })
    let targets = Array<Float64>(n, { i => samplesVol[i].target })
    let trainLen: Int64 = 8760
    let foldLen: Int64 = 2160
    let valLen: Int64 = trainLen / 7
    let fee2 = 0.001 // 双边

    // 变体统计
    var tr = Array<Int64>(4, repeat: 0)
    var win = Array<Int64>(4, repeat: 0)
    var logR = Array<Float64>(4, repeat: 0.0)
    let names = ["A 基线    ", "B +过滤   ", "C +止损   ", "D 过滤+止损"]
    var foldNo: Int64 = 0

    println("\n--- vol-strategy walk-forward：双模型四变体（top ${(1.0 - q) * 100.0}%，kStop=${kStop}）---")
    var start = trainLen
    while (start < n) {
        let teEnd = if (start + foldLen < n) { start + foldLen } else { n }
        let trainIdx = ArrayList<Int64>()
        let valIdx = ArrayList<Int64>()
        let testIdx = ArrayList<Int64>()
        for (i in start - trainLen..start - valLen) {
            if (labels[i] >= 0) { trainIdx.add(i) }
        }
        for (i in start - valLen..start) {
            if (labels[i] >= 0) { valIdx.add(i) }
        }
        for (i in start..teEnd) { testIdx.add(i) }
        // 分箱
        let trainSamples = ArrayList<Sample>()
        for (i in trainIdx) { trainSamples.add(samplesDir[i]) }
        let edges = buildBinEdges(trainSamples)
        let allBins = binAll(samplesDir, edges)
        // 双模型
        let dirModel = trainGbdt(allBins, labels, targets, trainIdx, valIdx, pDir)
        let volModel = trainGbdt(allBins, labels, targets, trainIdx, valIdx, pVol)
        // 折内概率分布 → 方向阈值；预测波动分布 → 过滤中位数（口径与分位阈值一致：折内自适应）
        let ps = ArrayList<Float64>()
        let vs = ArrayList<Float64>()
        for (i in testIdx) {
            ps.add(dirModel.predictProb(binsAt(allBins, i)))
            vs.add(exp(volModel.predictRaw(binsAt(allBins, i))))
        }
        let psSort = ArrayList<Float64>()
        for (x in ps) { psSort.add(x) }
        sort(psSort, lessThan: { a, b => a < b })
        let thr = psSort[Int64(Float64(psSort.size) * q)]
        let vsSort = ArrayList<Float64>()
        for (x in vs) { vsSort.add(x) }
        sort(vsSort, lessThan: { a, b => a < b })
        let medPv = vsSort[vsSort.size / 2]
        // 四变体逐样本（冷却期防重叠持仓）
        var cooldown: Int64 = 0
        for (i in testIdx) {
            if (cooldown > 0) {
                cooldown -= 1
                continue
            }
            if (ps[i - testIdx[0]] <= thr) { continue } // 概率不过线，四变体都不入场
            let pv = vs[i - testIdx[0]]
            let t = i + warmup
            // 止损模拟：入场价 = 当根收盘，止损 = entry×(1−kStop×pv)，逐根 low 触发
            var exitRet = samplesDir[i].futureRet
            if (t + horizon < ks.size) {
                let entry = ks[t].close
                let stop = entry * (1.0 - kStop * pv)
                for (j in t + 1..=t + horizon) {
                    if (ks[j].low <= stop) {
                        exitRet = stop / entry - 1.0
                        break
                    }
                }
            }
            let rA = samplesDir[i].futureRet - fee2
            let rC = exitRet - fee2
            // A：基线
            tr[0] += 1
            logR[0] += log(1.0 + rA)
            if (rA > 0.0) { win[0] += 1 }
            // B：低波动过滤（含高波动熔断）
            if (pv < medPv) {
                tr[1] += 1
                logR[1] += log(1.0 + rA)
                if (rA > 0.0) { win[1] += 1 }
            }
            // C：止损
            tr[2] += 1
            logR[2] += log(1.0 + rC)
            if (rC > 0.0) { win[2] += 1 }
            // D：过滤 + 止损
            if (pv < medPv) {
                tr[3] += 1
                logR[3] += log(1.0 + rC)
                if (rC > 0.0) { win[3] += 1 }
            }
            cooldown = horizon
        }
        foldNo += 1
        start += foldLen
    }
    // 汇总
    println("\n===== vol-strategy 汇总（${foldNo} 折，双边费 0.1%）=====")
    println("变体          交易数   胜率       净收益")
    for (v in 0..4) {
        let wr = if (tr[v] > 0) { Float64(win[v]) / Float64(tr[v]) } else { 0.0 }
        let net = exp(logR[v]) - 1.0
        println("${names[v]}   ${tr[v]}     ${wr * 100.0}%   ${net * 100.0}%")
    }
}
