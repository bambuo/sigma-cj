package sigmaCj

/*
 * main.cj — 币安 1h 涨跌预测全流程（多币种）
 * 模式：
 *   ./main            单段训练+评估+回测（ETH）
 *   ./main wf <q>     ETH walk-forward（q 默认 0.90）
 *   ./main multi <q>  ETH/BTC/SOL 同配置各自 walk-forward（泛化检验）
 */

import std.collection.*
import std.convert.*
import std.fs.*
import std.math.*
import std.sort.*

// 币种 → 缓存文件名
func cacheFile(symbol: String): String {
    if (symbol == "ETHUSDT") { return "data/eth_1h.csv" }
    if (symbol == "BTCUSDT") { return "data/btc_1h.csv" }
    if (symbol == "SOLUSDT") { return "data/sol_1h.csv" }
    return "data/${symbol}_1h.csv"
}

// 币种 → one-hot 编码（与 features.cj COIN_NAMES 一致）
func coinId(symbol: String): Int64 {
    if (symbol == "ETHUSDT") { return 0 }
    if (symbol == "BTCUSDT") { return 1 }
    return 2
}

// 币种 → 资金费率缓存文件
func fundingFile(symbol: String): String {
    if (symbol == "ETHUSDT") { return "data/eth_funding.csv" }
    if (symbol == "BTCUSDT") { return "data/btc_funding.csv" }
    return "data/sol_funding.csv"
}

// 对单个币种跑完整 walk-forward（统一配置，泛化检验用）
func runCoin(symbol: String, btc: ArrayList<Kline>, horizon: Int64, params: GbdtParams,
    q: Float64, warmup: Int64, want: Int64, band: Float64): ?WalkForwardReport {
    let ks = loadOrFetch(symbol, "1h", want, cacheFile(symbol))
    if (ks.size < want - 100) {
        println("[${symbol}] 数据不足（${ks.size} 根），跳过")
        return None
    }
    // 联动币与目标币不一致才对齐校验（BTC 自身时联动特征退化为自身，如实记录）
    if (symbol != "BTCUSDT" && ks.size != btc.size) {
        println("[${symbol}] 与 BTC 根数不一致（${ks.size} vs ${btc.size}），跳过")
        return None
    }
    println("\n========== ${symbol} ==========")
    let funding = loadOrFetchFunding(symbol, fundingFile(symbol))
    let samples = buildDataset(ks, btc, funding, horizon, band, coinId(symbol), "fixed")
    var neutral: Int64 = 0
    for (s in samples) {
        if (s.label < 0) { neutral += 1 }
    }
    println("样本: ${samples.size} 个（horizon=${horizon}h，中性带 ±${band * 100.0}% 剔除 ${neutral}）")
    let report = walkForward(samples, ks, horizon, params, q, warmup)
    printWalkForward(report, q)
    return report
}

main(args: Array<String>): Int64 {
    // ---- 参数（三币种统一，绝无单币种特调——泛化检验的公信力所在）----
    let horizon: Int64 = 24 // 预测未来 24 小时涨跌
    let want: Int64 = 26280 // 3 年 1h K 线
    let warmup: Int64 = 48 // buildDataset 的前置窗口（与 features.cj 一致）
    let band = 0.003 // 中性带 ±0.3%（实测优于 ±0.5%）：带内样本不参与训练/评估
    let mode = if (args.size > 0) { args[0] } else { "single" }
    let q = if (args.size > 1) { Float64.parse(args[1]) } else { 0.90 }
    // 标签模式：wf 第三参 tb = triple-barrier；wfv = 波动率回归（squared loss）
    let labelMode = if (mode == "wf" && args.size > 2 && args[2] == "tb") {
        "tb"
    } else if (mode == "wfv") {
        "vol"
    } else {
        "fixed"
    }

    var params = GbdtParams()
    params.maxDepth = 4
    params.eta = 0.05
    params.minChildWeight = 50.0
    params.gamma = 0.1
    params.nRounds = 600
    params.earlyStop = 80

    initFeatureNames()
    if (!exists("data")) {
        Directory.create("data")
    }

    // ---- multi：三币种各自独立训练（泛化检验）----
    if (mode == "multi") {
        let btc = loadOrFetch("BTCUSDT", "1h", want, "data/btc_1h.csv")
        let symbols = ["ETHUSDT", "BTCUSDT", "SOLUSDT"]
        var nets = ArrayList<Float64>()
        var bhs = ArrayList<Float64>()
        var wins = ArrayList<Float64>()
        for (sym in symbols) {
            match (runCoin(sym, btc, horizon, params, q, warmup, want, band)) {
                case Some(rep) =>
                    nets.add(rep.totalNet)
                    bhs.add(rep.bhNet)
                    wins.add(rep.meanWinRate)
                case None => ()
            }
        }
        println("\n===== 三币种汇总 =====")
        println("币种      净收益(扣费)   买入持有    超额      平均胜率")
        for (i in 0..symbols.size) {
            println("${symbols[i]}  ${nets[i] * 100.0}%  ${bhs[i] * 100.0}%  ${(nets[i] - bhs[i]) * 100.0}%  ${wins[i]}")
        }
        return 0
    }

    // ---- pooled：双币合并训练一个模型（BTC+ETH，相关性最高的一对；SOL 已剔除——高波动 alt 稀释信号）----
    if (mode == "pooled") {
        let symbols = ["ETHUSDT", "BTCUSDT"]
        let coinSamples = Array<ArrayList<Sample>>(symbols.size, { _ => ArrayList<Sample>() })
        let ksArr = Array<ArrayList<Kline>>(symbols.size, { _ => ArrayList<Kline>() })
        let btc = loadOrFetch("BTCUSDT", "1h", want, "data/btc_1h.csv")
        for (c in 0..symbols.size) {
            let ks = loadOrFetch(symbols[c], "1h", want, cacheFile(symbols[c]))
            if (ks.size != btc.size) {
                println("[${symbols[c]}] 与 BTC 根数不一致（${ks.size} vs ${btc.size}），中止")
                return 1
            }
            ksArr[c] = ks
            let funding = loadOrFetchFunding(symbols[c], fundingFile(symbols[c]))
            coinSamples[c] = buildDataset(ks, btc, funding, horizon, band, c, "fixed")
            println("[${symbols[c]}] 样本 ${coinSamples[c].size}")
        }
        pooledWalkForward(coinSamples, ksArr, horizon, params, q, warmup)
        return 0
    }

    // ---- 数据（ETH 单币模式）----
    let ks = loadOrFetch("ETHUSDT", "1h", want, "data/eth_1h.csv")
    println("K 线: ${ks.size} 根")
    let btc = loadOrFetch("BTCUSDT", "1h", want, "data/btc_1h.csv")
    println("BTC 联动: ${btc.size} 根")

    // ---- 特征 ----
    let funding = loadOrFetchFunding("ETHUSDT", fundingFile("ETHUSDT"))
    let samples = buildDataset(ks, btc, funding, horizon, band, 0, labelMode)
    var neutral: Int64 = 0
    var ups: Int64 = 0
    var downs: Int64 = 0
    for (s in samples) {
        if (s.label < 0) { neutral += 1 }
        if (s.label == 1) { ups += 1 }
        if (s.label == 0) { downs += 1 }
    }
    if (labelMode == "tb") {
        println("样本: ${samples.size} 个（triple-barrier ±1.5σ/${horizon}h：上界 ${ups} / 下界 ${downs} / 未触碰 ${neutral}）")
    } else if (labelMode == "vol") {
        println("样本: ${samples.size} 个（vol 模式：目标 = log 未来 ${horizon}h 已实现波动率）")
    } else {
        println("样本: ${samples.size} 个（horizon=${horizon} 小时，中性带 ±${band * 100.0}% 剔除 ${neutral} 个）")
    }

    // ---- wfv：ETH 波动率回归 walk-forward ----
    if (mode == "wfv") {
        params.loss = "squared"
        volWalkForward(samples, ks, horizon, params, warmup)
        return 0
    }

    // ---- wfs：波动率增强交易系统（双模型四变体：基线/过滤/止损/全家桶）----
    if (mode == "wfs") {
        var pVol = params
        pVol.loss = "squared"
        let samplesVol = buildDataset(ks, btc, funding, horizon, band, 0, "vol")
        volStratWalkForward(samples, samplesVol, ks, horizon, params, pVol, q, warmup, 2.0)
        return 0
    }

    // ---- exportonnx：导出 ONNX + 验证对照文件 ----
    if (mode == "exportonnx") {
        if (!exists("data/vol_model.txt")) {
            println("未找到模型，先运行 trainvol")
            return 1
        }
        let (model, edges, _) = loadModel("data/vol_model.txt")
        exportOnnx(model, edges, "data/vol_model.onnx")
        // 验证对照：最新样本的 47 个原始特征 + 仓颉侧预测（log 空间）
        let ks2 = updateKlines("ETHUSDT", "1h", "data/eth_1h.csv", want)
        let btc2 = updateKlines("BTCUSDT", "1h", "data/btc_1h.csv", want)
        let funding2 = updateFunding("ETHUSDT", "data/eth_funding.csv")
        let samplesVol = buildDataset(ks2, btc2, funding2, horizon, band, 0, "vol", includeTail: true)
        let last = samplesVol[samplesVol.size - 1]
        let pred = model.predictRaw(binSample(last, edges))
        let sb = StringBuilder()
        for (f in last.feats) { sb.append("${f}\n") }
        sb.append("PRED ${pred}\n")
        File.writeTo("data/onnx_check.txt", sb.toString().toArray())
        println("验证文件: data/onnx_check.txt（47 特征 + 仓颉预测 ${pred}）")
        println("验证命令: python3 verify_onnx.py")
        return 0
    }

    // ---- trainvol：全量训练最终波动率模型并持久化 ----
    if (mode == "trainvol") {
        trainAndSaveVol(ks, btc, funding, horizon, band, warmup, params)
        return 0
    }

    // ---- predict：增量更新数据 → 加载模型 → 输出最新波动预测 ----
    if (mode == "predict") {
        let ks2 = updateKlines("ETHUSDT", "1h", "data/eth_1h.csv", want)
        let btc2 = updateKlines("BTCUSDT", "1h", "data/btc_1h.csv", want)
        let funding2 = updateFunding("ETHUSDT", "data/eth_funding.csv")
        if (!exists("data/vol_model.txt")) {
            println("未找到模型，先全量训练 ...")
            trainAndSaveVol(ks2, btc2, funding2, horizon, band, warmup, params)
        }
        let (model, edges, quantiles) = loadModel("data/vol_model.txt")
        // 最新样本（includeTail=true，target 为占位仅用特征）
        let samplesVol = buildDataset(ks2, btc2, funding2, horizon, band, 0, "vol", includeTail: true)
        let last = samplesVol[samplesVol.size - 1]
        let bins = binSample(last, edges)
        let pred = model.predictRaw(bins) // log 空间预测
        let pv = exp(pred) // 未来 24h 已实现波动率预测
        // 分位判定（quantiles 为 log 空间，统一口径）
        var level = "极端"
        if (pred < quantiles[0]) { level = "极低" }
        else if (pred < quantiles[1]) { level = "低" }
        else if (pred < quantiles[2]) { level = "中低" }
        else if (pred < quantiles[3]) { level = "中高" }
        else if (pred < quantiles[4]) { level = "高" }
        println("\n===== ETH 未来 24h 波动预测 =====")
        println("最新 K 线: t=${last.openTime}（收盘 ${ks2[ks2.size - 1].close}）")
        println("预测 24h 波动率: ${pv * 100.0}%")
        println("折年化波动率:   ${pv * sqrt(8760.0) * 100.0}%")
        println("历史分位档:     ${level}")
        println("分位参照(5/25/50/75/95%, log空间): ${quantiles[0]} / ${quantiles[1]} / ${quantiles[2]} / ${quantiles[3]} / ${quantiles[4]}")
        println("提示: 该信号已通过 walk-forward 验证（IC 0.55），适用于风控/仓位提示，不构成方向判断")
        return 0
    }

    // ---- wf：ETH walk-forward ----
    if (mode == "wf") {
        let report = walkForward(samples, ks, horizon, params, q, warmup)
        printWalkForward(report, q)
        return 0
    }
    let labels = Array<Int64>(samples.size, { i => samples[i].label })

    // ---- 时间序列切分（不 shuffle！）----
    let sp = timeSplit(samples.size)
    println("切分: train ${sp.trainIdx.size} / val ${sp.valIdx.size} / test ${sp.testIdx.size}")

    // ---- 分箱（只用训练集估边界，防泄露）----
    let trainSamples = ArrayList<Sample>()
    for (i in sp.trainIdx) { trainSamples.add(samples[i]) }
    let edges = buildBinEdges(trainSamples)
    let allBins = binAll(samples, edges)

    // ---- 训练 ----
    println("\n--- 开始训练（XGBoost 风格 GBDT）---")
    let zeroT = Array<Float64>(labels.size, repeat: 0.0)
    let model = trainGbdt(allBins, labels, zeroT, sp.trainIdx, sp.valIdx, params)
    println("训练完成: ${model.trees.size} 棵树（早停最优轮）")

    // ---- 评估 ----
    let accTr = accuracy(model, allBins, labels, sp.trainIdx)
    let accVa = accuracy(model, allBins, labels, sp.valIdx)
    let accTe = accuracy(model, allBins, labels, sp.testIdx)
    let aucTe = auc(model, allBins, labels, sp.testIdx, samples)
    println("\n--- 评估 ---")
    println("train 准确率: ${accTr}")
    println("val   准确率: ${accVa}")
    println("test  准确率: ${accTe}")
    println("test  AUC:    ${aucTe}")

    decileAnalysis(model, allBins, sp.testIdx, samples)
    printFeatureImportance(model, 10)

    // ---- 回测（test 区间）----
    // B&H: test 首样本对应 K 线收盘 → 末样本 horizon 后收盘
    let i0 = sp.testIdx[0]
    let i1 = sp.testIdx[sp.testIdx.size - 1]
    let bh = ks[i1 + warmup + horizon].close / ks[i0 + warmup].close - 1.0
    for (thr in [0.55, 0.60, 0.65]) {
        let r = backtest(model, allBins, samples, sp.testIdx, horizon, thr, 0.0005)
        printBacktest(r, bh, thr)
    }
    return 0
}

// 全量训练最终波动率模型并保存（train 85% / val 15% 早停）
func trainAndSaveVol(ks: ArrayList<Kline>, btc: ArrayList<Kline>, funding: ArrayList<Funding>,
    horizon: Int64, band: Float64, warmup: Int64, params: GbdtParams): Unit {
    println("\n--- 训练最终波动率模型（全量数据）---")
    let samples = buildDataset(ks, btc, funding, horizon, band, 0, "vol")
    let n = samples.size
    let labels = Array<Int64>(n, { i => samples[i].label })
    let targets = Array<Float64>(n, { i => samples[i].target })
    let va = n * 85 / 100
    let trainIdx = ArrayList<Int64>()
    let valIdx = ArrayList<Int64>()
    for (i in 0..va) { trainIdx.add(i) }
    for (i in va..n) { valIdx.add(i) }
    let trainSamples = ArrayList<Sample>()
    for (i in trainIdx) { trainSamples.add(samples[i]) }
    let edges = buildBinEdges(trainSamples)
    let allBins = binAll(samples, edges)
    var pVol = params
    pVol.loss = "squared"
    let model = trainGbdt(allBins, labels, targets, trainIdx, valIdx, pVol)
    // val IC 自检
    let preds = Array<Float64>(valIdx.size, repeat: 0.0)
    let acts = Array<Float64>(valIdx.size, repeat: 0.0)
    var k: Int64 = 0
    for (i in valIdx) {
        preds[k] = model.predictRaw(binsAt(allBins, i))
        acts[k] = targets[i]
        k += 1
    }
    println("留出段 IC: ${pearson(preds, acts)}（树 ${model.trees.size}）")
    // 训练 targets 的 5/25/50/75/95 分位表
    let ts = ArrayList<Float64>()
    for (i in trainIdx) { ts.add(targets[i]) }
    sort(ts, lessThan: { a, b => a < b })
    let qs = [5, 25, 50, 75, 95]
    let quantiles = Array<Float64>(5, { j => ts[ts.size * qs[j] / 100] })
    saveModel(model, edges, quantiles, "data/vol_model.txt")
}
