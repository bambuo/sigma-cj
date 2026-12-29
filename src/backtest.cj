package sigmaCj

/*
 * backtest.cj — 简单策略回测（扣手续费）
 * 规则：预测概率 > 阈值 → 以当根收盘入场，持有 horizon 根后以收盘离场
 * 成本：taker 双边 0.05% × 2 = 0.1%
 */

import std.collection.*
import std.math.*
import std.sort.*

public struct BacktestResult {
    public let nTrades: Int64
    public let winRate: Float64
    public let netReturn: Float64 // 策略累计净收益（对数收益累加后还原）
    public let avgHoldBars: Float64
    public let logRet: Float64 // 对数净收益（walk-forward 折间直接累加）

    public init(nTrades: Int64, winRate: Float64, netReturn: Float64, avgHoldBars: Float64, logRet: Float64) {
        this.nTrades = nTrades
        this.winRate = winRate
        this.netReturn = netReturn
        this.avgHoldBars = avgHoldBars
        this.logRet = logRet
    }
}

public func backtest(model: GbdtModel, allBins: Array<Array<Int64>>, samples: ArrayList<Sample>,
    idx: ArrayList<Int64>, horizon: Int64, threshold: Float64, feePerSide: Float64): BacktestResult {
    var logRet = 0.0
    var trades: Int64 = 0
    var wins: Int64 = 0
    var holdBars: Int64 = 0

    // idx 升序；逐根扫描，上一笔平仓前不开新仓
    var cooldown: Int64 = 0
    for (i in idx) {
        if (cooldown > 0) {
            cooldown -= 1
            continue
        }
        let p = model.predictProb(binsAt(allBins, i))
        if (p > threshold) {
            let r = log(1.0 + samples[i].futureRet) - 2.0 * feePerSide
            logRet += r
            trades += 1
            holdBars += horizon
            if (r > 0.0) { wins += 1 }
            cooldown = horizon
        }
    }

    let netReturn = exp(logRet) - 1.0
    let winRate = if (trades > 0) { Float64(wins) / Float64(trades) } else { 0.0 }
    let avgHold = if (trades > 0) { Float64(holdBars) / Float64(trades) } else { 0.0 }
    return BacktestResult(trades, winRate, netReturn, avgHold, logRet)
}

// 分位数阈值版：先算折内全部概率，只交易概率 top (1-q) 的样本
// 解决 walk-forward 中概率校准漂移问题（绝对阈值在不同折的触发频率失控）
public func backtestQuantile(model: GbdtModel, allBins: Array<Array<Int64>>, samples: ArrayList<Sample>,
    idx: ArrayList<Int64>, horizon: Int64, q: Float64, feePerSide: Float64): BacktestResult {
    let n = idx.size
    let probs = ArrayList<Float64>()
    for (i in idx) {
        probs.add(model.predictProb(binsAt(allBins, i)))
    }
    let sorted = ArrayList<Float64>()
    for (p in probs) { sorted.add(p) }
    sort(sorted, lessThan: { a, b => a < b })
    // 阈值 = q 分位数（如 q=0.90 → 只交易概率最高的 10%）
    let pos = Int64(Float64(n) * q)
    let thr = sorted[pos]
    return backtest(model, allBins, samples, idx, horizon, thr, feePerSide)
}

public func printBacktest(r: BacktestResult, bh: Float64, threshold: Float64): Unit {
    println("\n--- 回测（做多策略，概率阈值 ${threshold}，双边费 0.1%）---")
    println("交易次数: ${r.nTrades}")
    println("胜率:     ${r.winRate * 100.0}%")
    println("策略净收益: ${r.netReturn * 100.0}%")
    println("买入持有:   ${bh * 100.0}%")
    println("超额收益:   ${(r.netReturn - bh) * 100.0}%")
    println("平均持仓: ${r.avgHoldBars} 根 K 线")
}
