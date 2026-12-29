package sigmaCj

/*
 * features.cj — 特征工程 + 标签定义
 * 特征只依赖已验证 API：ArrayList / std.math.sqrt
 */

import std.collection.*
import std.math.*

let PI = 3.141592653589793

// 一个训练样本：分箱前的原始特征 + 标签 + 对齐信息
public struct Sample {
    public let feats: Array<Float64> // 特征向量
    public let label: Int64 // 1=上涨 0=下跌 -1=中性（vol 模式恒 0 占位）
    public let openTime: Int64 // 该根 K 线开盘时间（对齐回测）
    public let futureRet: Float64 // 未来 horizon 根收益率（回测/分层用）
    public let target: Float64 // 回归目标（vol 模式 = log 未来已实现波动率；分类模式 0）

    public init(feats: Array<Float64>, label: Int64, openTime: Int64, futureRet: Float64, target: Float64) {
        this.feats = feats
        this.label = label
        this.openTime = openTime
        this.futureRet = futureRet
        this.target = target
    }
}

public let FEATURE_NAMES = Array<String>(47, repeat: "")
let N_FEATURES = 47
let N_BASE_FEATURES = 44
public let COIN_NAMES = ["ETH", "BTC", "SOL"]

// 过去 n 根的对数收益
func logRet(closes: ArrayList<Float64>, t: Int64, n: Int64): Float64 {
    return log(closes[t] / closes[t - n])
}

// 过去 n 根收益的样本标准差（用简单收益）
func retStd(closes: ArrayList<Float64>, t: Int64, n: Int64): Float64 {
    var sum = 0.0
    var sum2 = 0.0
    for (i in t - n + 1..=t) {
        let r = closes[i] / closes[i - 1] - 1.0
        sum += r
        sum2 += r * r
    }
    let m = Float64(n)
    return sqrt(max(sum2 / m - (sum / m) * (sum / m), 0.0))
}

// RSI(14)
func rsi(closes: ArrayList<Float64>, t: Int64, n: Int64): Float64 {
    var up = 0.0
    var down = 0.0
    for (i in t - n + 1..=t) {
        let d = closes[i] - closes[i - 1]
        if (d > 0.0) {
            up += d
        } else {
            down -= d
        }
    }
    if (down < 1e-12) {
        return 100.0
    }
    let rs = (up / Float64(n)) / (down / Float64(n))
    return 100.0 - 100.0 / (1.0 + rs)
}

// 布林带 %B 和宽度（n 期）
func bollinger(closes: ArrayList<Float64>, t: Int64, n: Int64): (Float64, Float64) {
    var m = 0.0
    for (i in t - n + 1..=t) {
        m += closes[i]
    }
    m /= Float64(n)
    var v = 0.0
    for (i in t - n + 1..=t) {
        let d = closes[i] - m
        v += d * d
    }
    let sd = sqrt(v / Float64(n))
    let width = (2.0 * sd) / m // 相对宽度
    let pos = (closes[t] - (m - 2.0 * sd)) / (4.0 * sd) // %B
    return (pos, width)
}

// 简化 ATR(n)：平均真实波幅 / 收盘（相对值）
func atrRatio(k: ArrayList<Kline>, t: Int64, n: Int64): Float64 {
    var s = 0.0
    for (i in t - n + 1..=t) {
        s += k[i].high - k[i].low
    }
    return (s / Float64(n)) / k[t].close
}

// 构建数据集：标签模式二选一
//  - "fixed"：label = 未来 horizon 根收益超中性带 band（|ret|<=band → -1）
//  - "tb"（triple-barrier）：入场后 horizon 根内，先触碰 ±kBar·σ 上/下界（盘中 high/low 判定，
//    σ=过去24根收益std）→ 1/0；到时未触碰 → -1（天然中性带，band 参数忽略）
// futureRet 始终按固定 horizon 计算（回测现金流不变）
// coinId: 币种 one-hot 编码（0=ETH 1=BTC 2=SOL），pooled 训练用
// funding: 该币永续资金费率（8h 结算），asof 对齐到每根 K 线（无前视）
// 前 WARMUP 根和最后 horizon 根不产出样本；btc 与 ks 按下标逐根对齐
public func buildDataset(ks: ArrayList<Kline>, btc: ArrayList<Kline>, funding: ArrayList<Funding>,
    horizon: Int64, band: Float64, coinId: Int64, labelMode: String,
    includeTail!: Bool = false): ArrayList<Sample> {
    let n = ks.size
    let closes = ArrayList<Float64>()
    for (k in ks) {
        closes.add(k.close)
    }
    // asof 对齐：fIdx[t] = fundingTime <= ks[t].openTime 的最近一条下标（双指针，均升序）
    let fIdx = Array<Int64>(n, repeat: -1)
    var fp: Int64 = 0
    for (t in 0..n) {
        while (fp < funding.size && funding[fp].time <= ks[t].openTime) {
            fIdx[t] = fp
            fp += 1
        }
    }
    let btcCloses = ArrayList<Float64>()
    for (k in btc) {
        btcCloses.add(k.close)
    }
    let out = ArrayList<Sample>()
    let warmup = 48 // 最长回看窗口（vol_chg 需要 48 根）
    if (n < warmup + horizon + 2) {
        return out
    }
    // includeTail=true 时产出到最后一根（推理用；无未来数据的样本 target=-100/label=-1 占位）
    let tEnd = if (includeTail) { n } else { n - horizon }
    for (t in warmup..tEnd) {
        let k = ks[t]
        let (_, bbPos) = bollinger(closes, t, 20)
        let (_, bbWidth) = bollinger(closes, t, 20)

        // 过去 24 根高低点区间位置
        var hi = -1e18
        var lo = 1e18
        var volAvg = 0.0
        for (i in t - 23..=t) {
            if (ks[i].high > hi) { hi = ks[i].high }
            if (ks[i].low < lo) { lo = ks[i].low }
            volAvg += ks[i].volume
        }
        volAvg /= 24.0
        let rangePos = if (hi - lo < 1e-12) { 0.5 } else { (k.close - lo) / (hi - lo) }

        // K 线形态（当根，相对值）
        let rng = max(k.high - k.low, 1e-12)
        let body = abs(k.close - k.open) / rng
        let upper = (k.high - max(k.close, k.open)) / rng
        let lower = (min(k.close, k.open) - k.low) / rng

        // 时间特征（UTC 小时 / 星期，sin-cos 编码）
        let hour = Float64((k.openTime / 3600000) % 24)
        let dow = Float64((k.openTime / 86400000 + 4) % 7)
        let hourSin = sin(hour / 24.0 * 2.0 * PI)
        let hourCos = cos(hour / 24.0 * 2.0 * PI)
        let dowSin = sin(dow / 7.0 * 2.0 * PI)
        let dowCos = cos(dow / 7.0 * 2.0 * PI)

        let feats = Array<Float64>(N_FEATURES, repeat: 0.0)
        feats[N_BASE_FEATURES + coinId] = 1.0 // 币种 one-hot
        var j = 0
        feats[j] = logRet(closes, t, 1); j += 1
        feats[j] = logRet(closes, t, 3); j += 1
        feats[j] = logRet(closes, t, 6); j += 1
        feats[j] = logRet(closes, t, 12); j += 1
        feats[j] = logRet(closes, t, 24); j += 1
        feats[j] = retStd(closes, t, 12); j += 1
        feats[j] = retStd(closes, t, 24); j += 1
        feats[j] = rsi(closes, t, 14); j += 1
        feats[j] = bbPos; j += 1
        feats[j] = bbWidth; j += 1
        feats[j] = atrRatio(ks, t, 14); j += 1
        feats[j] = k.volume / max(volAvg, 1e-12); j += 1
        feats[j] = rangePos; j += 1
        feats[j] = body; j += 1
        feats[j] = upper; j += 1
        feats[j] = lower; j += 1
        feats[j] = hourSin; j += 1
        feats[j] = hourCos; j += 1
        feats[j] = dowSin; j += 1
        feats[j] = dowCos; j += 1
        feats[j] = hour / 24.0; j += 1
        feats[j] = dow / 7.0; j += 1
        // 价格相对 24 根前的均线偏离
        var ma24 = 0.0
        for (i in t - 23..=t) { ma24 += closes[i] }
        ma24 /= 24.0
        feats[j] = k.close / ma24 - 1.0; j += 1
        // 成交量 24 根变化率
        var volOld = 0.0
        for (i in t - 47..=t - 24) { volOld += ks[i].volume }
        volOld /= 24.0
        feats[j] = volAvg / max(volOld, 1e-12) - 1.0; j += 1
        // 收益偏度代理：上影-下影差
        feats[j] = upper - lower; j += 1
        // 振幅
        feats[j] = rng / k.close; j += 1
        // ---- Taker 买卖比（订单流代理：>0.5 多头主动进攻占优）----
        feats[j] = k.takerBuy / max(k.volume, 1e-12); j += 1   // 当根比率
        var takerMa6 = 0.0
        for (i in t - 5..=t) { takerMa6 += ks[i].takerBuy / max(ks[i].volume, 1e-12) }
        takerMa6 /= 6.0
        feats[j] = takerMa6; j += 1                              // 6 根平滑
        var takerMa24 = 0.0
        for (i in t - 23..=t) { takerMa24 += ks[i].takerBuy / max(ks[i].volume, 1e-12) }
        takerMa24 /= 24.0
        feats[j] = takerMa6 - takerMa24; j += 1                  // 短期偏离长期
        // ---- 资金费率（衍生品独立信息，8h 结算 asof 对齐）----
        let fi = fIdx[t]
        if (fi >= 0) {
            feats[j] = funding[fi].rate; j += 1                     // 当前生效费率
            var frSum = 0.0
            let lo = if (fi - 2 > 0) { fi - 2 } else { 0 }          // 过去 24h（3 期）累计
            for (q in lo..=fi) { frSum += funding[q].rate }
            feats[j] = frSum; j += 1
            var frMean = 0.0                                        // 30 天（90 期）均值偏离
            let lo2 = if (fi - 89 > 0) { fi - 89 } else { 0 }
            for (q in lo2..=fi) { frMean += funding[q].rate }
            frMean /= Float64(fi - lo2 + 1)
            feats[j] = funding[fi].rate - frMean; j += 1
        } else {
            feats[j] = 0.0; j += 1
            feats[j] = 0.0; j += 1
            feats[j] = 0.0; j += 1
        }
        // ---- BTC 联动特征（对齐下标，防泄露：全部只用 t 及之前的数据）----
        feats[j] = logRet(btcCloses, t, 1); j += 1    // btc_ret_1
        feats[j] = logRet(btcCloses, t, 3); j += 1    // btc_ret_3
        feats[j] = logRet(btcCloses, t, 6); j += 1    // btc_ret_6
        feats[j] = logRet(btcCloses, t, 12); j += 1   // btc_ret_12
        feats[j] = logRet(btcCloses, t, 24); j += 1   // btc_ret_24
        feats[j] = feats[0] - logRet(btcCloses, t, 1); j += 1  // rel_ret_1: eth-btc
        feats[j] = feats[3] - logRet(btcCloses, t, 6); j += 1  // rel_ret_6
        feats[j] = feats[4] - logRet(btcCloses, t, 24); j += 1 // rel_ret_24
        var btcVolAvg = 0.0
        for (i in t - 23..=t) { btcVolAvg += btc[i].volume }
        btcVolAvg /= 24.0
        feats[j] = btc[t].volume / max(btcVolAvg, 1e-12); j += 1 // btc 量比
        feats[j] = retStd(btcCloses, t, 24); j += 1   // btc 波动率

        let hasFuture = t + horizon < n
        var futureRet = if (hasFuture) { closes[t + horizon] / closes[t] - 1.0 } else { 0.0 }
        var lab: Int64 = 0
        var target: Float64 = 0.0
        if (!hasFuture) {
            lab = -1
            target = -100.0 // 占位标记：推理专用样本，不可训练
        }
        if (!hasFuture) {
            // 推理专用尾部样本：保持占位（lab=-1/target=-100）
            ()
        } else if (labelMode == "vol") {
            // 波动率回归：目标 = log(未来 horizon 根已实现波动率 + ε)
            var m = 0.0
            var m2 = 0.0
            for (q in t + 1..=t + horizon) {
                let r = log(closes[q] / closes[q - 1])
                m += r
                m2 += r * r
            }
            m /= Float64(horizon)
            m2 /= Float64(horizon)
            let rv = sqrt(max(m2 - m * m, 0.0))
            target = log(rv + 1e-6)
            lab = 0 // 占位，全量参与训练
        } else if (labelMode == "tb") {
            // triple-barrier：±kBar·σ 上下界，盘中 high/low 判触碰，同根双触保守取下界
            let sigma = retStd(closes, t, 24)
            let ub = closes[t] * (1.0 + 1.5 * sigma)
            let lb = closes[t] * (1.0 - 1.5 * sigma)
            lab = -1
            for (q in t + 1..=t + horizon) {
                if (ks[q].low <= lb) { lab = 0; break }
                if (ks[q].high >= ub) { lab = 1; break }
            }
        } else {
            lab = if (futureRet > band) {
                1
            } else if (futureRet < -band) {
                0
            } else {
                -1 // 中性带：涨跌不明的模糊样本
            }
        }
        out.add(Sample(feats, lab, k.openTime, futureRet, target))
    }
    return out
}

// 初始化特征名（供特征重要性输出）
public func initFeatureNames(): Unit {
    let names = [
        "ret_1", "ret_3", "ret_6", "ret_12", "ret_24",
        "vol_12", "vol_24", "rsi_14", "bb_pos", "bb_width",
        "atr_14", "vol_ratio", "range_pos", "body", "upper_shadow",
        "lower_shadow", "hour_sin", "hour_cos", "dow_sin", "dow_cos",
        "hour", "dow", "ma24_dev", "vol_chg", "shadow_diff",
        "amplitude",
        "taker_ratio", "taker_ma6", "taker_dev24",
        "fr_cur", "fr_sum24", "fr_dev30d",
        "btc_ret_1", "btc_ret_3", "btc_ret_6", "btc_ret_12", "btc_ret_24",
        "rel_ret_1", "rel_ret_6", "rel_ret_24", "btc_vol_ratio", "btc_vol_24",
        "is_eth", "is_btc", "is_sol",
        "pad45", "pad46"
    ]
    for (i in 0..N_FEATURES) {
        FEATURE_NAMES[i] = names[i]
    }
}
