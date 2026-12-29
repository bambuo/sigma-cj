package sigmaCj

/*
 * data.cj — 币安 K 线数据：curl 子进程拉取（规避 stdx TLS 间歇性 abort）+ CSV 本地缓存
 */

import std.collection.*
import std.convert.*
import std.fs.*
import std.process.*
import std.sort.*
import std.time.*
import stdx.encoding.json.*

public struct Kline {
    public let openTime: Int64 // 毫秒时间戳
    public let open: Float64
    public let high: Float64
    public let low: Float64
    public let close: Float64
    public let volume: Float64
    public let takerBuy: Float64 // 主动买入量（takerBuyBaseAssetVolume，第 9 列）

    public init(openTime: Int64, open: Float64, high: Float64, low: Float64, close: Float64,
        volume: Float64, takerBuy: Float64) {
        this.openTime = openTime
        this.open = open
        this.high = high
        this.low = low
        this.close = close
        this.volume = volume
        this.takerBuy = takerBuy
    }
}

// 单行摘要，用于日志打印
public func klineBrief(k: Kline): String {
    return "t=${k.openTime} o=${k.open} c=${k.close} v=${k.volume} tb=${k.takerBuy}"
}

// 通过系统 curl 拉取 URL，返回 body 字符串（失败抛异常）
func httpGet(url: String): String {
    let (code, out, err) = executeWithOutput("curl", ["-sS", "--max-time", "30", url])
    if (code != 0) {
        throw Exception("curl 失败(code=${code}): ${String.fromUtf8(err)}")
    }
    return String.fromUtf8(out)
}

// 解析一行 kline JSON: [openTime, open, high, low, close, volume, closeTime,
//                       quoteVolume, trades, takerBuyBase, ...]
func parseKline(row: JsonArray): Kline {
    let openTime = row.get(0).getOrThrow().asInt().getValue()
    let open = Float64.parse(row.get(1).getOrThrow().asString().getValue())
    let high = Float64.parse(row.get(2).getOrThrow().asString().getValue())
    let low = Float64.parse(row.get(3).getOrThrow().asString().getValue())
    let close = Float64.parse(row.get(4).getOrThrow().asString().getValue())
    let volume = Float64.parse(row.get(5).getOrThrow().asString().getValue())
    let takerBuy = Float64.parse(row.get(9).getOrThrow().asString().getValue())
    return Kline(openTime, open, high, low, close, volume, takerBuy)
}

// 分页拉取：从最新一根往回翻页，直到凑满 want 根（API 返回时间升序，直接拼接）
public func fetchKlines(symbol: String, interval: String, want: Int64): ArrayList<Kline> {
    let out = ArrayList<Kline>()
    var endTime: Int64 = 0 // 0 表示从最新开始
    while (out.size < want) {
        let remaining = want - out.size
        let limit = if (remaining < 1000) { remaining } else { 1000 }
        var url = "https://api.binance.com/api/v3/klines?symbol=${symbol}&interval=${interval}&limit=${limit}"
        if (endTime > 0) {
            url = url + "&endTime=${endTime}"
        }
        let body = httpGet(url)
        let arr = JsonValue.fromStr(body).asArray()
        if (arr.size() == 0) {
            break
        }
        for (i in 0..arr.size()) {
            out.add(parseKline(arr.get(i).getOrThrow().asArray()))
        }
        // 下一页的 endTime = 本页最早一根的 openTime - 1
        endTime = parseKline(arr.get(0).getOrThrow().asArray()).openTime - 1
        sleep(Duration.millisecond * 300) // 控制请求频率
    }
    // 翻页是「新页→老页」拼接，块间乱序；按时间戳统一排序保证升序
    sort(out, lessThan: { a, b => a.openTime < b.openTime })
    return out
}

// CSV 读写：openTime,open,high,low,close,volume,takerBuy（旧 6 列缓存自动判废重拉）
public func saveCsv(klines: ArrayList<Kline>, path: String): Unit {
    let sb = StringBuilder()
    for (k in klines) {
        sb.append("${k.openTime},${k.open},${k.high},${k.low},${k.close},${k.volume},${k.takerBuy}\n")
    }
    File.writeTo(path, sb.toString().toArray())
}

public func loadCsv(path: String): ?ArrayList<Kline> {
    if (!exists(path)) {
        return None
    }
    let text = String.fromUtf8(File.readFrom(path))
    let lines = text.split("\n")
    let out = ArrayList<Kline>()
    for (line in lines) {
        if (line.size == 0) {
            continue
        }
        let cols = line.split(",")
        if (cols.size < 7) { // 旧 6 列格式（无 takerBuy）整体判废
            return None
        }
        out.add(Kline(
            Int64.parse(cols[0]),
            Float64.parse(cols[1]),
            Float64.parse(cols[2]),
            Float64.parse(cols[3]),
            Float64.parse(cols[4]),
            Float64.parse(cols[5]),
            Float64.parse(cols[6])
        ))
    }
    return out
}

// 缓存优先：本地有就直接读，没有则拉取并落盘
public func loadOrFetch(symbol: String, interval: String, want: Int64, cachePath: String): ArrayList<Kline> {
    match (loadCsv(cachePath)) {
        case Some(ks) =>
            if (ks.size >= want) {
                println("缓存命中: ${cachePath} (${ks.size} 根 K 线)")
                return ks
            }
        case None => ()
    }
    println("拉取 ${symbol} ${interval} K 线 ${want} 根 ...")
    let ks = fetchKlines(symbol, interval, want)
    if (ks.size == 0) {
        throw Exception("拉取失败: 0 根 K 线")
    }
    saveCsv(ks, cachePath)
    println("已缓存: ${cachePath} (${ks.size} 根)")
    return ks
}

// ---------------- 资金费率（Binance Futures，8h 一条，全量历史）----------------

public struct Funding {
    public let time: Int64 // 结算时刻（毫秒）
    public let rate: Float64

    public init(time: Int64, rate: Float64) {
        this.time = time
        this.rate = rate
    }
}

// 从最早开始正向翻页拉取全部资金费率
public func fetchFunding(symbol: String): ArrayList<Funding> {
    let out = ArrayList<Funding>()
    var startTime: Int64 = 0
    while (true) {
        let url = "https://fapi.binance.com/fapi/v1/fundingRate?symbol=${symbol}&limit=1000&startTime=${startTime}"
        let body = httpGet(url)
        let arr = JsonValue.fromStr(body).asArray()
        if (arr.size() == 0) {
            break
        }
        for (i in 0..arr.size()) {
            let row = arr.get(i).getOrThrow().asObject()
            let t = row.get("fundingTime").getOrThrow().asInt().getValue()
            let r = Float64.parse(row.get("fundingRate").getOrThrow().asString().getValue())
            out.add(Funding(t, r))
        }
        startTime = out[out.size - 1].time + 1
        if (arr.size() < 1000) {
            break
        }
        sleep(Duration.millisecond * 300)
    }
    sort(out, lessThan: { a, b => a.time < b.time })
    return out
}

public func saveFundingCsv(fs: ArrayList<Funding>, path: String): Unit {
    let sb = StringBuilder()
    for (f in fs) {
        sb.append("${f.time},${f.rate}\n")
    }
    File.writeTo(path, sb.toString().toArray())
}

public func loadFundingCsv(path: String): ?ArrayList<Funding> {
    if (!exists(path)) {
        return None
    }
    let text = String.fromUtf8(File.readFrom(path))
    let lines = text.split("\n")
    let out = ArrayList<Funding>()
    for (line in lines) {
        if (line.size == 0) { continue }
        let cols = line.split(",")
        if (cols.size < 2) { return None }
        out.add(Funding(Int64.parse(cols[0]), Float64.parse(cols[1])))
    }
    return out
}

public func loadOrFetchFunding(symbol: String, cachePath: String): ArrayList<Funding> {
    match (loadFundingCsv(cachePath)) {
        case Some(fs) =>
            if (fs.size > 3000) { // 3 年 ≈ 3300 条
                println("缓存命中: ${cachePath} (${fs.size} 条费率)")
                return fs
            }
        case None => ()
    }
    println("拉取 ${symbol} 资金费率全量历史 ...")
    let fs = fetchFunding(symbol)
    if (fs.size == 0) {
        throw Exception("资金费率拉取失败")
    }
    saveFundingCsv(fs, cachePath)
    println("已缓存: ${cachePath} (${fs.size} 条)")
    return fs
}

// ---------------- 增量更新管道 ----------------

// 从 startTime 起正向拉取（升序），丢弃可能未收盘的最后一根
public func fetchKlinesFrom(symbol: String, interval: String, startTime: Int64): ArrayList<Kline> {
    let out = ArrayList<Kline>()
    var cursor = startTime
    while (true) {
        let url = "https://api.binance.com/api/v3/klines?symbol=${symbol}&interval=${interval}&limit=1000&startTime=${cursor}"
        let body = httpGet(url)
        let arr = JsonValue.fromStr(body).asArray()
        if (arr.size() == 0) {
            break
        }
        for (i in 0..arr.size()) {
            out.add(parseKline(arr.get(i).getOrThrow().asArray()))
        }
        cursor = out[out.size - 1].openTime + 3600000
        if (arr.size() < 1000) {
            break
        }
        sleep(Duration.millisecond * 300)
    }
    // 丢弃未收盘的当根（openTime + 1h > 当前时间）
    let nowMs = DateTime.now().toUnixTimeStamp().toMilliseconds()
    while (out.size > 0 && out[out.size - 1].openTime + 3600000 > nowMs) {
        out.remove(at: out.size - 1)
    }
    return out
}

// K 线增量更新：缓存基础上只拉缺失部分；无缓存则全量
public func updateKlines(symbol: String, interval: String, cachePath: String, want: Int64): ArrayList<Kline> {
    match (loadCsv(cachePath)) {
        case Some(old) =>
            if (old.size > 0) {
                let from = old[old.size - 1].openTime + 3600000
                let added = fetchKlinesFrom(symbol, interval, from)
                if (added.size > 0) {
                    println("增量更新 ${symbol}: +${added.size} 根")
                    let merged = ArrayList<Kline>()
                    for (k in old) { merged.add(k) }
                    for (k in added) { merged.add(k) }
                    saveCsv(merged, cachePath)
                    return merged
                }
                println("${symbol} 已是最新（${old.size} 根）")
                return old
            }
        case None => ()
    }
    return loadOrFetch(symbol, interval, want, cachePath)
}

// 资金费率增量更新
public func updateFunding(symbol: String, cachePath: String): ArrayList<Funding> {
    match (loadFundingCsv(cachePath)) {
        case Some(old) =>
            if (old.size > 0) {
                let added = ArrayList<Funding>()
                var cursor = old[old.size - 1].time + 1
                while (true) {
                    let url = "https://fapi.binance.com/fapi/v1/fundingRate?symbol=${symbol}&limit=1000&startTime=${cursor}"
                    let body = httpGet(url)
                    let arr = JsonValue.fromStr(body).asArray()
                    if (arr.size() == 0) { break }
                    for (i in 0..arr.size()) {
                        let row = arr.get(i).getOrThrow().asObject()
                        let t = row.get("fundingTime").getOrThrow().asInt().getValue()
                        let r = Float64.parse(row.get("fundingRate").getOrThrow().asString().getValue())
                        added.add(Funding(t, r))
                    }
                    cursor = added[added.size - 1].time + 1
                    if (arr.size() < 1000) { break }
                    sleep(Duration.millisecond * 300)
                }
                if (added.size > 0) {
                    println("费率增量: +${added.size} 条")
                    let merged = ArrayList<Funding>()
                    for (f in old) { merged.add(f) }
                    for (f in added) { merged.add(f) }
                    saveFundingCsv(merged, cachePath)
                    return merged
                }
                return old
            }
        case None => ()
    }
    return loadOrFetchFunding(symbol, cachePath)
}
