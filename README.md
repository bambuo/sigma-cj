# sigma-cj — ETH 波动率预测器（纯仓颉实现）

用仓颉（Cangjie 1.2.1）手写 XGBoost 风格 GBDT：预测 ETH 未来 24h 波动率（σ），并导出 ONNX 跨生态部署。
σ = 波动率，cj = 仓颉——方向不可测已定论，波动是本项目唯一验证过的真信号。
**项目终局（2026-12-30）：方向不可预测；波动率可预测（IC 0.551）但其所有现货交易化应用均告失败。全路线实证闭环。**

## 复现

```bash
source ~/.cangjie.env
cjpm build
./run.sh                              # 单段训练+评估+回测（ETH）
./target/release/bin/main wf 0.90     # ETH 方向预测 walk-forward（9 折滚动）
./target/release/bin/main wf 0.90 tb  # triple-barrier 标签版
./target/release/bin/main wfv         # 波动率回归（IC + naive 对照 + 波动目标策略）
./target/release/bin/main wfs 0.90    # 波动率增强交易系统（双模型四变体）
./target/release/bin/main multi 0.90  # 三币各自独立训练（泛化检验）
cjHeapSize=2GB ./target/release/bin/main pooled 0.90  # BTC+ETH 合并训练（需扩堆）
```

数据自动拉取币安公开 API（现货 K 线走系统 curl；资金费率走 fapi），缓存于 `data/*.csv`。
实验日志：`multi_result.log`、`pooled_result.log`、`pooled2_result.log`（泛化三章）；
`wf_taker_result.log`、`wf_funding_result.log`、`wf_tb_result.log`（深挖前三章）；
`wf_strategy_result.log`（波动策略终章）。

## 架构

| 文件 | 职责 |
|---|---|
| `data.cj` | 币安 K 线（含 takerBuy）/资金费率拉取 + CSV 缓存（旧格式自动判废重拉） |
| `features.cj` | 47 维特征（动量/波动/量价/形态/时间/BTC 联动/taker 三连/费率三连/币种 one-hot）；标签三模式：fixed 中性带 / triple-barrier / vol 回归目标 |
| `gbdt.cj` | 手写 GBDT：二阶泰勒 + 直方图分裂 + λ/γ 正则化 + shrinkage + 早停；双损失（logistic / squared） |
| `train.cj` | 时间序列切分、accuracy/AUC/IC、walk-forward / pooled / vol / vol-strategy 四套验证框架 |
| `backtest.cj` | 扣费回测（绝对阈值版 + 折内分位阈值版） |

防泄露设计：按时间切分不 shuffle、分箱边界只用训练集、资金费率 asof 双指针对齐、折内分位阈值、pooled 按时间步切折。

## 实验全记录

### 第一部：方向预测（结论：不可行）

| 实验 | ETH AUC | 判定 |
|---|---|---|
| 基线（中性带 ±0.3%，top10% 分位阈值） | 0.533 | 拟合残留 |
| 多币泛化（BTC 0.480 / SOL 0.497） | 0.533 | 不跨币种 |
| pooled 三币 / 双币 | 0.504 / 0.505 | 信号被平均归零 |
| + taker 买卖比三特征 | 0.516 | 1h 聚合稀释订单流信息 |
| + 资金费率三特征 | 0.526 | 独立信息源亦无增益 |
| triple-barrier 标签（±1.5σ/24h） | 0.509 | 路径噪声更大 |

### 第二部：波动率预测（结论：真信号）

| 指标 | 数值 |
|---|---|
| 模型 IC（9 折） | **0.551 ± 0.067**（9/9 折 > 0.41；GARCH 基准 ~0.3） |
| naive 自相关基准 IC | 0.352 |
| **模型增量** | **+0.199，9/9 折全部为正** |
| R² | 0.255 |

目标 = log(未来 24h 已实现波动率)，squared loss。特征重要性长期由 vol_chg / atr / 量能类主导——
这批特征的信息在波动不在方向，是第一部所有失败的直接原因。

### 第三部：波动信号交易化（结论：全部失败）

| 应用方式 | 结果 | 死因 |
|---|---|---|
| 波动目标调仓（仓位∝1/预测波动） | 夏普 -1.18 vs B&H -0.59 | 币圈高波动=机会，降仓砍掉上涨尾部 |
| 低波动过滤 / 高波动熔断 | 胜率 56.3%→54.2%，净收益转负 | 被滤掉的正是盈利段 |
| 波动止损（2×预测波动，盘中触发） | 胜率崩至 35.9% | 24h 周期均值回归，止损专扫「先跌后涨」的盈利单 |
| 过滤+止损组合 | +1.6%（仍不如基线 +14.7%） | 两害相加 |

理论剩余出路：期权 Vega 交易（本框架不支持）。

## 方法论沉淀（按代价排序）

1. 单段回测的胜率可被概率校准凭空制造 → 必须滚动验证 + 折内分位阈值
2. 短 horizon 的敌人是手续费 → 4h 毛利被吃 1/6，24h 摊薄后才可用
3. **单币种的亮眼指标必须过泛化检验**（multi/pooled 两连败戳穿 ETH 的假 alpha）
4. **AUC 与净收益背离即报警**：本项目出现四次，每次拆开都是校准漂移/路径运气
5. 低信噪比市场里特征重要性会「说真话」：波动类霸榜 ⇒ 该转向波动目标
6. 强信号也要对照自相关基准：naive IC 0.352 分走大半功劳后，0.199 增量才是真贡献
7. 币圈的结构性事实：高波动伴随高收益机会（与股票 leverage effect 相反）——
   波动调仓、波动止损等股票市场经典工具在此全部失效
8. 负结果必须用多轮独立检验钉死，否则会伪装成成果

## 已知环境事项（macOS ARM）

- stdx 以 bin-dependencies + rpath 方式链接（见 `cjpm.toml`）
- stdx.net.tls 在本机间歇性 SIGABRT → HTTP 抓取一律走 curl 子进程
- pooled 训练须 `cjHeapSize=2GB`（默认堆 256MB）
- OI/多空比 API 历史仅 30 天，不可用于长周期训练；fundingRate 拉取翻页待修（现约 500 条）
