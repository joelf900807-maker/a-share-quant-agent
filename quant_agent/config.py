"""全局配置 V3.1：35大全球与A股核心分支ETF池、基本面指数映射、交易微结构与硬风控闸门参数。"""

from dataclasses import dataclass


@dataclass(frozen=True)
class AssetSpec:
    code: str                   # 6位ETF代码（普通A股账户人民币直买）
    symbol: str                 # 带市场前缀代码, 如 sh510300
    name: str                   # 中文简称
    sector: str                 # 所属阵营
    role: str                   # "offense" (A股进攻) | "global" (跨境QDII宽基) | "defense" (国债/城投债/黄金)
    settlement: str = "T+1"     # "T+0" (跨境/债券/黄金) | "T+1" (A股权益ETF)
    limit_pct: float = 0.095    # 一字板开盘跳空拒单阈值（科创/创业板 0.195，其余 0.095）
    csi_index: str | None = None  # 对应的中证官方PE估值指数代码（若有）


# 5大宽基指数（用于宏观趋势与A股大盘状态基准）
BROAD_INDICES: dict[str, tuple[str, str]] = {
    "hs300": ("sh000300", "沪深300"),
    "zz500": ("sh000905", "中证500"),
    "sse": ("sh000001", "上证指数"),
    "sz": ("sz399001", "深证成指"),
    "cyb": ("sz399006", "创业板指"),
}

# 中证官方PE估值指数池（免费直连 csindex.com.cn 全历史每日 PE）
CSI_VALUATION_INDICES: dict[str, str] = {
    "000300": "沪深300",
    "000905": "中证500",
    "000015": "上证红利",
    "H30269": "红利低波",
}

# 35个全市场核心分支 ETF（25 A股分支 + 6 跨境QDII宽基 + 4 债券/黄金防御）
UNIVERSE: tuple[AssetSpec, ...] = (
    # A股宽基与核心风格 (5)
    AssetSpec("510300", "sh510300", "沪深300ETF", "A股宽基", "offense", "T+1", 0.095, "000300"),
    AssetSpec("510500", "sh510500", "中证500ETF", "A股宽基", "offense", "T+1", 0.095, "000905"),
    AssetSpec("159915", "sz159915", "创业板ETF", "A股宽基", "offense", "T+1", 0.195, None),
    AssetSpec("588000", "sh588000", "科创50ETF", "A股宽基", "offense", "T+1", 0.195, None),
    AssetSpec("512100", "sh512100", "中证1000ETF", "A股宽基", "offense", "T+1", 0.095, None),
    # A股红利价值 (2)
    AssetSpec("510880", "sh510880", "红利ETF", "红利价值", "offense", "T+1", 0.095, "000015"),
    AssetSpec("512890", "sh512890", "红利低波ETF", "红利价值", "offense", "T+1", 0.095, "H30269"),
    # 科技与高端制造 (6)
    AssetSpec("512480", "sh512480", "半导体ETF", "科技制造", "offense", "T+1", 0.095, None),
    AssetSpec("515880", "sh515880", "通信ETF", "科技制造", "offense", "T+1", 0.095, None),
    AssetSpec("515070", "sh515070", "人工智能ETF", "科技制造", "offense", "T+1", 0.095, None),
    AssetSpec("512660", "sh512660", "军工ETF", "科技制造", "offense", "T+1", 0.095, None),
    AssetSpec("515030", "sh515030", "新能源车ETF", "科技制造", "offense", "T+1", 0.095, None),
    AssetSpec("512980", "sh512980", "传媒ETF", "科技制造", "offense", "T+1", 0.095, None),
    # 消费与医药 (5)
    AssetSpec("159928", "sz159928", "主要消费ETF", "消费医药", "offense", "T+1", 0.095, None),
    AssetSpec("512690", "sh512690", "酒ETF", "消费医药", "offense", "T+1", 0.095, None),
    AssetSpec("512010", "sh512010", "医药ETF", "消费医药", "offense", "T+1", 0.095, None),
    AssetSpec("512170", "sh512170", "医疗ETF", "消费医药", "offense", "T+1", 0.095, None),
    AssetSpec("159996", "sz159996", "家电ETF", "消费医药", "offense", "T+1", 0.095, None),
    # 金融与地产 (3)
    AssetSpec("512800", "sh512800", "银行ETF", "金融地产", "offense", "T+1", 0.095, None),
    AssetSpec("512880", "sh512880", "证券ETF", "金融地产", "offense", "T+1", 0.095, None),
    AssetSpec("512200", "sh512200", "房地产ETF", "金融地产", "offense", "T+1", 0.095, None),
    # 周期与资源能源 (4)
    AssetSpec("512400", "sh512400", "有色金属ETF", "周期资源", "offense", "T+1", 0.095, None),
    AssetSpec("515220", "sh515220", "煤炭ETF", "周期资源", "offense", "T+1", 0.095, None),
    AssetSpec("515210", "sh515210", "钢铁ETF", "周期资源", "offense", "T+1", 0.095, None),
    AssetSpec("159930", "sz159930", "能源ETF", "周期资源", "offense", "T+1", 0.095, None),
    # 场内跨境宽基 QDII (6) — 普通A股账户人民币直买，T+0，免印花税，强制溢价率硬闸门
    AssetSpec("513100", "sh513100", "纳指ETF", "跨境海外", "global", "T+0", 0.095, None),
    AssetSpec("513500", "sh513500", "标普500ETF", "跨境海外", "global", "T+0", 0.095, None),
    AssetSpec("513520", "sh513520", "日经ETF", "跨境海外", "global", "T+0", 0.095, None),
    AssetSpec("513030", "sh513030", "德国DAX ETF", "跨境海外", "global", "T+0", 0.095, None),
    AssetSpec("159920", "sz159920", "恒生ETF", "跨境海外", "global", "T+0", 0.095, None),
    AssetSpec("513050", "sh513050", "中概互联ETF", "跨境海外", "global", "T+0", 0.095, None),
    # 防御与避险资产 (4) — 511220单价约10元(1手≈1037元)，彻底解决10万元账户整手国债现金浪费
    AssetSpec("518880", "sh518880", "黄金ETF", "防御避险", "defense", "T+0", 0.095, None),
    AssetSpec("511220", "sh511220", "城投债ETF", "防御避险", "defense", "T+0", 0.095, None),
    AssetSpec("511260", "sh511260", "10年国债ETF", "防御避险", "defense", "T+0", 0.095, None),
    AssetSpec("511010", "sh511010", "5年国债ETF", "防御避险", "defense", "T+0", 0.095, None),
)

ASSET_BY_CODE: dict[str, AssetSpec] = {a.code: a for a in UNIVERSE}
OFFENSE_CODES: tuple[str, ...] = tuple(a.code for a in UNIVERSE if a.role == "offense")
GLOBAL_CODES: tuple[str, ...] = tuple(a.code for a in UNIVERSE if a.role == "global")
RISK_ASSET_CODES: tuple[str, ...] = tuple(a.code for a in UNIVERSE if a.role in ("offense", "global"))
DEFENSE_CODES: tuple[str, ...] = tuple(a.code for a in UNIVERSE if a.role == "defense")
BOND_CODES: tuple[str, ...] = ("511220", "511260", "511010")
LOW_TICKET_BOND_CODE = "511220"  # 1手约1037元，用于精确吸收10万元账户债券零头
BENCHMARK_CODE = "510300"

# 双源交叉核验重点标的（8路必须全部齐全且覆盖目标收盘日）
CROSSCHECK_TARGETS: tuple[tuple[str, str], ...] = (
    ("510300", "sh510300"),
    ("510880", "sh510880"),
    ("513100", "sh513100"),
    ("513500", "sh513500"),
    ("159920", "sz159920"),
    ("518880", "sh518880"),
    ("511220", "sh511220"),
    ("511260", "sh511260"),
)

# 回测与模拟盘统一微结构与风控硬闸门参数
STRATEGY_VERSION = "3.5.0"
HISTORY_START_YEAR = 2019
BACKTEST_START_DATE = "2020-01-02"
MIN_LISTED_DAYS = 65
INITIAL_CAPITAL = 100_000.0
LOT_SIZE = 100
DIVIDEND_SETTLE_DELAY_SESSIONS = 2     # 现金分红除息登记后延后2个交易日到账为可用现金（防除息日开盘前提前挪用）

# 真实 ETF 交易成本（免印花税）：单边佣金万1.5(最低¥1) + 单边滑点5bp
COMMISSION_RATE = 0.00015
MIN_COMMISSION = 1.0
SLIPPAGE_RATE = 0.0005
ONE_WAY_EST_COST_RATE = COMMISSION_RATE + SLIPPAGE_RATE

# 组合与交易前风控硬闸门
MAX_SINGLE_OFFENSE_WEIGHT = 0.28
MAX_SECTOR_WEIGHT = 0.40
MAX_SINGLE_DEFENSE_WEIGHT = 0.75
BUY_UPWARD_CHASE_TOLERANCE = 0.035     # 买单防高开追高：真实开盘价高于参考收盘价 +3.5% 则弃买（卖单不设向下限制）

# 官方净值溢价率与新鲜度硬闸门（信号锁单与次日开盘成交双重复验）
NAV_MAX_STALE_CALENDAR_DAYS = 7        # 正常情况下官方净值落后超过7个自然日视作陈旧（长假后首个交易日除外），跨境禁买
QDII_BUY_MAX_PREMIUM = 0.025           # 跨境QDII溢价 > +2.5% 硬阻断禁止买入/加仓
DOMESTIC_BUY_MAX_PREMIUM = 0.015       # A股/黄金/债券ETF溢价 > +1.5% 硬阻断禁止买入
SUSPEND_SUB_BUY_MAX_PREMIUM = 0.010    # 处于“暂停申购”且溢价 > +1.0% 硬阻断禁止买入
HOLDING_FORCE_TRIM_PREMIUM = 0.080     # 已持仓溢价飙升 > +8.0% 强制触发高溢价兑现卖出
