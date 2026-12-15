"""V3.5 一页式交互中文看板生成器（支持深浅主题切换、今日大白话速读、高溢价拦截警报、真实PE/ERP基本面与同资产池照妖镜对比）。"""

from __future__ import annotations

import html
import json


def _fmt_pct(v: float | None, digits: int = 2, signed: bool = True) -> str:
    if v is None:
        return "--"
    fmt = f"{{:{'+' if signed else ''}.{digits}f}}%"
    return fmt.format(v * 100.0)


def _render_svg_curves(backtest: dict) -> str:
    dates = backtest["curve_dates"]
    curves = backtest["curves"]
    colors = {
        "ai_adaptive": "#2563eb",
        "low_vol_all_weather": "#10b981",
        "value_dca": "#f59e0b",
        "benchmark_static_global": "#8b5cf6",
        "benchmark_hs300": "#64748b",
        "benchmark_cash": "#94a3b8",
    }
    names = {row["id"]: row["short_name"] for row in backtest["leaderboard"]}

    all_vals = [v for seq in curves.values() for v in seq]
    y_min = min(all_vals) * 0.97
    y_max = max(all_vals) * 1.03
    if y_max <= y_min:
        y_max = y_min + 0.1

    w, h = 920, 320
    pad_l, pad_r, pad_t, pad_b = 58, 20, 22, 36
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b
    n = max(1, len(dates) - 1)

    grid_lines = []
    for k in range(5):
        frac = k / 4.0
        yv = y_min + (y_max - y_min) * (1.0 - frac)
        yy = pad_t + ph * frac
        grid_lines.append(
            f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{w-pad_r}" y2="{yy:.1f}" stroke="var(--border)" stroke-dasharray="3,4"/>'
            f'<text x="{pad_l-8}" y="{yy+4:.1f}" text-anchor="end" font-size="11" fill="var(--muted)">{yv:.2f}</text>'
        )

    x_ticks = []
    for idx in sorted(set([0, n // 4, n // 2, (3 * n) // 4, n])):
        xx = pad_l + pw * (idx / n)
        x_ticks.append(
            f'<text x="{xx:.1f}" y="{h-10}" text-anchor="middle" font-size="11" fill="var(--muted)">{dates[idx][:7]}</text>'
        )

    polylines = []
    legend_items = []
    for sid, seq in curves.items():
        pts = []
        for idx, val in enumerate(seq):
            xx = pad_l + pw * (idx / n)
            yy = pad_t + ph * (1.0 - (val - y_min) / (y_max - y_min))
            pts.append(f"{xx:.1f},{yy:.1f}")
        is_bench = sid.startswith("benchmark_")
        dash = ' stroke-dasharray="6,4"' if is_bench else ""
        sw = "2.6" if not is_bench else ("2.1" if sid == "benchmark_static_global" else "1.6")
        col = colors.get(sid, "#2563eb")
        polylines.append(f'<polyline fill="none" stroke="{col}" stroke-width="{sw}"{dash} points="{" ".join(pts)}"/>')
        end_ret = (seq[-1] - 1.0) * 100.0
        legend_items.append(
            f'<span class="leg-item"><i style="background:{col}"></i>{html.escape(names.get(sid, sid))} ({end_ret:+.1f}%)</span>'
        )

    return (
        f'<div class="legend">{"".join(legend_items)}</div>'
        f'<svg viewBox="0 0 {w} {h}" class="curve-svg" role="img" aria-label="10万元实盘微结构净值曲线">'
        f'{"".join(grid_lines)}{"".join(x_ticks)}{"".join(polylines)}</svg>'
    )


def _render_plain_summary(report: dict) -> str:
    """用大白话把当日估值、股债性价比、大盘温度、仓位与溢价拦截翻译成 3 条易懂结论。"""
    m = report.get("macro_latest") or {}
    dq = report.get("data_quality") or {}
    ai_dec = (report.get("today_decisions") or {}).get("ai_adaptive") or {}

    pe = m.get("hs300_pe")
    pe_pct = m.get("hs300_pe_pct_3y")
    erp = m.get("hs300_erp")
    erp_pct = m.get("hs300_erp_pct_3y")
    cn10y = m.get("cn10y_yield")

    # 1. 估值与股债性价比解读
    if all(v is not None for v in (pe, pe_pct, erp, erp_pct)):
        if pe_pct < 30:
            pe_desc = "明显偏低（打折区）"
        elif pe_pct < 45:
            pe_desc = "略偏低"
        elif pe_pct <= 55:
            pe_desc = "处于中间水平"
        elif pe_pct <= 70:
            pe_desc = "略微偏中上"
        elif pe_pct <= 85:
            pe_desc = "偏贵"
        else:
            pe_desc = "明显偏贵（发烫区）"

        if erp_pct >= 75:
            erp_desc = "非常划算（赔率占优）"
        elif erp_pct >= 55:
            erp_desc = "中等略偏划算"
        elif erp_pct >= 40:
            erp_desc = "中等正常"
        elif erp_pct >= 25:
            erp_desc = "偏低"
        else:
            erp_desc = "偏低（不如稳拿国债）"

        if pe_pct < 30 and erp_pct >= 70:
            val_verdict = "整体属于“难得的低估打折区”，适合按纪律分批布局"
        elif pe_pct > 80 and erp_pct <= 25:
            val_verdict = "整体明显偏贵且性价比差，追高风险大，宜严格防守"
        elif pe_pct > 70 and erp_pct < 40:
            val_verdict = "整体偏贵、赔率不足，不宜激进追高"
        elif pe_pct < 45 and erp_pct >= 55:
            val_verdict = "整体略偏便宜，赔率较为友好"
        else:
            val_verdict = "整体属于“既不是闭眼抄底的大便宜，也不是疯狂泡沫”的中间地带"

        if cn10y is not None:
            if cn10y <= 1.8:
                bond_txt = f"但因为国债利率已降到 <b>{cn10y:.2f}%</b> 很低"
            elif cn10y <= 2.5:
                bond_txt = f"结合当前 <b>{cn10y:.2f}%</b> 偏低的国债利率"
            else:
                bond_txt = f"对比当前 <b>{cn10y:.2f}%</b> 的国债利率"
        else:
            bond_txt = "结合无风险利率对比"

        val_line = (
            f"<b>估值与性价比：</b>单看沪深300估值 <b>{pe:.2f}</b>（近3年分位 <b>{pe_pct:.0f}%</b>，{pe_desc}），"
            f"{bond_txt}，股票相比国债的性价比为 <b>{erp:+.2f}%</b>（近3年分位 <b>{erp_pct:.0f}%</b>，{erp_desc}）——"
            f"{val_verdict}。"
        )
    else:
        val_line = "<b>估值与性价比：</b>今日官方估值或国债利率数据暂不完整，系统按保守规则控制仓位。"

    # 2. 大盘趋势与 AI 主理人实际动作
    macro_score = m.get("macro_score")
    regime_label = html.escape(str(m.get("regime_label") or "中性"))
    alloc = ai_dec.get("allocation_summary") or {}
    offense = float(alloc.get("offense", 0.0)) + float(alloc.get("global", 0.0))
    defense = float(alloc.get("defense", 0.0))
    cash = float(alloc.get("cash", 0.0))

    if macro_score is not None:
        if macro_score < 45:
            trend_txt = f"大盘短期趋势偏弱（宏观温度 <b>{macro_score:.1f}</b> · {regime_label}）"
        elif macro_score < 60:
            trend_txt = f"大盘趋势偏震荡（宏观温度 <b>{macro_score:.1f}</b> · {regime_label}）"
        else:
            trend_txt = f"大盘整体趋势偏暖（宏观温度 <b>{macro_score:.1f}</b> · {regime_label}）"
    else:
        trend_txt = f"当前市场状态为 {regime_label}"

    if cash >= 0.90:
        act_txt = f"因此 AI 主理人当前选择 <b>空仓避险</b>（现金 <b>{cash*100:.0f}%</b>），耐心等待更明确信号。"
    elif defense >= 0.55:
        act_txt = (
            f"因此 AI 主理人自动选择 <b>防御为主</b>：用稳健债券/黄金 <b>{defense*100:.0f}%</b> 护盘，"
            f"权益类（含跨境）只配 <b>{offense*100:.0f}%</b>，留现金 <b>{cash*100:.0f}%</b>。"
        )
    elif offense >= 0.55:
        act_txt = (
            f"因此 AI 主理人当前 <b>积极进攻</b>：权益类（含跨境）配比 <b>{offense*100:.0f}%</b>，"
            f"稳健债券/黄金垫底 <b>{defense*100:.0f}%</b>，留现金 <b>{cash*100:.0f}%</b>。"
        )
    else:
        act_txt = (
            f"因此 AI 主理人当前 <b>攻守均衡</b>：权益类（含跨境）占 <b>{offense*100:.0f}%</b>，"
            f"稳健债券/黄金占 <b>{defense*100:.0f}%</b>，留现金 <b>{cash*100:.0f}%</b>。"
        )
    action_line = f"<b>趋势与操作：</b>{trend_txt}，{act_txt}"

    # 3. 避坑与风控核验提醒
    blocked = ai_dec.get("blocked_high_premium_today") or []
    gate_ok = dq.get("crosscheck_passed", True) and dq.get("trade_gate_ok", True)
    if not gate_ok:
        risk_line = "<b>风控提醒：</b><span class='pos'>今日行情双源核验或数据新鲜度存在告警，系统已自动关闸暂停新买，请待数据恢复正常后再参考。</span>"
    elif blocked:
        names = "、".join(
            f"{html.escape(str(b.get('name') or b.get('code')))}({_fmt_pct(b.get('premium_pct'))})"
            for b in blocked[:3]
        )
        suffix = f" 等 {len(blocked)} 只" if len(blocked) > 3 else ""
        risk_line = f"<b>今日避坑：</b>{names}{suffix} 场内溢价过高，已被硬闸门拉黑禁止追高买入。"
    else:
        risk_line = "<b>今日避坑：</b>全市场 35 只 ETF 均未触发高溢价硬拦截，场内溢价整体可控，双源行情核验全部通过。"

    return (
        '<div class="summary-box">'
        '<div class="summary-title">💡 今日市场大白话速读（10秒看懂今天为什么这么配）</div>'
        '<ul class="summary-list">'
        f'<li>{val_line}</li>'
        f'<li>{action_line}</li>'
        f'<li>{risk_line}</li>'
        '</ul>'
        '</div>'
    )


def render_dashboard_html(report: dict) -> str:
    meta = report["meta"]
    dq = report["data_quality"]
    m = report["macro_latest"]
    bt = report["backtest"]
    ledger = report["paper_ledger"]
    decisions = report["today_decisions"]
    branches = report["branches"]

    ai_dec = decisions["ai_adaptive"]
    blocked_today = ai_dec.get("blocked_high_premium_today") or []
    blocked_html = ""
    if blocked_today:
        chips = "".join(
            f'<div class="block-chip"><strong>{html.escape(b["code"])} {html.escape(b["name"])}</strong> · '
            f'溢价 {_fmt_pct(b.get("premium_pct"))} · {html.escape(str(b.get("sgzt") or "场内交易"))} → 已硬阻断禁止买入</div>'
            for b in blocked_today
        )
        blocked_html = (
            '<div class="alert-box">'
            '<div class="alert-title">🛡️ 今日官方溢价率与申赎硬闸门已生效（以下高溢价标的被强制禁止新买/加仓）</div>'
            f'<div class="block-grid">{chips}</div>'
            '</div>'
        )

    # 策略切换 Tabs
    tab_btns = []
    tab_panels = []
    for idx, (sid, dec) in enumerate(decisions.items()):
        active = " active" if idx == 0 else ""
        tab_btns.append(
            f'<button class="tab-btn{active}" onclick="showTab(\'{sid}\', this)">{html.escape(dec["strategy_name"])}</button>'
        )
        cards_html = []
        for c in dec["cards"]:
            prem_s = _fmt_pct(c.get("premium_pct"))
            pe_s = f"PE {c['pe']} (3年分位 {c['pe_pct_3y']:.0f}%)" if c.get("pe") is not None and c.get("pe_pct_3y") is not None else "非PE映射"
            cards_html.append(
                f'''<div class="card">
                  <div class="card-top">
                    <div><span class="code">{html.escape(c["code"])}</span> <strong>{html.escape(c["name"])}</strong>
                    <span class="pill">{html.escape(c["sector"])}</span>
                    <span class="pill">{html.escape(c["settlement"])}</span>
                    <span class="pill">{html.escape(c["vol_tag"])}</span></div>
                    <div class="weight">{c["target_weight"]*100:.1f}% <small>约 {c["est_shares_100k"]:,} 份 / ¥{c["est_amount_100k"]:,.0f}</small></div>
                  </div>
                  <div class="card-meta">动作：<b>{html.escape(c["action"])}</b> ｜ 最新不复权价：¥{c["last_close"]:.3f} ｜ 次日开盘防追高上限：¥{c["max_buy_price"]:.3f} ｜ 官方溢价：{prem_s} ｜ 基本面：{pe_s}</div>
                  <p class="reason"><strong>入选依据：</strong>{html.escape(c["reason"])}</p>
                  <p class="counter"><strong>最强反证：</strong>{html.escape(c["counter_evidence"].removeprefix("最强反证："))}</p>
                  <p class="disc"><strong>执行纪律：</strong>{html.escape(c["discipline"])}</p>
                </div>'''
            )
        tab_panels.append(
            f'''<div id="tab-{sid}" class="tab-panel{active}">
              <div class="headline-bar">{html.escape(dec["headline"])}</div>
              <div class="card-grid">{"".join(cards_html) or "<p class='muted'>当前空仓观望。</p>"}</div>
            </div>'''
        )

    # 排行榜表格
    lb_rows = []
    for r in bt["leaderboard"]:
        cls = "bench-row" if r["is_benchmark"] else ""
        sub_bear = (r.get("subperiods") or {}).get("2022_2023_bear_stress") or {}
        sub_rec = (r.get("subperiods") or {}).get("2024_2026_recent") or {}
        lb_rows.append(
            f'''<tr class="{cls}">
              <td><strong>{html.escape(r["short_name"])}</strong><br><small class="muted">{html.escape(r["style"])}</small></td>
              <td>¥{r["final_equity"]:,.0f}<br><small class="muted">{_fmt_pct(r["total_return"], 1)}</small></td>
              <td class="{'pos' if r['cagr']>=0 else 'neg'}">{_fmt_pct(r["cagr"], 1)}</td>
              <td class="{'pos' if r['excess_cagr_vs_static']>=0 else 'neg'}">{_fmt_pct(r["excess_cagr_vs_static"], 1)}</td>
              <td class="neg">{_fmt_pct(r["max_drawdown"], 1, signed=False)}</td>
              <td>{r["sharpe"]:.2f} / {r["calmar"]:.2f}</td>
              <td>{r["ann_turnover"]:.1f}x</td>
              <td>{r["avg_cash_ratio"]*100:.1f}%</td>
              <td>{_fmt_pct(sub_bear.get("cagr"), 1)}</td>
              <td>{_fmt_pct(sub_rec.get("cagr"), 1)}</td>
              <td>¥{r["div_received_total"]:,.0f} / {r["gate_blocks_count"]}次</td>
              <td><span class="verdict">{html.escape(r["verdict"])}</span></td>
            </tr>'''
        )

    # 参数稳健性表格
    sens_rows = "".join(
        f'<tr><td>{html.escape(x["label"])}</td><td>{_fmt_pct(x["cagr"], 2)}</td><td>{_fmt_pct(x["max_dd"], 2, signed=False)}</td><td>{x["ann_turnover"]:.2f}x</td></tr>'
        for x in (bt.get("sensitivity") or [])
    )

    # 前瞻模拟盘账本
    paper_rows = []
    for sid, acct in ledger["accounts"].items():
        latest_nav = acct["nav_history"][-1] if acct["nav_history"] else {"equity": acct["initial_capital"], "cash": acct["cash"], "return_pct": 0.0, "drawdown_pct": 0.0, "valuation_status": "INIT"}
        pend = acct.get("pending_orders") or []
        pend_txt = "；".join(f"{'买' if o['side']=='BUY' else '卖'} {o['name']}({o['code']}) {o['shares']:,}份" for o in pend[:4])
        if len(pend) > 4:
            pend_txt += f" 等共{len(pend)}笔"
        if not pend_txt:
            pend_txt = "无挂单（空仓/保持）"
        lock_ts = pend[0].get("locked_at", "--") if pend else ledger.get("inception_locked_at", "--")
        paper_rows.append(
            f'''<tr>
              <td><strong>{html.escape(acct["strategy_name"])}</strong></td>
              <td>¥{latest_nav["equity"]:,.2f}</td>
              <td>¥{latest_nav["cash"]:,.2f}</td>
              <td>{_fmt_pct(latest_nav["return_pct"], 2)}</td>
              <td>{len(acct["positions"])} 只</td>
              <td><small>{html.escape(pend_txt)}</small></td>
              <td><small class="muted">{html.escape(str(lock_ts))}</small></td>
            </tr>'''
        )

    # 35分支全景雷达
    br_rows = []
    for b in branches:
        prem_s = _fmt_pct(b.get("premium_pct"))
        pe_s = f"{b['pe']:.1f} ({b['pe_pct_3y']:.0f}%)" if b.get("pe") is not None and b.get("pe_pct_3y") is not None else "--"
        gate_badge = '<span class="tag-ok">放行</span>' if b["buy_gate_ok"] else '<span class="tag-bad">拦截</span>'
        br_rows.append(
            f'''<tr>
              <td>{html.escape(b["code"])} {html.escape(b["name"])}</td>
              <td>{html.escape(b["sector"])}</td>
              <td>¥{b["close"]:.3f}</td>
              <td>{prem_s}</td>
              <td>{gate_badge}</td>
              <td>{pe_s}</td>
              <td class="{'pos' if b['ret_20d']>=0 else 'neg'}">{_fmt_pct(b["ret_20d"], 1)}</td>
              <td>{b["composite_score"]:.1f}</td>
              <td>{html.escape(b["status"])}</td>
            </tr>'''
        )

    pe_display = f"{m['hs300_pe']:.2f}（3年分位 {m['hs300_pe_pct_3y']:.0f}%）" if m.get("hs300_pe") and m.get("hs300_pe_pct_3y") is not None else "--"
    erp_display = f"{m['hs300_erp']:+.2f}%（CN10Y {m['cn10y_yield']:.2f}%）" if m.get("hs300_erp") is not None and m.get("cn10y_yield") is not None else "--"
    plain_summary_html = _render_plain_summary(report)
    svg_curves = _render_svg_curves(bt)
    ca_info = dq.get("corporate_actions_detected") or {}

    return f'''<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>全球场内ETF多因子量化决策与模拟盘看板 V{html.escape(meta["version"])}</title>
<style>
:root {{
  --bg: #f8fafc; --surface: #ffffff; --surface2: #f1f5f9; --text: #0f172a; --muted: #64748b;
  --border: #e2e8f0; --primary: #2563eb; --pos: #dc2626; --neg: #059669; --warn-bg: #fef2f2; --warn-bd: #fca5a5;
  --sum-bg: #eff6ff; --sum-bd: #93c5fd;
}}
[data-theme="dark"] {{
  --bg: #0b1120; --surface: #111827; --surface2: #1e293b; --text: #f1f5f9; --muted: #94a3b8;
  --border: #334155; --primary: #60a5fa; --pos: #f87171; --neg: #34d399; --warn-bg: #3b1219; --warn-bd: #991b1b;
  --sum-bg: #172554; --sum-bd: #1d4ed8;
}}
* {{ box-sizing: border-box; }}
body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif; background: var(--bg); color: var(--text); line-height: 1.55; }}
.wrap {{ max-width: 1220px; margin: 0 auto; padding: 20px 18px 50px; }}
header {{ display: flex; justify-content: space-between; align-items: flex-start; gap: 12px; flex-wrap: wrap; margin-bottom: 18px; }}
h1 {{ margin: 0; font-size: 22px; }}
.sub {{ color: var(--muted); font-size: 13px; margin-top: 4px; }}
.theme-btn {{ background: var(--surface); color: var(--text); border: 1px solid var(--border); padding: 7px 14px; border-radius: 8px; cursor: pointer; font-size: 13px; }}
.kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 12px; margin-bottom: 16px; }}
.kpi {{ background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 14px 16px; }}
.kpi label {{ font-size: 12px; color: var(--muted); display: block; }}
.kpi .val {{ font-size: 21px; font-weight: 700; margin-top: 4px; }}
.kpi .hint {{ font-size: 12px; color: var(--muted); margin-top: 3px; }}
.summary-box {{ background: var(--sum-bg); border: 1px solid var(--sum-bd); border-radius: 12px; padding: 14px 18px; margin-bottom: 16px; }}
.summary-title {{ font-weight: 700; font-size: 14.5px; margin-bottom: 8px; color: var(--text); }}
.summary-list {{ margin: 0; padding-left: 18px; font-size: 13.5px; line-height: 1.7; }}
.summary-list li {{ margin-bottom: 4px; }}
.alert-box {{ background: var(--warn-bg); border: 1px solid var(--warn-bd); border-radius: 12px; padding: 14px 16px; margin-bottom: 18px; }}
.alert-title {{ font-weight: 700; margin-bottom: 8px; font-size: 14px; }}
.block-grid {{ display: flex; flex-wrap: wrap; gap: 8px; }}
.block-chip {{ background: var(--surface); border: 1px solid var(--warn-bd); border-radius: 8px; padding: 6px 10px; font-size: 12.5px; }}
section {{ background: var(--surface); border: 1px solid var(--border); border-radius: 14px; padding: 18px; margin-bottom: 18px; }}
h2 {{ margin: 0 0 12px; font-size: 17px; display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px; }}
.muted {{ color: var(--muted); }}
.pos {{ color: var(--pos); font-weight: 600; }}
.neg {{ color: var(--neg); font-weight: 600; }}
.tabs {{ display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 12px; }}
.tab-btn {{ background: var(--surface2); color: var(--text); border: 1px solid var(--border); padding: 7px 14px; border-radius: 8px; cursor: pointer; font-size: 13px; }}
.tab-btn.active {{ background: var(--primary); color: #fff; border-color: var(--primary); }}
.tab-panel {{ display: none; }}
.tab-panel.active {{ display: block; }}
.headline-bar {{ background: var(--surface2); padding: 10px 14px; border-radius: 10px; font-weight: 600; margin-bottom: 12px; font-size: 14px; }}
.card-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(340px, 1fr)); gap: 12px; }}
.card {{ border: 1px solid var(--border); border-radius: 11px; padding: 13px; background: var(--bg); }}
.card-top {{ display: flex; justify-content: space-between; align-items: baseline; gap: 8px; flex-wrap: wrap; }}
.code {{ font-family: ui-monospace, Consolas, monospace; font-weight: 700; color: var(--primary); }}
.pill {{ font-size: 11px; padding: 2px 7px; border-radius: 99px; background: var(--surface2); border: 1px solid var(--border); margin-left: 4px; }}
.weight {{ font-size: 17px; font-weight: 700; }}
.weight small {{ font-size: 11.5px; font-weight: 400; color: var(--muted); display: block; text-align: right; }}
.card-meta {{ font-size: 12px; color: var(--muted); margin: 6px 0 8px; padding-bottom: 6px; border-bottom: 1px dashed var(--border); }}
.card p {{ margin: 5px 0; font-size: 12.8px; }}
.table-wrap {{ overflow-x: auto; }}
table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
th, td {{ padding: 9px 10px; border-bottom: 1px solid var(--border); text-align: left; white-space: nowrap; }}
th {{ background: var(--surface2); font-weight: 600; }}
.bench-row {{ background: rgba(148,163,184,0.08); }}
.verdict {{ font-size: 12px; padding: 2px 8px; border-radius: 99px; background: var(--surface2); border: 1px solid var(--border); }}
.tag-ok {{ color: #059669; font-weight: 700; }}
.tag-bad {{ color: #dc2626; font-weight: 700; }}
.legend {{ display: flex; flex-wrap: wrap; gap: 14px; margin-bottom: 8px; font-size: 12.5px; }}
.leg-item {{ display: inline-flex; align-items: center; gap: 6px; }}
.leg-item i {{ width: 12px; height: 4px; display: inline-block; border-radius: 2px; }}
.curve-svg {{ width: 100%; height: auto; display: block; }}
footer {{ font-size: 12px; color: var(--muted); text-align: center; margin-top: 22px; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>全球场内 ETF 多因子决策与前瞻模拟盘看板 V{html.escape(meta["version"])}</h1>
      <div class="sub">数据截至收盘日：<b>{html.escape(meta["asof"])}</b> ｜ 生成时间：{html.escape(meta["generated_at"])} ｜ 8路新浪双源核验：<b>{"全部通过" if dq.get("crosscheck_passed") else "存在告警"}</b> ｜ 除权修复：{ca_info.get("splits",0)}次拆分 / {ca_info.get("dividends",0)}次分红</div>
    </div>
    <button class="theme-btn" onclick="toggleTheme()">切换深色/浅色主题</button>
  </header>

  <div class="kpi-grid">
    <div class="kpi"><label>大盘宏观温度</label><div class="val">{m["macro_score"]} · {html.escape(m["regime_label"])}</div><div class="hint">沪深300 {m["hs300_close"]} ({_fmt_pct(m["hs300_ret_1d"])}) · 宽度 {m["macro_breadth"]:.0f}%</div></div>
    <div class="kpi"><label>中证官方估值（沪深300 PE）</label><div class="val">{pe_display}</div><div class="hint">真实官方 PE-TTM，非价格高低替代</div></div>
    <div class="kpi"><label>股债性价比（ERP）</label><div class="val">{erp_display}</div><div class="hint">3年历史分位 {m["hs300_erp_pct_3y"]:.0f}%（越高代表权益相对国债越便宜）</div></div>
    <div class="kpi"><label>实盘微结构口径</label><div class="val">¥100,000 整手</div><div class="hint">回测与模拟盘100%共用撮合/分红/溢价闸门核心</div></div>
  </div>

  {plain_summary_html}

  {blocked_html}

  <section>
    <h2><span>一、今日收盘决策建议（按策略切换，严格执行高溢价拦截）</span><small class="muted">收盘出信号 → 次日真实开盘价执行，无盘中实时止损</small></h2>
    <div class="tabs">{"".join(tab_btns)}</div>
    {"".join(tab_panels)}
  </section>

  <section>
    <h2><span>二、历史同台赛马（10万元实盘整手 · 含分红拆分 · 含同资产池静态照妖镜）</span><small class="muted">{html.escape(bt["start_date"])} ~ {html.escape(bt["end_date"])} ({bt["sessions"]}个交易日)</small></h2>
    {svg_curves}
    <div class="table-wrap" style="margin-top:14px;">
      <table>
        <thead>
          <tr>
            <th>策略 / 照妖镜基准</th><th>10万终值</th><th>年化收益</th><th>超额vs静态基准</th><th>最大回撤</th><th>夏普 / 卡玛</th><th>年化换手</th><th>均闲置现金</th><th>22-23熊市年化</th><th>24-26近期年化</th><th>分红入账 / 溢价拦截</th><th>客观评级</th>
          </tr>
        </thead>
        <tbody>{"".join(lb_rows)}</tbody>
      </table>
    </div>
    <p class="muted" style="font-size:12px;margin-top:10px;">
      说明：{html.escape(bt["cost_model"])}。历史分阶段检验属于回测诊断，真正无作弊样本外证明请以第三节“不可篡改前瞻模拟盘”逐日累积为准。
    </p>
  </section>

  <section>
    <h2><span>三、不可篡改前瞻模拟盘账本（V{html.escape(str(ledger.get("version")))} · 09:25盘前可信锁单）</span><small class="muted">最后处理收盘日：{html.escape(str(ledger.get("last_processed_date")))}</small></h2>
    <div class="table-wrap">
      <table>
        <thead><tr><th>模拟账户</th><th>最新总资产</th><th>可用现金</th><th>累计收益</th><th>持仓数</th><th>已锁定次交易日开盘计划单</th><th>锁单时间戳</th></tr></thead>
        <tbody>{"".join(paper_rows)}</tbody>
      </table>
    </div>
  </section>

  <section>
    <h2><span>四、参数稳健性与因子共线性自检</span><small class="muted">防止单点过拟合</small></h2>
    <div class="table-wrap">
      <table>
        <thead><tr><th>AI主理人参数组合</th><th>全区间年化</th><th>最大回撤</th><th>年化换手</th></tr></thead>
        <tbody>{sens_rows}</tbody>
      </table>
    </div>
    <p class="muted" style="font-size:12px;margin-top:8px;">
      近一年横截面因子相关系数：{html.escape(json.dumps((bt.get("factor_diagnostics") or {}).get("pairwise_corr_last_year", {}), ensure_ascii=False))}
    </p>
  </section>

  <section>
    <h2><span>五、全市场 35 大场内分支全景雷达（含官方溢价率与闸门状态）</span></h2>
    <div class="table-wrap">
      <table>
        <thead><tr><th>代码与名称</th><th>阵营</th><th>不复权收盘</th><th>点时溢价率</th><th>买入闸门</th><th>中证PE(3年分位)</th><th>近20日</th><th>综合分</th><th>状态</th></tr></thead>
        <tbody>{"".join(br_rows)}</tbody>
      </table>
    </div>
  </section>

  <footer>
    免责声明：本系统仅作客观多因子量化研究与前瞻模拟盘记录，绝不连接券商实盘接口、不构成具体投资建议。数据哈希：{html.escape(str(dq.get("data_sha256")))}
  </footer>
</div>
<script>
function showTab(id, btn) {{
  document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  document.getElementById('tab-' + id).classList.add('active');
  btn.classList.add('active');
}}
function toggleTheme() {{
  const root = document.documentElement;
  root.setAttribute('data-theme', root.getAttribute('data-theme') === 'dark' ? 'light' : 'dark');
}}
</script>
</body>
</html>'''
