"""
Kairos — PDF of every trade in two 180-day backtests (Rs 15,000, 1 lot, a trade every day).

    python -m backtest.daily_pdf                # writes docs/kairos-180-day-backtest.pdf
    python -m backtest.daily_pdf --flat         # writes docs/kairos-flat-15000-backtest.pdf

Two exits on identical entries: sell at the next open, and +8% / -3% of the account.
Both windows are always printed: 1 Jan 2026, and the latest 180 days in the data.
--flat: the same Rs 15,000 in every trade since 2022 (strategy_lab.FLAT), no compounding.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from reportlab.graphics.shapes import Circle, Drawing, Line, PolyLine, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from backtest.strategy_lab import FLAT, LOT, load, run_overnight

CAPITAL, DAYS = 15000.0, 180
RULES = {"A": ("Sell at next open", None, None), "B": ("+8% target, 3% stop", 0.08, 0.03)}
INK, GREY, RULE = colors.HexColor("#191919"), colors.HexColor("#666666"), colors.HexColor("#dddddd")
SERIES = {"A": colors.HexColor("#257de0"), "B": colors.HexColor("#f47230")}
WIDTH = A4[0] - 30 * mm

BODY = ParagraphStyle("b", fontName="Helvetica", fontSize=9.5, leading=13.5, textColor=INK, spaceAfter=5)
NOTE = ParagraphStyle("n", parent=BODY, fontSize=8, leading=11, textColor=GREY)
H1 = ParagraphStyle("h1", parent=BODY, fontName="Helvetica-Bold", fontSize=19, leading=23, spaceAfter=4)
H2 = ParagraphStyle("h2", parent=BODY, fontName="Helvetica-Bold", fontSize=12.5, leading=16, spaceBefore=9, spaceAfter=4)


def nice(day):
    return pd.Timestamp(day).strftime("%d %b %Y")


def grid(rows, widths, left=1, size=8.5, pad=3, extra=()):
    """Plain table: bold header, hairlines, first `left` columns left-aligned."""
    t = Table(rows, colWidths=[w * WIDTH / sum(widths) for w in widths], repeatRows=1)
    t.setStyle(TableStyle([
        ("FONT", (0, 0), (-1, -1), "Helvetica", size), ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", size),
        ("TEXTCOLOR", (0, 0), (-1, -1), INK), ("ALIGN", (left, 0), (-1, -1), "RIGHT"),
        ("LINEBELOW", (0, 0), (-1, 0), 0.8, INK), ("LINEBELOW", (0, 1), (-1, -1), 0.3, RULE),
        ("TOPPADDING", (0, 0), (-1, -1), pad), ("BOTTOMPADDING", (0, 0), (-1, -1), pad), *extra]))
    return t


def chart(runs, start):
    """Account balance after every trade, both exits on one axis."""
    w, h, x0, y0, right = WIDTH, 128, 38, 18, 88
    d = Drawing(w, h)
    top = max(r.equity.max() for r in runs.values())
    step = next(s for s in (5000, 10000, 20000, 25000, 50000, 100000) if top / s <= 5)
    top = step * np.ceil(top / step)
    X = lambda day: x0 + (w - x0 - right) * (pd.Timestamp(day) - pd.Timestamp(start)).days / DAYS  # noqa: E731
    Y = lambda v: y0 + (h - y0 - 8) * v / top  # noqa: E731
    for v in np.arange(0, top + 1, step):
        d.add(Line(x0, Y(v), w - right, Y(v), strokeColor=RULE, strokeWidth=0.5))
        d.add(String(x0 - 4, Y(v) - 3, f"{v:,.0f}", fontSize=7, fillColor=GREY, textAnchor="end"))
    d.add(Line(x0, Y(CAPITAL), w - right, Y(CAPITAL), strokeColor=GREY, strokeWidth=0.8, strokeDashArray=(6, 4)))
    for m in pd.date_range(start, periods=7, freq="MS"):
        if X(m) <= w - right:
            d.add(String(X(m), 5, f"{m:%b}", fontSize=7, fillColor=GREY))
    ends = {k: Y(r.equity.iloc[-1]) for k, r in runs.items()}
    if abs(ends["A"] - ends["B"]) < 20:  # keep the two end labels apart
        hi = max(ends, key=ends.get)
        mid = max(sum(ends.values()) / 2, y0 + 10)
        ends = {k: mid + (10 if k == hi else -10) for k in ends}
    for k, r in runs.items():
        pts = [X(start), Y(CAPITAL)]
        for day, eq in zip(r.sold, r.equity):
            pts += [X(day), Y(eq)]
        d.add(PolyLine(pts, strokeColor=SERIES[k], strokeWidth=1.6, strokeLineJoin=1, strokeLineCap=1))
        d.add(Circle(pts[-2], pts[-1], 3.2, fillColor=SERIES[k], strokeColor=colors.white, strokeWidth=1.2))
        d.add(Circle(w - right + 11, ends[k] + 1, 2.6, fillColor=SERIES[k], strokeColor=None))
        d.add(String(w - right + 17, ends[k] + 2, f"{k}: Rs {r.equity.iloc[-1]:,.0f}", fontSize=8, fillColor=INK))
        d.add(String(w - right + 17, ends[k] - 6, "next open" if k == "A" else "+8% / -3%", fontSize=6.5, fillColor=GREY))
    return d


def ledger(df, sessions, start):
    """One row per trading day, including days with nothing to buy."""
    by_day = {r.day: r for r in df.itertuples()}
    rows = [["Day", "Bought", "Sold", "Option", "Expiry", "Buy", "Sell", "Sold at", "P&L Rs", "% acct", "Balance Rs"]]
    for day in sessions:
        n, r = (pd.Timestamp(day) - pd.Timestamp(start)).days + 1, by_day.get(day)
        if r is None:
            rows.append([n, f"{pd.Timestamp(day):%d %b}", "-", "no option to buy at Rs 10-100", "", "", "", "no trade", "0", "0.0%", ""])
            continue
        rows.append([n, f"{pd.Timestamp(day):%d %b}", f"{pd.Timestamp(r.sold):%d %b}", f"{r.strike:.0f} {r.opt}",
                     f"{pd.Timestamp(r.expiry):%d %b}", f"{r.entry:.2f}", f"{r.exit:.2f}", r.why,
                     f"{r.pnl:+,.0f}", f"{100 * r.pnl / (r.equity - r.pnl):+.1f}%", f"{r.equity:,.0f}"])
    return grid(rows, [.6, .95, .95, 1.25, .95, .95, .95, 1.15, 1.2, 1, 1.35], left=5, size=7.5, pad=1.6,
                extra=[("ALIGN", (7, 0), (7, -1), "LEFT")])


def save(out, title, story, newest):
    def footer(c, doc):
        c.setFont("Helvetica", 7.5)
        c.setFillColor(GREY)
        c.drawString(15 * mm, 9 * mm, f"Kairos backtest. Data: NSE F&O bhavcopy to {nice(newest)}. Past results, not advice.")
        c.drawRightString(A4[0] - 15 * mm, 9 * mm, f"Page {doc.page}")

    Path(out).parent.mkdir(parents=True, exist_ok=True)
    SimpleDocTemplate(str(out), pagesize=A4, leftMargin=15 * mm, rightMargin=15 * mm, topMargin=13 * mm, bottomMargin=16 * mm,
                      title=title, author="Kairos").build(story, onFirstPage=footer, onLaterPages=footer)


def profit_chart(total):
    """Running profit, one line."""
    w, h, x0, y0, right = WIDTH, 165, 46, 18, 62
    d, n = Drawing(w, h), len(total)
    top = 100000 * np.ceil(total.max() / 100000)
    X = lambda i: x0 + (w - x0 - right) * i / n  # noqa: E731
    Y = lambda v: y0 + (h - y0 - 8) * v / top  # noqa: E731
    for v in np.arange(0, top + 1, 100000):
        d.add(Line(x0, Y(v), w - right, Y(v), strokeColor=RULE, strokeWidth=0.5))
        d.add(String(x0 - 4, Y(v) - 3, f"{v:,.0f}", fontSize=7, fillColor=GREY, textAnchor="end"))
    years = total.index.str[:4]
    for y in sorted(set(years)):
        d.add(String(X(int(np.argmax(years == y))), 5, y, fontSize=7, fillColor=GREY))
    pts = [X(0), Y(0)]
    for i, v in enumerate(total, 1):
        pts += [X(i), Y(v)]
    d.add(PolyLine(pts, strokeColor=SERIES["A"], strokeWidth=1.6, strokeLineJoin=1, strokeLineCap=1))
    d.add(Circle(pts[-2], pts[-1], 3.2, fillColor=SERIES["A"], strokeColor=colors.white, strokeWidth=1.2))
    d.add(String(pts[-2] + 8, pts[-1] - 3, f"Rs {total.iloc[-1]:,.0f}", fontSize=8, fillColor=INK))
    return d


def build_flat(out):
    daily, bars, chains, dte = load()
    cash, newest = FLAT["budget"], max(chains)
    df = run_overnight(daily, bars, chains, dte, **FLAT)
    sessions = sorted(chains)[:-1]
    day = df.set_index("day").pnl.reindex(sessions).fillna(0.0)  # days without a trade earn 0
    total = day.cumsum()
    pct = lambda rs: f"{100 * rs / cash:+.1f}%"  # noqa: E731
    best5 = day.sum() - df.pnl.nlargest(5).sum()
    half = 123  # trading days in 180 calendar days
    six = day.rolling(half).sum().dropna()
    dips = np.array([min(0.0, day.values[i:i + half].cumsum().min()) for i in range(len(day) - half + 1)])
    fall = (total.cummax().clip(lower=0) - total).max()

    rows = [["Year", "Trading days", "Trades", "Won", "Profit Rs", "Average per day Rs", "% of Rs 15,000 per day"]]
    for y, g in [*day.groupby(day.index.str[:4]), ("All", day)]:
        t = df if y == "All" else df[df.day.str[:4] == y]
        rows.append([y, len(g), len(t), f"{100 * (t.pnl > 0).mean():.0f}%", f"{g.sum():+,.0f}", f"{g.mean():+,.0f}", pct(g.mean())])
    story = [Paragraph("Rs 15,000 in every trade: backtest since 2022", H1),
             Paragraph("The same Rs 15,000 is used each time. Profits are set aside and losses are topped up. "
                       "Real NSE option prices, after brokerage, taxes and slippage.", BODY),
             grid(rows, [.7, 1.2, .8, .7, 1.2, 1.5, 1.8], extra=[("FONT", (0, -1), (-1, -1), "Helvetica-Bold", 8.5)]),
             Paragraph("Total profit (Rs)", H2), profit_chart(total),
             Paragraph("The formula", H2)]
    story += [Paragraph(t, BODY) for t in (
        f"<b>Just before 15:30:</b> NIFTY in the top 30% of its day range: buy a call. Bottom 30%: buy a put. "
        f"In the middle 40%: no trade ({len(sessions) - len(df)} of {len(sessions)} days).",
        f"<b>Option:</b> second-nearest weekly expiry, the most expensive strike costing Rs {FLAT['max_premium']:.0f} or less, "
        "as many lots as Rs 15,000 buys (almost always 2).",
        "<b>Exit:</b> sell at the next open, win or lose.")]
    w, lo = df.pnl[df.pnl > 0], df.pnl[df.pnl <= 0]
    facts = [["What to expect", ""],
             ["Average per trading day", f"Rs {day.mean():,.0f} ({pct(day.mean())})"],
             ["Same, without the 5 best trades in 5 years", f"Rs {best5 / len(day):,.0f} ({pct(best5 / len(day))})"],
             ["Same, if each order fills 1 point worse", f"Rs {(day.sum() - 2 * df.qty.sum()) / len(day):,.0f} "
                                                        f"({pct((day.sum() - 2 * df.qty.sum()) / len(day))})"],
             ["Days that made 3% or more", f"{100 * (day >= .03 * cash).mean():.0f}% of trading days"],
             ["Average win / average loss", f"Rs {w.mean():+,.0f} / Rs {lo.mean():+,.0f}"],
             ["Best / worst trade", f"Rs {w.max():+,.0f} / Rs {lo.min():+,.0f}"],
             ["Worst losing stretch", f"Rs {-fall:,.0f}"],
             ["Months in profit", f"{100 * (day.groupby(day.index.str[:7]).sum() > 0).mean():.0f}%"],
             ["Any 180 days: in profit", f"{100 * (six > 0).mean():.0f}% of start dates"],
             ["Any 180 days: averaged 3% a day or more", f"{100 * (six / half >= .03 * cash).mean():.0f}% of start dates"],
             ["Any 180 days: middle result (worst, best)", f"Rs {six.median():+,.0f} ({six.min():+,.0f}, {six.max():+,.0f})"],
             ["Cash needed to never miss a trade in 180 days", f"Rs 30,000: {100 * (dips >= -15000).mean():.0f}% of start dates; "
                                                           f"Rs 60,000: {100 * (dips >= -45000).mean():.0f}%"]]
    story += [Spacer(1, 6), KeepTogether([grid(facts, [1.5, 1.6], size=8.5, pad=2.6)]), Spacer(1, 8), Paragraph("Limits of this test", H2)]
    story += [Paragraph(t, BODY) for t in (
        "3% is an average over all days, made mostly by a few large overnight moves. It is not a daily income.",
        "This is the best of more than 900 variations tested on this same data, so expect less from live trading. Choosing the "
        "formula each year from earlier years only, without looking ahead, averaged about 2% a day over 2023-2026.",
        "The whole price of the option can be lost in one night. No stop works while the market is closed.",
        "Opening prices are the first trade of the day. After a large gap a real sale can be far from it.")]
    led = [["Bought", "Sold", "Option", "Expiry", "Qty", "Buy", "Sell", "P&L Rs", "% of 15,000", "Total profit Rs"]]
    for r, tot in zip(df.itertuples(), df.pnl.cumsum()):
        led.append([nice(r.day), nice(r.sold), f"{r.strike:.0f} {r.opt}", nice(r.expiry), r.qty, f"{r.entry:.2f}", f"{r.exit:.2f}",
                    f"{r.pnl:+,.0f}", pct(r.pnl), f"{tot:,.0f}"])
    story += [Paragraph("Every trade", H2),
              grid(led, [1.25, 1.25, 1.05, 1.25, .5, .8, .8, 1, 1.1, 1.3], left=4, size=7.5, pad=1.6)]
    save(out, "Rs 15,000 in every trade: backtest since 2022", story, newest)
    for r in rows + facts:
        print(*r, sep="  ")
    print("saved", out)


def build(out):
    daily, bars, chains, dte = load()
    newest = max(chains)

    def run(start, rule):
        stop = str((pd.Timestamp(start) + pd.Timedelta(days=DAYS)).date())
        part = {d: c for d, c in chains.items() if start <= d <= stop}
        df = run_overnight(daily, bars, part, dte, qty=LOT, every_day=True, capital=CAPITAL, target=rule[1], stop=rule[2])
        return df, sorted(part)[:-1]  # the last session only sells

    windows = ["2026-01-01", str((pd.Timestamp(newest) - pd.Timedelta(days=DAYS)).date())]
    runs, sessions = {}, {}
    for s in windows:
        runs[s] = {}
        for k, rule in RULES.items():
            runs[s][k], sessions[s] = run(s, rule)
    last_sale = {s: max(r.sold.max() for r in runs[s].values()) for s in windows}
    label = {s: f"{nice(s)} to {nice(last_sale[s])}" for s in windows}

    story = [Paragraph("180-day NIFTY option backtest", H1),
             Paragraph(f"Start Rs {CAPITAL:,.0f}. One trade every trading day, 1 lot ({LOT} qty), real NSE option prices, "
                       "after brokerage, taxes and slippage. The same entries are sold in two ways: "
                       "<b>A</b> at the next morning's open, or <b>B</b> at +8% of the account or a 3% stop.", BODY)]
    rows = [["180 days", "Exit", "Final Rs", "Profit Rs", "Trades", "Won", "Best trade", "Worst trade", "Lowest Rs"]]
    for s in windows:
        for k, r in runs[s].items():
            f = r.equity.iloc[-1]
            rows.append([label[s] if k == "A" else "", f"{k}: {RULES[k][0]}", f"{f:,.0f}", f"{f - CAPITAL:+,.0f}", len(r),
                         f"{100 * (r.pnl > 0).mean():.0f}%", f"{r.pnl.max():+,.0f}", f"{r.pnl.min():+,.0f}",
                         f"{min(CAPITAL, r.equity.min()):,.0f}"])
    story += [Paragraph("Final result", H2),
              grid(rows, [2.75, 2.1, 1, 1.1, .75, .6, 1.15, 1.15, 1], left=2, size=8, extra=[("FONT", (2, 1), (3, -1), "Helvetica-Bold", 8)])]

    a = runs[windows[0]]["A"]
    big, rest = a.loc[a.pnl.idxmax()], a.pnl.sum() - a.pnl.max()
    story += [Spacer(1, 5), Paragraph(
        f"<b>One trade decides the first window.</b> The {big.strike:.0f} {big.opt} bought on {nice(big.day)} at Rs {big.entry:.2f} "
        f"sold at Rs {big.exit:.2f} the next morning, when NIFTY opened {big.spot_pts:,.0f} points in its favour. "
        f"It made Rs {big.pnl:,.0f}. All {len(a) - 1} other trades of exit A in that window add up to Rs {rest:+,.0f}.", BODY)]
    for s in windows:
        story += [KeepTogether([Paragraph(f"Account balance, {label[s]} (Rs; dashed line = Rs 15,000)", H2), chart(runs[s], s)])]
    story += [KeepTogether([Paragraph("Limits of this test", H2), *[Paragraph(t, BODY) for t in (
        "The formula was the best of many tried on 2022-2025 data, so live results should be expected to be weaker. "
        "It is not a forecast, and the account can lose nearly everything.",
        "Entries use the last traded price of the day. A real order must be placed minutes earlier, at a slightly different price.",
        "Opening prices are the first trade of the day. After a large gap a real sale can be far from it.",
        "When target and stop are both touched on one day, hourly NIFTY data decides which came first; if it cannot, the stop is counted.",
    )]])]
    story.append(PageBreak())

    # ---- formula, goal check, history
    story += [Paragraph("The formula", H2)]
    for t in ("<b>When:</b> just before the 15:30 close, every trading day.",
              "<b>Call or put:</b> NIFTY in the top 20% of its day range: buy a call. Bottom 20%: buy a put. "
              "In between: call if NIFTY is above yesterday's close, put if below.",
              "<b>Which option:</b> second-nearest weekly expiry, the most expensive strike costing Rs 100 or less "
              "(cheaper if the account is small). 1 lot.",
              "<b>Exit A:</b> sell at the next open, win or lose.",
              "<b>Exit B:</b> from the next open, take profit at +8% of the account or stop out at -3%, both after costs; "
              "if neither is hit, sell at that day's close."):
        story.append(Paragraph(t, BODY))

    story += [Paragraph("Did it make 6 to 8% every day?", H2), Paragraph(
        f"No. Rs 15,000 growing 6% a day for {len(sessions[windows[0]])} trading days would be "
        f"Rs {CAPITAL * 1.06 ** len(sessions[windows[0]]) / 1e7:,.1f} crore. The table shows what the trades did. "
        "A 3% stop limits losses only while the market is open: after an overnight gap the sale happens at the open price, "
        "so some losses are larger.", BODY)]
    rows = [["180 days", "Exit", "Avg growth", "Days +6% up", "Losing days", "Lost over 3.5%", "Worst day"]]
    for s in windows:
        for k, r in runs[s].items():
            pct = 100 * r.pnl / (r.equity - r.pnl)
            rows.append([label[s] if k == "A" else "", f"{k}: {RULES[k][0]}",
                         f"{100 * ((r.equity.iloc[-1] / CAPITAL) ** (1 / len(r)) - 1):+.2f}%", f"{(pct >= 6).sum()} of {len(r)}",
                         f"{(r.pnl <= 0).sum()}", f"{(pct < -3.5).sum()}", f"{pct.min():.1f}%"])
    story.append(grid(rows, [2.75, 2.1, 1.15, 1.25, 1.2, 1.4, 1.1], left=2, size=8))

    story += [Paragraph("Balance at the end of each month (Rs)", H2)]
    for s in windows:
        m = {k: r.groupby(r.sold.str[:7]).equity.last() for k, r in runs[s].items()}
        months = sorted(set(m["A"].index) | set(m["B"].index))
        story += [grid([[label[s], *(f"{pd.Timestamp(x + '-01'):%b}" for x in months)],
                        *[[f"{k}: {RULES[k][0]}", *(f"{m[k].get(x, np.nan):,.0f}" for x in months)] for k in RULES]],
                       [2.8, *[1] * len(months)], size=8), Spacer(1, 6)]

    rows, finals = [["Started", *(f"{k}: {RULES[k][0]}" for k in RULES), ""]], {k: [] for k in RULES}
    for start in pd.date_range(min(chains)[:7] + "-01", newest, freq="6MS"):
        s, row = str(start.date()), [f"{start:%d %b %Y}"]
        for k, rule in RULES.items():
            f = run(s, rule)[0].equity.iloc[-1]
            finals[k].append(f)
            row.append(f"{f:,.0f}")
        rows.append([*row, "still running" if start + pd.Timedelta(days=DAYS) > pd.Timestamp(newest) else ""])
    up = {k: sum(f > CAPITAL for f in v) for k, v in finals.items()}
    story += [KeepTogether([Paragraph("Same test from every January and July since 2022", H2), Paragraph(
        f"Rs 15,000 restarted each time, balance after 180 days. A finished in profit {up['A']} of {len(finals['A'])} times, "
        f"B {up['B']} of {len(finals['B'])}.", BODY), grid(rows, [1.4, 1.6, 1.8, 1.2], size=8, pad=2)])]

    for s in windows:
        for k in RULES:
            r = runs[s][k]
            story += [PageBreak(), Paragraph(f"Every trade, exit {k} ({RULES[k][0]})", H2), Paragraph(
                f"{label[s]}. Rs {CAPITAL:,.0f} became <b>Rs {r.equity.iloc[-1]:,.0f}</b> in {len(r)} trades.", BODY),
                ledger(r, sessions[s], s), Spacer(1, 4), Paragraph(
                "Day = calendar day since the start. Sold at: open = next open; target / stop = level hit during the day; gap up / gap down = "
                "the open was already past the level; close = neither hit. P&amp;L is after all charges and slippage.", NOTE)]

    save(out, "180-day NIFTY option backtest", story, newest)
    for s in windows:
        for k, r in runs[s].items():
            assert abs(CAPITAL + r.pnl.sum() - r.equity.iloc[-1]) < 0.01
            print(f"{label[s]}  {k}  Rs {r.equity.iloc[-1]:,.0f}  ({len(r)} trades)")
    print("saved", out)


if __name__ == "__main__":
    if "--flat" in sys.argv:
        build_flat("docs/kairos-flat-15000-backtest.pdf")
    else:
        build("docs/kairos-180-day-backtest.pdf")
