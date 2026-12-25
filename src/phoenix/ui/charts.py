import json
from collections import defaultdict
from datetime import date, timedelta, timezone
from html import escape
from statistics import fmean
from textwrap import shorten

# Plotly probes pandas.Series during validation, even while another thread imports pandas.
import pandas  # noqa: F401
import plotly.graph_objects as go
import streamlit as st

from phoenix.tools.sentiment import tone_label
from phoenix.ui.chat import SECURITIES


def price_chart(symbol: str) -> None:
    exchange = "AMEX" if symbol == "SPY" else SECURITIES[symbol][1]
    config = json.dumps({
        "symbol": f"{exchange}:{symbol}", "autosize": True, "interval": "D",
        "theme": "dark", "locale": "en", "timezone": "America/New_York",
        "allow_symbol_change": False, "hide_side_toolbar": True, "style": "3",
        "withdateranges": True, "save_image": False,
    })
    url = f"https://www.tradingview.com/symbols/{exchange}-{symbol}/"
    st.iframe(f"""<!doctype html>
    <html lang="en"><style>
      body,html {{height:100%;margin:0;font:13px system-ui;color:#bfccdc}}
      a {{color:#92caff;text-decoration:none}}
    </style><body>
    <div class="tradingview-widget-container" style="height:100%;width:100%">
      <div class="tradingview-widget-container__widget" style="height:calc(100% - 32px);width:100%"></div>
      <div class="tradingview-widget-copyright">
        <a href="{url}?utm_source=www.tradingview.com&amp;utm_medium=widget_new&amp;utm_campaign=advanced-chart"
           rel="noopener nofollow" target="_blank"><span class="blue-text">{symbol} chart</span></a>
        <span class="trademark"> by TradingView</span>
      </div>
      <script src="https://s3.tradingview.com/external-embedding/embed-widget-advanced-chart.js" async>
        {config}
      </script>
    </div></body></html>""", height=400, alt=f"{symbol} price chart by TradingView")


TONE_COLORS = {"Positive": "#53dfac", "Neutral": "#c4cad5", "Negative": "#ff8194"}


def timeline(stories: list[dict], start: date | None = None, end: date | None = None) -> go.Figure:
    daily = defaultdict(list)
    for story in stories:
        if story["date"]:
            daily[story["date"].astimezone(timezone.utc).date()].append(story)
    days = sorted(daily)
    means, colors, details = [], [], []
    for day in days:
        scored = [s for s in daily[day] if s["score"] is not None]
        mean = fmean(s["score"] for s in scored) if scored else None
        means.append(mean)
        colors.append(TONE_COLORS[tone_label(mean)] if mean is not None else "rgba(0,0,0,0)")
        titles = [escape(shorten(s["headline"], width=52, placeholder="…")) for s in scored[:3]]
        details.append([len(scored), len(daily[day]), "<br>".join(titles)])
    chart = go.Figure(go.Scatter(
        x=days, y=means, mode="lines+markers", connectgaps=False,
        fill="tozeroy" if None not in means else "none",
        fillgradient=dict(type="vertical", colorscale=[
            [0, "rgba(128,186,255,.16)"], [.5, "rgba(128,186,255,.02)"],
            [1, "rgba(128,186,255,.21)"],
        ], start=-1, stop=1),
        line=dict(color="#80baff", width=2.5),
        marker=dict(size=8, color=colors, line=dict(color="#000", width=2)),
        customdata=details,
        hovertemplate=("<b>%{x|%b %d, %Y} · %{y:+.2f}</b><br>"
                       "Stories scored: %{customdata[0]} of %{customdata[1]}<br>"
                       "%{customdata[2]}<extra></extra>"),
    ))
    chart.update_layout(
        clickmode="event+select", height=235, margin=dict(l=46, r=24, t=14, b=50), hovermode="x",
        paper_bgcolor="#000", plot_bgcolor="#000", font_color="#bdc6d3",
        hoverlabel=dict(bgcolor="#131821", font_color="#f2f5fa"),
        xaxis=dict(type="date", showgrid=False, nticks=5, fixedrange=True, automargin=True,
                   tickformat="%b %d" if start and end and (end-start).days < 90 else "%b %d\n%Y", showticklabels=True),
        yaxis=dict(range=[-1.06, 1.06], tickvals=[-1, -.5, 0, .5, 1],
                   ticktext=["−1", "−0.5", "0", "+0.5", "+1"], fixedrange=True,
                   automargin=True, zeroline=True, zerolinecolor="#727b88", gridcolor="#20232a"),
    )
    if start and end:
        chart.update_xaxes(range=[start - timedelta(days=1), end + timedelta(days=1)])
    return chart
