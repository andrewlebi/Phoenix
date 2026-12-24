import json
from collections import defaultdict
from datetime import timezone
from statistics import fmean

import plotly.graph_objects as go
import streamlit as st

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


def timeline(stories: list[dict]) -> go.Figure:
    daily = defaultdict(list)
    for story in stories:
        if story["date"]:
            daily[story["date"].astimezone(timezone.utc).date()].append(story["score"])
    days = sorted(daily)
    scores = [[s for s in daily[day] if s is not None] for day in days]
    chart = go.Figure()
    chart.add_bar(x=days, y=[len(daily[d]) for d in days], name="Stories",
                  marker_color="#5989b8", opacity=.65, width=60_000_000,
                  hovertemplate="%{y} stories<extra></extra>")
    if any(scores):
        chart.add_scatter(x=days, y=[fmean(s) if s else None for s in scores],
                          name="News tone", yaxis="y2", mode="markers",
                          marker=dict(size=10, color="#ffad70"), customdata=list(map(len, scores)),
                          hovertemplate="Tone %{y:.2f} · %{customdata} scored<extra></extra>")
    chart.update_layout(
        height=250, margin=dict(l=0, r=0, t=0, b=0), hovermode="x unified",
        legend=dict(orientation="h", y=1.16), xaxis=dict(type="date", tickformat="%b %d"),
        yaxis=dict(rangemode="tozero", tickformat="d", dtick=1 if len(stories) < 10 else None),
        yaxis2=dict(overlaying="y", side="right", range=[-1.1, 1.1], showgrid=False),
    )
    if len(days) <= 7:
        chart.update_xaxes(tickvals=days)
    return chart
