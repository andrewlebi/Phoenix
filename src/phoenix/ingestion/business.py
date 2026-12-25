from datetime import datetime

from phoenix.ingestion.feeds import WIRE


TECH = "Phoenix · Techdirt"
LSE = "LSE Business Review"
INDEX = "Phoenix · Index updates"
LSE_URL = ("https://blogs.lse.ac.uk/businessreview/2026/11/13/"
           "the-market-and-social-price-of-ceo-indiscretions-go-beyond-jensen-huang-and-nvidia/")
LSE_CREDIT = "Chirantan Chatterjee · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)"

BRIEFS = (
    ("NVDA", "2026-11-23T19:11:40Z", "2026/11/23/nvidia-buckles-to-trump-pressure-reinstates-horny-still-potentially-compromised-ceo",
     "NVIDIA reinstates Jensen Huang as CEO"),
    ("NVDA", "2026-11-19T13:24:00Z", "2026/11/19/nvidia-and-the-trump-administration-begin-investigating-themselves-in-wake-of-blossoming-scandal",
     "NVIDIA faces multiple investigations"),
    ("NVDA", "2026-11-14T03:39:00Z", "2026/11/13/dlss-5-got-faster-leaner-more-subtle-for-hogwarts-legacy",
     "NVIDIA reports faster DLSS 5 rendering since its initial demonstration"),
    ("NVDA", "2026-04-11T02:39:00Z", "2026/04/10/nvidias-dlss-5-demo-video-briefly-taken-down-because-youtubes-take-down-process-sucks",
     "YouTube temporarily removes NVIDIA's DLSS 5 product demonstration"),
    ("MSFT", "2026-09-29T02:55:02Z", "2026/09/28/more-xbox-layoffs-they-promised-wouldnt-happen-after-acquisition-blitz",
     "Microsoft makes further job cuts at Xbox following acquisitions"),
    ("MSFT", "2026-09-12T02:39:00Z", "2026/09/11/microsoft-slaps-hours-limits-on-xbox-game-pass-cloud-gaming",
     "Microsoft limits cloud gaming hours on Xbox Game Pass"),
    ("MSFT", "2026-08-05T22:28:00Z", "2026/08/05/anthropics-new-ai-model-can-identify-more-software-bugs-than-ever-microsoft-is-struggling-to-fix-them-fast-enough",
     "Microsoft struggles to patch software flaws as quickly as Anthropic's model finds them"),
    ("MSFT", "2026-07-11T02:39:00Z", "2026/07/10/xbox-lays-off-20-of-staff-cut-studios-largely-impacting-acquired-devs-it-promised-it-wouldnt-layoff",
     "Microsoft cuts Xbox jobs as some studios move toward independence"),
    ("MSFT", "2026-06-17T02:55:00Z", "2026/06/16/xbox-a-mess-moving-back-to-exclusivity-deals-the-layoffs-microsoft-promised-wouldnt-happen",
     "Microsoft revisits exclusive games in Xbox strategy shift"),
    ("AAPL", "2026-11-20T23:02:00Z", "2026/11/20/tech-companies-are-trying-to-shift-the-entire-concept-of-privacy-again",
     "Apple Watch audio transcription raises privacy concerns"),
)


def business_records() -> list[tuple[str, dict]]:
    rows = [(symbol, TECH, stamp, f"https://www.techdirt.com/{path}/", title)
            for symbol, stamp, path, title in BRIEFS]
    rows.extend([
        ("SPY", INDEX, "2026-12-04T22:59:00Z",
         "https://www.prnewswire.com/news-releases/cheniere-energy-and-roivant-sciences-set-to-join-sp-500-others-to-join-sp-midcap-400-and-sp-smallcap-600-302958354.html",
         "S&P announces Cheniere Energy and Roivant Sciences will join the S&P 500 tracked by SPY on December 21"),
        ("QQQ", INDEX, "2026-12-12T01:00:00Z",
         "https://www.nasdaq.com/press-release/nasdaq-announces-annual-reconstitution-nasdaq-100-indexr-2026-12-12",
         "Nasdaq announces five additions to the Nasdaq-100 tracked by QQQ, effective December 21"),
        ("NVDA", LSE, "2026-11-13T11:37:05Z", LSE_URL,
         "The market and social price of CEO indiscretions go beyond Jensen Huang and Nvidia"),
        ("JPM", WIRE, "2026-12-09T12:16:21.683087Z",
         "https://capitaldatawire.com/stories/jpmorgan-chase-preferred-dividend-yield-at-6-88-shares-fall",
         "JPMorgan Chase Preferred Dividend Yield at 6.88%, Shares Fall"),
        ("JPM", WIRE, "2026-12-23T11:58:45.433655Z",
         "https://capitaldatawire.com/stories/jpmorgan-preferred-shares-yield-6-98-dividend-steady-at-1-4375",
         "JPMorgan Preferred Shares Yield 6.98%, Dividend Steady"),
    ])
    return [(symbol, dict(publisher=publisher, url=url, headline=title,
                          published_at=datetime.fromisoformat(stamp)))
            for symbol, publisher, stamp, url, title in rows]
