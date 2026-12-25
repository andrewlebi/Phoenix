from datetime import datetime


SENATE = "Phoenix · Senate Banking Committee"
BASE = "https://www.banking.senate.gov/newsroom/"
NVDA_RELEASES = {
    BASE + "majority/senate-banking-committee-calls-next-set-of-witnesses-in-u-s-export-controls-oversight-hearing-series/": (
        "2026-12-17T15:39:00+00:00",
        "Senate Banking Committee invites NVIDIA board members to testify on export controls",
    ),
    BASE + "minority/warren-questioning-of-commerce-secretary-howard-lutnick/": (
        "2026-12-17T20:08:52+00:00",
        "Senator Warren questions Commerce Secretary Lutnick about enforcement of NVIDIA chip export restrictions",
    ),
    BASE + "minority/warren-questioning-of-nvidia-ceo-jensen-huang/": (
        "2026-12-03T15:47:55+00:00",
        "NVIDIA CEO Jensen Huang answers Senate questions about possible chip diversion to China",
    ),
    BASE + "minority/us-senators-want-to-see-nvidias-internal-investigation-of-ceos-misconduct/": (
        "2026-12-03T15:54:35+00:00",
        "Senate Banking Democrats request NVIDIA’s internal review of its CEO from the board",
    ),
}


def senate_briefs() -> list[tuple[str, dict]]:
    return [("NVDA", {"headline": title, "publisher": SENATE, "url": url,
                      "published_at": datetime.fromisoformat(published)})
            for url, (published, title) in NVDA_RELEASES.items()]
