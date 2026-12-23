import re

from training.labels import LABELS


EXAMPLES = {
    "earnings_guidance": [
        "Printer maker swings to a profit",
        "Quarterly sales slip at Northbay Foods",
        "Loss narrows for regional airline",
        "Retailer lifts outlook for the year",
        "Weak demand hits annual earnings",
        "Cloud unit posts first operating profit",
        "Revenue falls short at chip designer",
        "Steelmaker withdraws forecast",
    ],
    "leadership_insiders": [
        "Cedar Rail appoints new chief",
        "Finance director quits after ten years",
        "Board names interim CEO",
        "Chief operating officer retires in June",
        "Founder hands control to deputy",
        "Chair steps aside at battery supplier",
        "Hospital group names its next president",
        "Retail chief returns after illness",
        "Chief scientist joins rival",
        "Software firm loses two top executives",
        "Head of hardware division departs",
        "Logistics chief takes a sabbatical",
        "CEO leaves the board",
        "Insider buys shares in lender",
        "Director sells part of stake",
        "Drugmaker replaces research head",
    ],
    "general_news": [
        "Rail operator restores service after outage",
        "Phone maker recalls faulty chargers",
        "Factory resumes production",
        "Service disruption strands airline customers",
        "Streaming platform passes a million subscribers",
        "Parcel carrier closes sorting hub",
        "Furniture chain cuts hundreds of jobs",
        "Security flaw exposes customer details",
        "Manufacturer orders safety inspection",
        "Shortage delays deliveries at carmaker",
        "Retailer changes staff scheduling policy",
        "Customer complaints mount at online bank",
        "Cloud storage service suffers downtime",
        "Publisher marks ten years in business",
        "Appliance supplier extends warranty",
        "Food distributor faces truck shortage",
        "Repair costs rise at shipping company",
        "Radio network shuts regional offices",
        "Mobile payment service sets usage record",
        "Staff walk out at packaging plant",
        "Insurer moves headquarters to Chicago",
        "Search engine apologizes for service failure",
        "Charity criticizes retailer over waste",
        "Game publisher postpones deliveries",
    ],
    "product_launch": [
        "Watchmaker debuts fitness tracker",
        "Airline adds flights to Denver",
        "New editing tool reaches stores",
        "Lender rolls out mobile banking",
    ],
    "deals_partnerships": [
        "Two retailers form joint venture",
        "Satellite operator teams up with broadcaster",
        "Bank agrees to take over rival",
        "Hospital chain signs supply contract",
    ],
    "capital_actions": [
        "Lender raises dividend after strong results",
        "Oil producer cuts quarterly payout",
        "Rail company approves share split",
        "Board authorizes new repurchase program",
    ],
}


def augment(splits: dict) -> list[dict]:
    rows = [
        row for row in splits["train"]
        if not (row["weak_label"] == "earnings_guidance"
                and re.search(r"dividend|payout", row["headline"], re.I))
    ]
    seen = {" ".join(row["headline"].casefold().split()) for split in splits.values() for row in split}
    for label, headlines in EXAMPLES.items():
        for index, title in enumerate(headlines):
            key = " ".join(title.casefold().split())
            if key in seen:
                raise ValueError("Synthetic example overlaps an existing headline.")
            seen.add(key)
            identifier = f"phoenix-synthetic-{label}-{index}"
            rows.append({
                "id": identifier, "headline": title, "label_id": LABELS.index(label),
                "weak_label": label, "label_source": "assistant_synthetic_v1",
                "group_id": identifier, "synthetic": True, "split": "train",
            })
    return rows
