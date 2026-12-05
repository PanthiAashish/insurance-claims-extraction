"""Create evidence-backed external-label drafts; never mark them reviewed."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import re

from dateutil import parser as date_parser
import pyarrow.parquet as pq

from start_external_annotations import blank_reference
from extraction_utils import schema_errors, write_json


DATE_PATTERN = re.compile(
    r"\b\d{4}-\d{2}-\d{2}\b|"
    r"\b(?:January|February|March|April|May|June|July|August|September|October|November|December) "
    r"\d{1,2}(?:st|nd|rd|th)?,? \d{4}\b",
    re.I,
)
ADDRESS_PATTERN = re.compile(
    r"\b\d+ SYN-Street-\d+(?:,? SYN-City-\d+)?(?:,? KRP-\d+ \d+)?(?:,? SYN-Country)?",
    re.I,
)
BUILDING_PATTERN = re.compile(
    r"\b(?:home|house|flat|building|dwelling|residence|property|roof|wall|window|door|floor|utility room)\b",
    re.I,
)


def date_excerpt(text: str, expected: str) -> str | None:
    for match in DATE_PATTERN.finditer(text):
        try:
            parsed = date_parser.parse(match.group()).date().isoformat()
        except (ValueError, OverflowError):
            continue
        if parsed == expected:
            return match.group()
    return None


def nearest_excerpt(text: str, patterns: list[str]) -> str | None:
    for pattern in patterns:
        match = re.search(pattern, text, re.I)
        if match:
            return match.group()
    return None


def draft(candidate: dict, source: dict) -> dict:
    text = candidate["claim_text"]
    claim = source["data"]["claim"]
    policy = source["data"]["policy"]
    truth = blank_reference()
    support: dict[str, str] = {}
    notes = []

    def put(path: str, value, quote: str | None) -> None:
        if value is None or not quote:
            return
        parent = truth
        segments = path.split(".")
        for key in segments[:-1]:
            parent = parent[int(key)] if key.isdigit() else parent[key]
        parent[segments[-1]] = value
        support[path] = quote

    for field, value in (("claim_id", claim["claimId"]), ("reported_by", claim["claimant"])):
        if value and value.casefold() in text.casefold():
            put(f"header.{field}", value, text[text.casefold().find(value.casefold()):][:len(value)])

    loss_date = claim["dateOfLoss"].date().isoformat() if claim["dateOfLoss"] else None
    report_date = claim["dateOfReported"].date().isoformat() if claim["dateOfReported"] else None
    if loss_date:
        put("header.incident_date", loss_date, date_excerpt(text, loss_date))
    if report_date:
        # A matching date alone could be the loss date. Require notice context.
        for match in DATE_PATTERN.finditer(text):
            if date_parser.parse(match.group()).date().isoformat() != report_date:
                continue
            before = text[max(0, match.start() - 65):match.start()].lower()
            after = text[match.end():match.end() + 15].lower()
            notice = bool(re.search(
                r"(?:report(?:ing)? (?:this loss|it)(?: on| today,?)?|"
                r"submitting this notice today,?|date:)\s*$", before,
            ))
            header = match.start() < 30 and bool(re.match(r"\s*to\b", after))
            if notice or header:
                put("header.report_date", report_date, match.group())
                break

    policy_match = re.search(r"\bPZ-PBI-\d{9}\b", text)
    policy_number = policy_match.group() if policy_match else None
    if policy_number:
        truth["policy_details"] = {
            "policy_number": None, "policyholder_name": None, "coverage_type": None,
            "effective_date": None, "expiration_date": None,
        }
        put("policy_details.policy_number", policy_number, policy_match.group())
        if policy_number != policy["policyId"]:
            notes.append("Narrative policy ID differs from source structured ID; narrative governs; check manually.")
        ownership = nearest_excerpt(text, [
            r"\bmy policy\b", r"\bmy insurance policy\b", r"\bI am the policyholder\b",
            r"\bI(?:'m| am) the policyholder\b", r"\bunder my policy\b",
            r"\bholding policy\b",
        ])
        if ownership and truth["header"]["reported_by"]:
            put("policy_details.policyholder_name", claim["claimant"], ownership)
        coverage = nearest_excerpt(text, [r"\bproperty insurance\b", r"\bbuilding insurance\b", r"\bproperty coverage\b"])
        put("policy_details.coverage_type", "Property", coverage)
    elif re.search(r"\b(?:my|our) (?:insurance )?policy\b", text, re.I):
        truth["policy_details"] = {
            "policy_number": None, "policyholder_name": None, "coverage_type": None,
            "effective_date": None, "expiration_date": None,
        }

    building = BUILDING_PATTERN.search(text)
    if building:
        truth["insured_objects"] = [{
            "object_id": None, "object_type": "Building", "make_model": None,
            "year": None, "location_address": None, "estimated_value": None,
        }]
        support["insured_objects.0.object_type"] = building.group()
        subject = claim["damagedItems"][0]["insuredSubject"] if claim["damagedItems"] else None
        if subject:
            mention = re.search(r"\b" + re.escape(subject) + r"\b", text, re.I)
            if mention:
                put("insured_objects.0.make_model", subject, mention.group())
        source_address = policy["coverage"]["insuredLocation"]
        addresses = list(ADDRESS_PATTERN.finditer(text))
        for address in addresses:
            if address.group().split(",")[0].casefold() == source_address.split(",")[0].casefold():
                put("insured_objects.0.location_address", address.group(), address.group())
                break

    source_event = claim["lossEvent"]
    event_rules = {
        "Fire": (r"\bfire\b|\bflames?\b", "house_fire"),
        "Storm": (r"\bstorm\b|\bthunderstorm\b|\bwindstorm\b", "storm_damage"),
        "Burglary": (r"\bburglary\b|\bbreak-in\b|\bbroke into\b", "theft_burglary"),
        "Vandalism": (r"\bvandalism\b|\bvandali[sz]ed\b", "vandalism"),
    }
    if source_event in event_rules:
        pattern, category = event_rules[source_event]
        quote = nearest_excerpt(text, [pattern])
        if source_event == "Fire" and quote:
            electrical = nearest_excerpt(text, [
                r"\b(?:electrical (?:fault|fire)|short[- ]circuit|faulty wiring)\b.{0,120}\b(?:sparked|ignited|caused|started)\b.{0,30}\b(?:a )?fire\b",
                r"\b(?:fire|flames?)\b.{0,100}\b(?:caused by|started by|from)\b.{0,50}\b(?:electrical fault|short[- ]circuit|faulty wiring)\b",
            ])
            kitchen = nearest_excerpt(text, [
                r"\b(?:cooking|stove|hob)\b.{0,160}\b(?:fire|flames?|ignited)\b.{0,40}\bkitchen\b",
                r"\b(?:fire|flames?)\b.{0,50}\b(?:started|began|broke out|occurred)\b.{0,30}\b(?:in |at )?the kitchen\b",
                r"\b(?:fire|flames?)\b in the kitchen\b",
            ])
            if electrical:
                category, quote = "electrical_fire", electrical
            elif kitchen:
                category, quote = "kitchen_fire", kitchen
        put("incident_description.incident_type", category, quote)
    elif source_event == "Waterleakage":
        quote = nearest_excerpt(text, [r"\bburst (?:pipe|water main)\b.{0,100}\b(?:flood|flooded|flooding)\b"])
        put("incident_description.incident_type", "burst_pipe_flood", quote)

    # Manual checks of ambiguous event wording, recorded by source row ID. These
    # decisions depend on the first-notice narrative, not on model predictions.
    reviewed_event_overrides = {
        436: ("kitchen_fire", r"preparing a meal on the hob in the kitchen.{0,180}food had ignited"),
        901: ("electrical_fire", r"cause was a short-circuit in the home electrical wiring"),
        2132: ("burst_pipe_flood", r"It split completely and released a large volume of water\. Due to the pressure and flooding"),
        543: ("theft_burglary", r"someone forced their way through the back door"),
        1352: ("vandalism", r"They covered about twelve square meters of the main living room wall in thick spray paint"),
    }
    if candidate["source_row_id"] in reviewed_event_overrides:
        category, pattern = reviewed_event_overrides[candidate["source_row_id"]]
        quote = nearest_excerpt(text, [pattern])
        if not quote:
            raise ValueError(f"Manual event evidence missing for {candidate['source_row_id']}")
        put("incident_description.incident_type", category, quote)
        notes.append("Incident category manually checked against narrative wording.")

    location_reviews = {
        471: ("residence_interior", r"fire in the utility room"),
        423: ("residence_exterior", r"chimney fire with flames visible from the top"),
        1048: ("residence_interior", r"fire in the living room"),
        436: ("residence_interior", r"hob in the kitchen"),
        2178: ("residence_interior", r"fire that spread quickly within our kitchen"),
        1129: ("residence_interior", r"interior wall panels in the living room"),
        822: ("residence_interior", r"fire in the utility room"),
        273: ("residence_exterior", r"rear exterior"),
        2218: ("residence_interior", r"fire in the kitchen"),
        901: ("residence_interior", r"fire had started in the living room"),
        1540: ("residence_interior", r"flooring in the hallway"),
        134: ("residence_interior", r"flooring panels in living room"),
        362: ("residence_interior", r"radiator in the living room"),
        2053: ("residence_interior", r"pipe inside my flat"),
        178: ("residence_interior", r"saturating our ceilings"),
        2132: ("residence_exterior", r"rushing water coming from the front yard"),
        379: ("residence_interior", r"fixed electrical installations in the utility room"),
        928: ("residence_interior", r"ceiling within my flat"),
        1613: ("residence_interior", r"shower tray"),
        2153: ("residence_interior", r"chores in the kitchen"),
        88: ("residence_exterior", r"lifted and dislodged large portions of the roofing material"),
        2011: ("residence_exterior", r"roof"),
        187: ("residence_exterior", r"tree onto the property"),
        782: ("residence_exterior", r"roof"),
        399: ("residence_exterior", r"chimney stack on our house collapsed"),
        1792: ("residence_exterior", r"roof"),
        1673: ("residence_exterior", r"right off the roof"),
        612: ("residence_exterior", r"branch flying directly into the back of the house"),
        910: ("residence_exterior", r"garage door"),
        1788: ("residence_interior", r"damage is concentrated in the rear entrance hallway"),
        1123: ("residence_interior", r"damage inside the flat"),
        557: ("residence_interior", r"forcibly entered our living space"),
        1471: ("residence_interior", r"damage is mostly right at the entrance hallway"),
        2154: ("residence_interior", r"entered my living room"),
        543: ("residence_exterior", r"Fiberglass Exterior Wall Cladding"),
        583: ("residence_interior", r"living room"),
        1559: ("residence_exterior", r"ground-floor window on the south side"),
        1541: ("residence_exterior", r"through the front door"),
        1609: ("residence_exterior", r"Intruders forced the exterior back door"),
        1390: ("residence_interior", r"move through the rooms"),
        1352: ("residence_interior", r"main living room wall"),
        978: ("residence_exterior", r"vandalized the house with graffiti"),
        2264: ("residence_interior", r"damage the building structure in the entrance area"),
        1321: ("residence_exterior", r"control housing mounted near the front entrance"),
        2240: ("residence_exterior", r"threw paint at the exterior"),
        666: ("residence_interior", r"In the living room"),
        784: ("residence_exterior", r"At the exterior front entrance"),
        1956: ("residence_interior", r"flooding and water damage throughout the interior"),
    }
    if candidate["source_row_id"] in location_reviews:
        location, pattern = location_reviews[candidate["source_row_id"]]
        quote = nearest_excerpt(text, [pattern])
        if not quote:
            raise ValueError(f"Manual location evidence missing for {candidate['source_row_id']}")
        put("incident_description.location_type", location, quote)
        notes.append("Location category manually checked against narrative wording.")

    if source_event == "Waterleakage":
        notes.append("Water leakage has no general schema enum; leave incident_type null unless burst-pipe flooding is explicit.")
    notes.append("Source fields generated candidate values; every non-null value must be checked against the quoted first-notice text. Review all nulls and category mappings independently.")
    errors = schema_errors(truth)
    if errors:
        raise ValueError(f"{candidate['source_row_id']}: {errors}")
    for quote in support.values():
        if quote.casefold() not in text.casefold():
            raise ValueError(f"{candidate['source_row_id']}: evidence missing: {quote}")
    return {
        "source_row_id": candidate["source_row_id"], "claim_text": text,
        "ground_truth": truth, "support": support,
        "annotation_notes": " ".join(notes), "review_status": "draft",
        "review_method": None, "reviewer": None, "reviewed_at": None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet", type=Path, default=Path("/private/tmp/gnotheia_v2_data.parquet"))
    parser.add_argument("--candidates", type=Path, default=Path("artifacts/final_eval/candidates.json"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/final_eval/source_assisted_draft.json"))
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError(f"Refusing to overwrite {args.output}")
    candidates = json.loads(args.candidates.read_text())["candidates"]
    source = {row["id"]: row for row in pq.read_table(args.parquet).to_pylist()}
    result = [draft(candidate, source[candidate["source_row_id"]]) for candidate in candidates]
    write_json(args.output, result)
    print(f"Drafted {len(result)} rows; all remain unreviewed.")


if __name__ == "__main__":
    main()
