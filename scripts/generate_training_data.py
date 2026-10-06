"""Generate labeled synthetic claims without reading the evaluation benchmark.

This first dataset uses templates, not an API. Every fact in the answer is
rendered in the narrative. It is a pilot corpus, not evidence of real-world
coverage; train/validation share a template family.
"""

from __future__ import annotations

import argparse
import random
from datetime import date, timedelta
from pathlib import Path

from claims_schema import PROMPT_SHA256, SCHEMA_SHA256
from extraction_utils import content_hash, file_hash, schema_errors, write_json

INCIDENTS = {
    "rear_end_collision": ("Auto", "Vehicle", "My vehicle was struck from behind.", ["intersection", "highway", "residential_street"]),
    "side_impact_collision": ("Auto", "Vehicle", "Another vehicle struck the side of my vehicle.", ["intersection", "residential_street"]),
    "head_on_collision": ("Auto", "Vehicle", "Two vehicles collided head-on.", ["highway", "residential_street"]),
    "parking_lot_collision": ("Auto", "Vehicle", "My parked vehicle was hit by another vehicle in a parking lot.", ["parking_lot"]),
    "house_fire": ("Property", "Building", "A house fire damaged several rooms; its cause is unknown.", ["residence_interior"]),
    "kitchen_fire": ("Property", "Building", "A fire started in the kitchen and damaged the kitchen.", ["residence_interior"]),
    "electrical_fire": ("Property", "Building", "Faulty electrical wiring caused a fire.", ["residence_interior", "commercial_property"]),
    "burst_pipe_flood": ("Property", "Building", "A burst water pipe flooded the building.", ["residence_interior", "commercial_property"]),
    "storm_damage": ("Property", "Building", "A windstorm damaged the roof and siding.", ["residence_exterior"]),
    "roof_leak": ("Property", "Building", "Water entered through a leaking roof; no storm or burst pipe was involved.", ["residence_interior"]),
    "slip_and_fall": ("Liability", "Person", "A visitor slipped on a wet floor and fell, suffering an injury.", ["commercial_property", "residence_interior"]),
    "property_injury": ("Liability", "Person", "A visitor was injured by a falling shelf on the premises; no slip or fall occurred.", ["commercial_property", "residence_interior"]),
    "product_liability": ("Liability", "Other", "A defective appliance injured a customer during use.", ["commercial_property"]),
    "theft_burglary": ("Property", "Other", "Someone broke in and stole the insured equipment.", ["residence_interior", "commercial_property"]),
    "vandalism": ("Property", "Building", "Someone deliberately spray-painted and damaged the building exterior.", ["residence_exterior", "commercial_property"]),
}
LOCATIONS = {
    "intersection": "at a road intersection", "highway": "on a highway",
    "parking_lot": "in a parking lot", "driveway": "in a private driveway",
    "residential_street": "on a residential street",
    "residence_interior": "inside a residence",
    "residence_exterior": "outside a residence",
    "commercial_property": "on commercial premises", "public_property": "on public property",
}
FIRST_NAMES = ["Alex", "Morgan", "Taylor", "Jordan", "Casey", "Sam", "Riley", "Drew", "Jamie", "Cameron"]
LAST_NAMES = ["Bennett", "Rivera", "Chen", "Patel", "Brooks", "Hayes", "Reed", "Kim", "Shah", "Ortiz"]


def person(rng):
    return f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}"


def make_claim(rng: random.Random, index: int) -> dict:
    incident = rng.choice(list(INCIDENTS))
    coverage, object_type, description, locations = INCIDENTS[incident]
    incident_day = date(2023, 1, 1) + timedelta(days=rng.randrange(1000))
    report_day = incident_day + timedelta(days=rng.randrange(1, 15))
    channel = rng.choice(["Email", "Phone", "Portal", "In-Person"])
    header = {
        "claim_id": f"CLM-{index + 500000:06d}",
        "report_date": report_day.isoformat(), "incident_date": incident_day.isoformat(),
        "reported_by": person(rng), "channel": channel,
    }
    for key in header:
        if rng.random() < 0.15:
            header[key] = None
    fragments = []
    if header["reported_by"]:
        fragments.append(rng.choice([
            "This claim was reported by {name}.", "The person reporting the incident is {name}.",
            "Reporter: {name}.",
        ]).format(name=header["reported_by"]))
    if header["claim_id"]:
        fragments.append(f"The assigned claim reference is {header['claim_id']}.")
    if header["channel"]:
        fragments.append(f"The reporting channel is {channel}.")
    if header["report_date"]:
        fragments.append(f"The report was received on {report_day.isoformat()}.")
    if header["incident_date"]:
        fragments.append(f"The incident occurred on {incident_day.isoformat()}.")

    policy = None
    if rng.random() > 0.15:
        start = incident_day - timedelta(days=rng.randrange(1, 180))
        policy = {
            "policy_number": f"POL-{rng.randrange(100000000, 999999999)}",
            "policyholder_name": person(rng), "coverage_type": coverage,
            "effective_date": start.isoformat(),
            "expiration_date": (start + timedelta(days=365)).isoformat(),
        }
        for key in policy:
            if rng.random() < 0.15:
                policy[key] = None
        # Keep the section identifiable even when other policy fields are absent.
        policy["coverage_type"] = coverage
        labels = {"policy_number": "Policy number", "policyholder_name": "Policyholder",
                  "coverage_type": "Policy coverage type", "effective_date": "Policy effective date",
                  "expiration_date": "Policy expiration date"}
        parts = [f"{labels[k]}: {v}." for k, v in policy.items() if v is not None]
        rng.shuffle(parts)
        fragments.append(" ".join(parts))

    objects = None
    # The incident sentences identify an involved object/person, so even when
    # all other attributes are missing the answer must retain that object type.
    if object_type:
        objects = []
        for number in range(2 if rng.random() < 0.15 and object_type != "Person" else 1):
            if object_type == "Vehicle":
                identifier = "VIN" + "".join(rng.choices("ABCDEFGHJKLMNPRSTUVWXYZ0123456789", k=17))
                make_model = rng.choice(["Honda Civic", "Toyota Camry", "Ford Escape", "Subaru Outback"])
            else:
                identifier = {"Building": "PROP-", "Person": "LIAB-", "Other": "OBJ-"}[object_type] + f"{rng.randrange(100000, 999999)}"
                make_model = {"Building": rng.choice(["Townhouse", "Detached house", "Apartment building"]),
                              "Person": None, "Other": None}[object_type]
            obj = {
                "object_id": identifier, "object_type": object_type, "make_model": make_model,
                "year": rng.randrange(1990, 2023) if object_type in ("Vehicle", "Building") else None,
                "location_address": f"{rng.randrange(10, 9999)} {rng.choice(['Cedar', 'Maple', 'Oak', 'Willow'])} Street, {rng.choice(['Madison', 'Dayton', 'Lincoln', 'Salem'])}",
                "estimated_value": rng.randrange(5, 800) * 1000 if object_type != "Person" else None,
            }
            for key in obj:
                if key != "object_type" and rng.random() < 0.2:
                    obj[key] = None
            labels = {"object_id": "Identifier", "object_type": "Insured object type",
                      "make_model": "Make and model" if object_type == "Vehicle" else "Building type",
                      "year": "Model year" if object_type == "Vehicle" else "Construction year",
                      "location_address": "Object address", "estimated_value": "Object value before the incident"}
            parts = []
            for key, value in obj.items():
                if value is not None:
                    rendered = f"${value:,}" if key == "estimated_value" else value
                    parts.append(f"{labels[key]}: {rendered}.")
            fragments.append(f"Insured object {number + 1} involved in this claim. " + " ".join(parts))
            objects.append(obj)

    details = {
        "incident_type": incident, "location_type": rng.choice(locations),
        "estimated_damage_amount": rng.randrange(1, 400) * 100 if rng.random() > 0.2 else None,
        "police_report_number": f"PD-{rng.randrange(100000, 999999)}" if rng.random() > 0.6 else None,
    }
    fragments.append(description)
    fragments.append(f"The incident took place {LOCATIONS[details['location_type']]}.")
    if details["estimated_damage_amount"] is not None:
        fragments.append(f"Estimated damage from the incident is ${details['estimated_damage_amount']:,}.")
    if details["police_report_number"]:
        fragments.append(f"Police report reference: {details['police_report_number']}.")
    fragments.append("Please arrange follow-up. No additional facts are available.")
    truth = {"header": header, "policy_details": policy,
             "insured_objects": objects, "incident_description": details}
    return {"claim_text": "\n".join(fragments), "ground_truth": truth}


def generate(train_count=1000, validation_count=200, seed=42):
    if train_count < 1 or validation_count < 1 or train_count + validation_count > 499999:
        raise ValueError("Both splits must be positive and total fewer than 500,000 rows.")
    rng = random.Random(seed)
    examples = [make_claim(rng, index) for index in range(train_count + validation_count)]
    rng.shuffle(examples)
    for index, row in enumerate(examples):
        if schema_errors(row["ground_truth"]):
            raise ValueError(f"Generated answer {index} fails the schema.")
    if len({content_hash(row['claim_text']) for row in examples}) != len(examples):
        raise ValueError("Duplicate generated narratives; choose another seed.")
    return examples[:train_count], examples[train_count:]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-count", type=int, default=1000)
    parser.add_argument("--validation-count", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path("training_data"))
    args = parser.parse_args()
    paths = [args.output_dir / name for name in ("train.json", "validation.json", "manifest.json")]
    if any(path.exists() for path in paths):
        raise SystemExit("Dataset already exists. Choose a new --output-dir to preserve it.")
    train, validation = generate(args.train_count, args.validation_count, args.seed)
    write_json(paths[0], train)
    write_json(paths[1], validation)
    write_json(paths[2], {
        "generator": "fact-first deterministic templates", "seed": args.seed,
        "generator_sha256": file_hash(Path(__file__)),
        "prompt_sha256": PROMPT_SHA256, "schema_sha256": SCHEMA_SHA256,
        "train_count": len(train), "validation_count": len(validation),
        "train_sha256": content_hash(train), "validation_sha256": content_hash(validation),
        "benchmark_used_for_generation": False,
        "limitations": "Pilot corpus: template-based, shared template family across splits; manual review and broader narrative variation are needed for stronger conclusions.",
    })
    print(f"Created {len(train)} training and {len(validation)} validation claims in {args.output_dir}.")
    print("No API calls or benchmark examples were used. Inspect narrative/answer pairs before training.")


if __name__ == "__main__":
    main()
