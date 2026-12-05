"""Generate an independent fact-first corpus with held-out document layouts.

No benchmark is read by generation. The optional CLI audit reads the frozen
benchmark only after generation to reject exact reuse. Existing data are never
overwritten. Labels stay in the original training format; provenance is separate.
"""

from __future__ import annotations

import argparse
import random
from collections import Counter
from datetime import date, timedelta
from pathlib import Path

from claims_schema import PROMPT_SHA256, SCHEMA_SHA256
from extraction_utils import content_hash, file_hash, load_examples, schema_errors, write_json
from generate_training_data import INCIDENTS, LOCATIONS

TRAIN_STYLES = ('personal_email', 'call_dialogue', 'online_form', 'counter_visit')
VALIDATION_STYLES = ('forwarded_email', 'call_case_note', 'portal_history', 'interview_record')
CHANNELS = ('Email', 'Phone', 'Portal', 'In-Person')
DATE_MODES = ('iso', 'written', 'day_first', 'relative', 'unanchored')
POLICY_MODES = ('explicit', 'duration', 'expired', 'absent')
NAMES = ('Avery Coleman', 'Blair Duncan', 'Emerson Ellis', 'Finley Foster',
         'Harper Grant', 'Kendall Hughes', 'Logan Irving', 'Parker Jensen',
         'Quinn Larson', 'Reese Monroe', 'Robin Novak', 'Skyler Owens')


def show_date(value, mode):
    day = date.fromisoformat(value) if isinstance(value, str) else value
    if mode == 'written':
        return day.strftime('%B %d, %Y')
    if mode == 'day_first':
        return day.strftime('%d/%m/%Y') + ' (DD/MM/YYYY)'
    return day.isoformat()


def make_facts(rng, index):
    """Build facts and render instructions without consulting evaluation data."""
    incident = list(INCIDENTS)[index % len(INCIDENTS)]
    coverage, object_type, _, locations = INCIDENTS[incident]
    anchor = date(2024, 1, 1) + timedelta(days=rng.randrange(700))
    # Cycle over all incident categories before advancing date modes; avoid
    # teaching a spurious relationship between an incident and its date format.
    date_mode = DATE_MODES[(index // len(INCIDENTS)) % len(DATE_MODES)]
    report = None if date_mode == 'unanchored' else anchor
    relative_days = rng.choice((0, 1, 2, 7)) if date_mode == 'relative' else None
    incident_day = anchor - timedelta(days=relative_days if relative_days is not None else rng.randrange(1, 8))
    reporter = rng.choice(NAMES) if rng.random() > .1 else None
    header = {'claim_id': f'CLM-{700000 + index:06d}',
              'report_date': report.isoformat() if report else None,
              'incident_date': None if date_mode == 'unanchored' else incident_day.isoformat(),
              'reported_by': reporter, 'channel': CHANNELS[index % 4]}
    policy_mode = rng.choice(POLICY_MODES)
    ownership = rng.choice(('self', 'third_party', 'unknown'))
    policy = None
    if policy_mode != 'absent':
        start = (anchor - timedelta(days=90)).replace(day=min(anchor.day, 28))
        if policy_mode == 'expired':
            start = anchor.replace(year=anchor.year - 2, day=min(anchor.day, 28))
        end = start.replace(year=start.year + 1) - timedelta(days=1)
        holder = reporter if ownership == 'self' else rng.choice([n for n in NAMES if n != reporter])
        if ownership == 'unknown':
            holder = None
        policy = {'policy_number': f'POL-{rng.randrange(100000000, 1000000000)}',
                  'policyholder_name': holder, 'coverage_type': coverage,
                  'effective_date': start.isoformat(), 'expiration_date': end.isoformat()}

    location = rng.choice(locations)
    # Liability visitors are third parties, not automatically insured people.
    no_objects = coverage == 'Liability' and rng.random() < .25
    if coverage == 'Liability':
        object_type = 'Building'
    objects = None if no_objects else []
    if objects is not None:
        for number in range(2 if index % 7 == 0 else 1):
            if object_type == 'Vehicle':
                description = rng.choice(('Mazda CX-5', 'Kia Sorento', 'Nissan Altima', 'Volkswagen Golf'))
                identifier = 'VIN' + ''.join(rng.choices('ABCDEFGHJKLMNPRSTUVWXYZ0123456789', k=17))
                year, value = rng.randrange(2005, 2024), rng.randrange(5, 56) * 1000
            elif object_type == 'Building':
                description = rng.choice(('Retail Store', 'Office Building')) if location == 'commercial_property' else rng.choice(('Detached House', 'Terraced House', 'Apartment Building'))
                identifier = f'PROP-{rng.randrange(100000, 1000000)}'
                year, value = rng.randrange(1940, 2021), rng.randrange(150, 901) * 1000
            else:
                description = None
                identifier = f'OBJ-{rng.randrange(100000, 1000000)}'
                year, value = None, rng.randrange(5, 151) * 100
            obj = {'object_id': identifier, 'object_type': object_type,
                   'make_model': description, 'year': year,
                   'location_address': f'{rng.randrange(10, 9000)} Birch Lane, Fairview',
                   'estimated_value': value}
            for key in ('object_id', 'make_model', 'year', 'location_address', 'estimated_value'):
                if rng.random() < .15:
                    obj[key] = None
            objects.append(obj)
    details = {'incident_type': incident, 'location_type': location,
               'estimated_damage_amount': rng.randrange(250, 28001) if index % 6 else None,
               'police_report_number': f'RPT-{rng.randrange(100000, 1000000)}' if index % 3 == 0 else None}
    truth = {'header': header, 'policy_details': policy, 'insured_objects': objects,
             'incident_description': details}
    return truth, {'date_mode': date_mode, 'relative_days': relative_days,
                   'policy_mode': policy_mode, 'ownership': ownership}


def fact_paragraphs(truth, plan, rng):
    h, p, objects, d = (truth[k] for k in ('header', 'policy_details', 'insured_objects', 'incident_description'))
    paragraphs = []
    if plan['date_mode'] == 'relative':
        phrase = {0: 'today', 1: 'yesterday', 2: 'two days ago', 7: 'one week ago'}[plan['relative_days']]
        paragraphs.append(f'The incident happened {phrase}.')
    elif plan['date_mode'] == 'unanchored':
        paragraphs.append('The incident happened yesterday.')
    else:
        paragraphs.append(rng.choice(('It happened on {}.', 'The incident date was {}.')).format(show_date(h['incident_date'], plan['date_mode'])))
    if p:
        intro = rng.choice(('The {} insurance contract is {}.', 'Coverage is {}, policy {}.')).format(p['coverage_type'], p['policy_number'])
        if p['policyholder_name']:
            if plan['ownership'] == 'self':
                intro += ' The reporter is describing their own policy and is its named policyholder.'
            else:
                intro += f" The named policyholder is {p['policyholder_name']}; the reporter is acting on that person's behalf."
        else:
            intro += ' The named policyholder is not given; do not assume the reporter owns the policy.'
        if plan['policy_mode'] == 'explicit':
            intro += f" Coverage began {show_date(p['effective_date'], plan['date_mode'])} and the last covered day is {show_date(p['expiration_date'], plan['date_mode'])}."
        else:
            intro += f" It began on {p['effective_date']} and lasted exactly 12 calendar months; its last covered day was the day before the first anniversary."
            if plan['policy_mode'] == 'expired':
                intro += ' This policy had already expired before the incident.'
        paragraphs.append(intro)
    else:
        paragraphs.append('No policy information is available for this report.')
    if objects is None:
        paragraphs.append('The visitor was a third party, not an insured person. No insured object is identified or described in this report.')
    else:
        for number, o in enumerate(objects, 1):
            words = [f"Insured item {number} is a {o['object_type'].lower()} involved in this claim."]
            if o['make_model']:
                article = 'an' if o['make_model'][0].lower() in 'aeiou' else 'a'
                words.append(rng.choice((f'It is {article} {{}}.', 'The description is {}.')).format(o['make_model']))
            if o['object_id']:
                words.append(f"Its complete identifier is {o['object_id']}.")
            if o['year']:
                words.append(f"It was built in {o['year']}." if o['object_type'] == 'Building' else f"Its model year is {o['year']}.")
            if o['location_address']:
                words.append(f"Its address is {o['location_address']}.")
            if o['estimated_value']:
                words.append(f"Its pre-incident appraisal was ${o['estimated_value']:,}.")
            paragraphs.append(' '.join(words))
    paragraphs.append(INCIDENTS[d['incident_type']][2] + ' The damage or injury occurred ' + LOCATIONS[d['location_type']] + '.')
    if d['estimated_damage_amount'] is not None:
        amount = d['estimated_damage_amount']
        rough = max(100, amount // 100 * 100)
        paragraphs.append(rng.choice((
            f'The contractor quoted ${amount:,} for incident repairs and cleanup.',
            f'I first guessed about ${rough:,}; the written incident-damage estimate is exactly ${amount:,}. Use the written estimate.',
            f'The final estimate of damage from this incident is ${amount:,}. This is not the pre-incident value.',
        )))
    else:
        paragraphs.append('The incident damage amount has not been estimated.')
    if d['police_report_number']:
        paragraphs.append(f"The police reference is {d['police_report_number']}.")
    else:
        paragraphs.append('No police report reference is available.')
    # Move the object block as a unit so array order still follows first mention.
    object_parts = [part for part in paragraphs if part.startswith('Insured item ')]
    groups = [[part] for part in paragraphs if not part.startswith('Insured item ')]
    if object_parts:
        groups.append(object_parts)
    rng.shuffle(groups)
    return [part for group in groups for part in group]


def render(truth, plan, style, rng):
    h = truth['header']
    when = show_date(h['report_date'], plan['date_mode']) if h['report_date'] else 'not recorded'
    name = h['reported_by'] or 'not recorded'
    ref = h['claim_id']
    parts = fact_paragraphs(truth, plan, rng)
    body = '\n\n'.join(parts)
    if style == 'personal_email':
        return f'Email received {when}\nFrom: {name}\nSubject: claim {ref}\n\nHello, I am trying to get this sorted out.\n\n{body}\n\nPlease let me know what else is needed.'
    if style == 'call_dialogue':
        turns = '\n'.join('Caller: ' + part for part in parts)
        return f'Telephone recording date: {when}\nAgent: Your name and claim reference?\nCaller: Reporter name: {name}. Claim reference: {ref}.\n{turns}\nAgent: Thank you. We will review this.'
    if style == 'online_form':
        return f'Online claim submission\nSubmitted on: {when}\nSubmitted by: {name}\nTracking reference: {ref}\n\nAccount of events:\n{body}'
    if style == 'counter_visit':
        return f'Customer attended the office in person on {when}.\nVisitor name: {name}. Claim reference: {ref}.\nThe visitor provided this account:\n{body}'
    if style == 'forwarded_email':
        return f'---------- Forwarded message ----------\nOriginal email receipt date: {when}\nOriginal sender name: {name}\nRegarding: {ref}\n---------- Message begins ----------\n{body}\n---------- Message ends ----------'
    if style == 'call_case_note':
        notes = '\n'.join(f'Note {i}: {part}' for i, part in enumerate(parts, 1))
        return f'Caseworker record of a telephone report\nCall logged on {when}; caller name recorded as {name}.\nCase reference {ref}.\n{notes}'
    if style == 'portal_history':
        return f'Portal activity record\nReport submission event | date={when} | submitting person={name} | claim={ref}\nSaved statement follows:\n{body}\nEnd of submitted statement.'
    if style == 'interview_record':
        return f'In-person intake interview\nInterview conducted on {when}.\nPerson making the report: {name}\nReference assigned: {ref}\nInterviewer: Describe the claim.\nInterviewee:\n{body}\nInterview closed.'
    raise ValueError(f'Unknown style: {style}')


def generate(train_count=1000, validation_count=200, seed=43):
    if min(train_count, validation_count) < 1 or train_count + validation_count > 300000:
        raise ValueError('Positive split sizes with at most 300,000 total rows are required.')
    rng = random.Random(seed)
    splits, provenance = {}, {}
    index = 0
    for split, count, styles in (('train', train_count, TRAIN_STYLES), ('validation', validation_count, VALIDATION_STYLES)):
        pairs = []
        for _ in range(count):
            truth, plan = make_facts(rng, index)
            style = styles[index % len(styles)]
            row = {'claim_text': render(truth, plan, style, rng), 'ground_truth': truth}
            errors = schema_errors(truth)
            if errors:
                raise ValueError(f'Generated row {index} has invalid labels: {errors}')
            pairs.append((row, {'claim_id': truth['header']['claim_id'], 'style': style, **plan}))
            index += 1
        rng.shuffle(pairs)
        splits[split] = [row for row, _ in pairs]
        provenance[split] = [meta for _, meta in pairs]
    identities = [content_hash(row['claim_text'].strip().lower()) for rows in splits.values() for row in rows]
    if len(identities) != len(set(identities)):
        raise ValueError('Duplicate narratives generated.')
    return splits, provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train-count', type=int, default=1000)
    parser.add_argument('--validation-count', type=int, default=200)
    parser.add_argument('--seed', type=int, default=43)
    parser.add_argument('--output-dir', type=Path, default=Path('training_data_v2'))
    parser.add_argument('--audit-benchmark', type=Path, help='Read only AFTER generation, solely for exact-overlap rejection.')
    args = parser.parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise SystemExit('Output directory is not empty. Choose a new directory to preserve existing data.')
    splits, provenance = generate(args.train_count, args.validation_count, args.seed)
    audit = {'performed': False, 'note': 'Benchmark was not read.'}
    if args.audit_benchmark:
        from train_qwen import check_splits
        benchmark = load_examples(args.audit_benchmark)
        check_splits(splits['train'], splits['validation'], benchmark)
        audit = {'performed': True, 'benchmark_sha256': content_hash(benchmark),
                 'normalized_narrative_overlap': 0, 'exact_answer_overlap': 0,
                 'note': 'Post-generation exact-overlap checks only; not semantic contamination detection.'}
    for split, rows in splits.items():
        write_json(args.output_dir / f'{split}.json', rows)
    write_json(args.output_dir / 'provenance.json', provenance)
    write_json(args.output_dir / 'manifest.json', {
        'generator': 'independent fact-first synthetic corpus v2', 'seed': args.seed,
        'generator_sha256': file_hash(Path(__file__)),
        'supporting_generator_sha256': file_hash(Path(__file__).with_name('generate_training_data.py')),
        'prompt_sha256': PROMPT_SHA256, 'schema_sha256': SCHEMA_SHA256,
        'benchmark_used_for_generation': False, 'coverage_informed_by_prior_benchmark_error_review': True,
        'benchmark_audit': audit,
        'train_count': len(splits['train']), 'validation_count': len(splits['validation']),
        **{f'{name}_sha256': content_hash(rows) for name, rows in splits.items()},
        'provenance_sha256': content_hash(provenance),
        'style_counts': {name: dict(Counter(meta['style'] for meta in rows)) for name, rows in provenance.items()},
        'date_mode_counts': {name: dict(Counter(meta['date_mode'] for meta in rows)) for name, rows in provenance.items()},
        'policy_mode_counts': {name: dict(Counter(meta['policy_mode'] for meta in rows)) for name, rows in provenance.items()},
        'limitations': ['Synthetic templates, not real insurer data.',
                       'Document layouts are held out, but fact sentences and vocabulary are shared.',
                       'Coverage is informed by prior benchmark inspection; this is not a fresh unbiased evaluation set.',
                       'Requires manual review; better generalization is unproven.'],
    })
    print(f'Saved {args.train_count} training and {args.validation_count} validation examples to {args.output_dir}.')
    print('No API calls or model training were performed.')


if __name__ == '__main__':
    main()
