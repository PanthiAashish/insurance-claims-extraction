# Revised synthetic training data

This corpus is ready for the next training experiment. It contains **1,000 training examples** and **200 validation examples**, generated with seed 43. The original corpus, adapter, benchmark, and results are preserved.

## What changed

- Claim dates and names appear in email headers, telephone records, portal metadata, and in-person intake records.
- Dates include ISO dates, written month names, explicitly marked day-first dates, and anchored expressions: today, yesterday, two days ago, and one week ago.
- Some relative dates have no report-date anchor. Their answers correctly leave both report and incident dates missing.
- Policy examples include explicit dates, precisely defined 12-month durations, and expired policies.
- Ownership distinguishes self-reporting, third-party reporting, and an unknown policyholder. A reporter's name alone is not enough to infer policy ownership.
- Object descriptions, years, appraisal values, and contractor repair quotes vary. Some repair quotes contain an approximate amount followed by an exact written amount.
- Genuine missing values, multiple objects, and claims without insured-object information are included. Value ranges depend on object type.
- Paragraph order changes while insured objects retain first-mention order.

The original schema and training row format are unchanged. Metadata is stored in `provenance.json`, not passed to the model.

## Validation split

| Training layouts (250 rows each) | Validation layouts (50 rows each) |
| --- | --- |
| Personal email | Forwarded email |
| Telephone dialogue | Caseworker's telephone notes |
| Online submission form | Portal activity history |
| Office counter visit | In-person interview record |

Document layouts are held out; the underlying fact sentences, incident descriptions, vocabulary, and generator are shared. This is a stronger layout check than the original random template split, but remains synthetic validation. It is not a new independent evaluation benchmark.

## Verification and manual review

All 1,200 saved rows pass the schema, exact regeneration, source/data hashes, date calculations, and tested name/object/amount support checks. There are no exact normalized narrative or full-answer overlaps with the frozen benchmark, and no document-layout overlap between training and validation. See [checks.json](checks.json) and [manifest.json](manifest.json).

I also read these eight narrative/answer pairs, one from each layout. Indices are zero-based in the corresponding saved split. No clear text/label contradiction was found in this small sample.

| Split/index | Claim ID | Manually checked |
| --- | --- | --- |
| Train/0 | CLM-700248 | Written dates, self-ownership, expired one-year policy, appraisal versus repair quote |
| Train/1 | CLM-700338 | Day-first header, incident and policy dates; missing building description |
| Train/4 | CLM-700153 | Phone metadata, vehicle details, repair quote, missing policy |
| Train/10 | CLM-700955 | Anchored “two days ago,” third-party reporter, separate named policyholder |
| Validation/0 | CLM-701135 | Missing reporter name, known policyholder, no identified insured object |
| Validation/1 | CLM-701030 | Relative date, no policy or insured objects, approximate versus exact amount |
| Validation/5 | CLM-701037 | Missing date anchor, vehicle details, approximate versus exact amount |
| Validation/7 | CLM-701100 | Anchored “one week ago,” unknown policyholder, missing object identifier/year/address |

This sample is a convenience review, not a claim that every row has received manual semantic review. Mechanical consistency does not establish realistic narratives or improved model accuracy. Coverage was informed by the earlier benchmark error review; later improvements should be assessed on fresh independent evaluation data where possible.

## Reproduce and check

From the repository root, regenerate into a new directory:

```bash
python3 scripts/generate_training_data_v2.py --output-dir training_data_v2_reproduced --audit-benchmark artifacts/dataset.json
PYTHONPATH=scripts python3 -m unittest discover -s tests -p test_training_data_v2.py -v
```

Generation does not read benchmark claims. With `--audit-benchmark`, the benchmark is read only after generation to reject exact overlap. No generation API is used. Exact checks do not rule out semantic similarity or pretraining exposure.

The generator refuses to overwrite a nonempty output directory. Its two source hashes, dataset hashes, split counts, seed, and protocol hashes are saved in the manifest. The reproducible tests check the saved default corpus and the frozen benchmark as well as generated data. `checks.json` records the preparation-time audit; it is not rewritten by the generator.

## Next GPU experiment

Training has not been run on this corpus. On a configured NVIDIA CUDA machine, copy the repository and new data, then use the existing trainer with explicit paths:

```bash
python -u scripts/train_qwen.py \
  --train training_data_v2/train.json \
  --validation training_data_v2/validation.json \
  --output-dir training_runs/qwen_v2 \
  --epochs 2 \
  --learning-rate 0.0001 \
  --seed 42
```

Use a fresh output directory. Keeping training settings at their original defaults makes the dataset and validation change the focus of this experiment. This design changes several data features together; it will not identify the effect of each feature separately. The command above assumes a repository checkout with `training_data_v2/` present. For a standalone Runpod upload, use the [v2 cloud package instructions](../docs/cloud_training/v2.md); that package maps the revised corpus to its internal default data paths.

Do not select checkpoints using the 30-claim benchmark. The trainer selects by synthetic validation loss; evaluate the selected adapter separately and retain the original benchmark scores and limitations. Better accuracy is an experimental question.
