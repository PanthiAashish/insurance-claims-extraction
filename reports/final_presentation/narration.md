# Final presentation narration

Read at about 150 to 160 words per minute. Each section corresponds to one slide. The script is about six to seven minutes long. The generated video uses a computer voice; you can replace it with your own recording before submission.

## Slide 1

Hello, I am Aashish Panthi. My project asks whether fine-tuning a smaller language model can help it extract insurance claim facts accurately enough to approach a larger API model. I focused on structured extraction from narrative first-notice claims, not on deciding whether a claim should be approved. The repository link is at the bottom of the slide. I will walk through the original plan, the pipeline I built, the measured results, and the limits of the conclusion.

## Slide 2

Insurance claim intake often begins with free-form text. A person might describe a fire, give a date, name a policy, and mention several damaged objects in one paragraph. The system needs to put those facts into fixed fields without inventing anything that was not stated. My original plan compared three conditions on the same claim set: base Qwen2.5-7B-Instruct, Qwen after QLoRA fine-tuning, and GPT-4o without task-specific training. I planned to measure field accuracy, whether the output fit the JSON schema, response time, and estimated inference cost. I confirmed access to Cleanlab's public 30-claim benchmark and used it as the fixed evaluation set for the completed experiments.

## Slide 3

The project became a full pipeline. First, a Pydantic schema describes the claim header, policy information, insured objects, and incident details. The same prompt tells each model to use null for unsupported fields and to avoid invented IDs, dates, and amounts. Second, I generated two separate synthetic training corpora, each with one thousand training examples and two hundred validation examples. The second corpus added more layouts and date and ownership expressions after errors appeared in the first experiment. Third, I trained QLoRA adapters and saved each raw model response with hashes and settings. Finally, the evaluator parses the raw JSON again, checks the schema, and computes field metrics. That last step lets someone reproduce the scores without paying for another API or GPU run.

## Slide 4

Here are two important code details. On the left, the training labels mask the prompt tokens with minus one hundred. That value tells the loss function to ignore the prompt; only the assistant's JSON completion is trained. The model still sees the full narrative and prompt as context. I used four-bit NF4 quantization with a rank-sixteen LoRA adapter, two epochs, and selected a checkpoint by synthetic validation loss. I did not pick a checkpoint by looking at benchmark accuracy. On the right, the evaluator starts from each saved raw response, parses and validates it, then compares its fields with the reference. A wrong non-null value, such as an incorrect date or damage amount, counts once against recall and once against precision. JSON validity and schema validity are reported separately from factual accuracy. The relevant functions are linked in the slide footer.

## Slide 5

These are the completed results from the second experiment on the original thirty claims. GPT-4o had 91.91 percent field F1. Base Qwen scored 84.39 percent, and the revised QLoRA model scored 86.31 percent. Schema compliance improved from ninety percent for base Qwen to 96.67 percent for the adapter. The two Qwen conditions used the same RTX 6000 Ada GPU, prompt, and scorer, so their comparison is the most direct. The adapter gained 1.92 F1 points, but its mean time per claim rose from 7.74 to 13.20 seconds, about 1.71 times as long. GPT-4o timing includes API and network effects, so I do not treat it as a controlled speed comparison with local GPU generation.

## Slide 6

The observed gain needs an uncertainty check. I resampled entire claims ten thousand times, always using the same sampled claim indices for base and adapted Qwen. The resulting ninety-five percent paired interval for the F1 difference was minus 0.26 to plus 4.20 percentage points. Because it crosses zero, these thirty claims do not establish a reliable positive effect from fine-tuning. The benchmark is also small, and I inspected its errors while designing the revised synthetic corpus. That makes it a development comparison rather than an untouched test of generalization. The result is encouraging in some fields, but it does not support a claim that the adapted small model matches GPT-4o on new claims.

## Slide 7

This example shows how a field error becomes a score. In benchmark claim two, the narrative explicitly describes an insured townhouse. The reference and base Qwen both have townhouse as the first insured object's make-model value. The revised adapter leaves that field null. The scorer records a missed value and adds one false negative. Looking across all thirty claims, object make-model mismatches rose from eleven for base Qwen to eighteen for the adapter. At the same time, object-ID mismatches fell from sixteen to eight. The adapter made fewer field mismatches overall, but it did not produce a complete exact answer on any claim; base Qwen did on three. This is why I examined field and claim-level errors in addition to one aggregate F1 score.

## Slide 8

In conclusion, I completed the shared extraction and evaluation pipeline and two QLoRA experiments. The first adapter reduced field accuracy. The revised adapter improved observed accuracy and schema compliance compared with its same-run base Qwen, but the gain was uncertain and local inference was slower. GPT-4o remained the most accurate condition on the thirty-claim benchmark. For future work, I selected fifty synthetic building-claim narratives from an external source and checked for obvious overlap with the original benchmark and training corpora. They still need carefully reviewed reference labels before they can become an independent test. After freezing those labels, I would rerun all three models and investigate the object-detail errors. The repository contains the code, saved outputs, and reproducible analysis. Thank you.
