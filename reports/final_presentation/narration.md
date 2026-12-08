# Final presentation narration

Read at about 150 to 160 words per minute. Each section corresponds to one slide. The script is about six to seven minutes long. The generated video uses a computer voice; you can replace it with your own recording before submission.

## Slide 1

Hello, I am Aashish Panthi. My project asks whether fine-tuning a smaller language model can help it extract insurance claim facts accurately enough to approach a larger API model. I focused on structured extraction from narrative first-notice claims, not on deciding whether a claim should be approved. The repository link is at the bottom of the slide. I will walk through the original plan, the pipeline I built, the measured results, and the limits of the conclusion.

## Slide 2

Insurance claim intake often begins with free-form text. A person might describe a fire, give a date, name a policy, and mention several damaged objects in one paragraph. The system needs to put those facts into fixed fields without inventing anything that was not stated. My original plan compared three conditions: base Qwen2.5-7B-Instruct, Qwen after QLoRA fine-tuning, and GPT-4o without task-specific training. I planned to measure field accuracy, schema compliance, response time, and estimated inference cost. I first used Cleanlab's 30 synthetic claims as a development benchmark. After inspecting those errors and revising the training data, I froze a separate 50-claim synthetic first-notice set for the final comparison.

## Slide 3

The project became a full pipeline. First, a Pydantic schema describes the claim header, policy information, insured objects, and incident details. The same prompt tells each model to use null for unsupported fields and to avoid invented IDs, dates, and amounts. Second, I generated two separate synthetic training corpora, each with one thousand training examples and two hundred validation examples. The second corpus added more layouts and date and ownership expressions after errors appeared in the first experiment. Third, I completed two QLoRA training runs and saved each raw model response with hashes and settings. I also froze fifty first-notice narratives from a different synthetic source, with source-assisted labels and an overlap audit. Finally, the evaluator parses raw JSON again, checks the schema, and computes field metrics without another paid inference run.

## Slide 4

Here are two important code details. On the left, the training labels mask the prompt tokens with minus one hundred. That value tells the loss function to ignore the prompt; only the assistant's JSON completion is trained. The model still sees the full narrative and prompt as context. I used four-bit NF4 quantization with a rank-sixteen LoRA adapter, two epochs, and selected a checkpoint by synthetic validation loss. I did not pick a checkpoint by looking at benchmark accuracy. On the right, the evaluator starts from each saved raw response, parses and validates it, then compares its fields with the reference. A wrong non-null value, such as an incorrect date or damage amount, counts once against recall and once against precision. JSON validity and schema validity are reported separately from factual accuracy. The relevant functions are linked in the slide footer.

## Slide 5

These are the final results on fifty claims from a different synthetic source. GPT-4o had 86.10 percent field F1. Base Qwen scored 55.40 percent, and the revised QLoRA model scored 68.32 percent. Schema compliance was one hundred percent for GPT-4o, ninety-six percent for base Qwen, and ninety-eight percent for adapted Qwen. Both Qwen runs used the same RTX A6000 GPU class and software versions. The adapter gained 12.92 F1 points over base Qwen, but it remained 17.78 points below GPT-4o. Mean generation time for Qwen rose from 7.88 to 13.51 seconds per claim, about 1.71 times as long. GPT-4o's 2.84-second average includes API and network time, so it is an operational observation rather than a controlled hardware speed test.

## Slide 6

The gain needs an uncertainty check. I resampled entire claims ten thousand times, using the same sampled indices for base and adapted Qwen. On the new fifty-claim set, the ninety-five percent paired interval for the gain was plus 9.61 to plus 16.11 percentage points. It stays above zero for this frozen synthetic set. On the earlier thirty-claim benchmark, the gain was only 1.92 points and its interval crossed zero. I had inspected the thirty-claim errors while designing the revised training corpus, so that earlier score is a development comparison. The new set was frozen before final inference, but its references were created with source-structured suggestions and reviewed by an assistant, without an independent human reviewer. This supports a result on a different synthetic source, not a claim about real insurance intake.

## Slide 7

Here is one final-set example. In a storm notice, the narrator describes damage to a house but gives no dollar estimate or property value. Base Qwen invented fifteen thousand dollars in damage and a five-hundred-thousand-dollar property value. Adapted Qwen removed the property value but still invented fifty thousand dollars in damage. GPT-4o did not invent an amount. Under the fixed scorer, each extra non-null amount is a false positive. Across all fifty claims, extra non-null field mismatches fell from three hundred twenty-six for base Qwen to two hundred forty-one for the adapter; wrong-value mismatches fell from fifty-seven to twenty-one. I reviewed fifteen narratives and also found tradeoffs: the adapter sometimes missed a supported house or flat descriptor. Some water-leak categories and object choices expose limits in the schema and references rather than clear model mistakes.

## Slide 8

In conclusion, I completed the shared extraction pipeline, two QLoRA experiments, and a three-model test on fifty separately sourced synthetic claims. The revised adapter gained 12.92 field-F1 points over base Qwen on the new set, while GPT-4o led the overall comparison. The saved responses and evaluation code make these results reproducible without another paid inference run. I see three useful extensions. First, I would apply the same workflow to vehicle, household-contents, and liability claims. Second, I would run a controlled study of training-data size and document variety using the two completed corpora as a starting point. Third, I would release the verified adapter and build an interactive demonstration that follows a claim from narrative to JSON and field score. Collaboration with claims professionals could then bring expert-labeled real notices into a new evaluation. Thank you.
