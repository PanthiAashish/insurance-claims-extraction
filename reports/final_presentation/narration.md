# Final presentation narration

This is a first-person script for the **10-slide deck**. At a normal speaking pace, with short pauses on the code and results slides, the recording should take about **7–8 minutes**. The assignment requires a 5–10 minute recording.

**Recording cues (not spoken):** Keep the slides visible. Slides 4 and 5 show large code samples; point to each line as you explain it. Both slides have a clickable link to the complete file on GitHub. On slide 6, point to the claim text and saved JSON values. Record a new video with this deck; the older MP4 has the earlier slides.

## Slide 1

Hello, I am Aashish Panthi. My project is about reading an insurance claim and pulling out the important facts. I wanted to see whether training a smaller model for this task would make it more accurate. I compared the smaller model before and after training, and I also compared it with GPT-4o. I will show the plan, the code I built, one example from my test set, and the final results. The GitHub link for the project is at the bottom of this slide.

## Slide 2

An insurance claim often starts as a paragraph written by a person. It may mention a date, a policy number, a building, and damage. My program turns that paragraph into fixed fields in JSON. A key rule is that the model should leave a field empty when the claim does not give the answer. My original plan was to compare base Qwen, Qwen trained with QLoRA, and GPT-4o on the same claims. I would check the values, the JSON format, the time, and the estimated cost. I first used 30 synthetic claims while developing the method. For the final test, I used 50 new synthetic claims from a different source.

## Slide 3

I built a full path from claim text to a score. The schema lists the fields each model must fill in. All three models receive the same extraction instructions. I made two training sets, each with 1,000 training claims and 200 validation claims. After the first QLoRA run, I used the errors I found to make a better second training set. I completed both training runs and saved the raw model answers. I also prepared the separate 50-claim test set and checked it against my training files for overlap. Finally, the evaluation code reads those saved answers, checks the JSON, and scores each field. This means I can check the results again without paying to run the models again.

## Slide 4

Here is the actual training code, shown large enough to read. The minus one hundred values cover the prompt. This tells the training system to ignore the prompt when it measures error. The model still reads the claim, but the part it learns to write is the JSON answer. I trained a small adapter on Qwen rather than changing every model weight. I chose the saved checkpoint using validation loss. The blue link opens the complete training file on GitHub.

## Slide 5

This is the actual evaluation code. First, it reads the raw answer saved for each claim. The validate-output function checks whether the answer is valid JSON in the expected structure. Next, score-example compares each extracted field with the reference field. The same code scores all three models. It also means I can check the final numbers again from saved files without running the models again. The blue link opens this evaluation file on GitHub.

## Slide 6

Here is one example from the 50-claim test. Claim 47 is about vandalism. The text gives policy number PZ-PBI-500000100. It does not give a dollar amount for the damage. The slide shows two fields from the saved answers. Base Qwen changed the policy number and added an amount of 15,000 dollars. Adapted Qwen kept the stated policy number and left the amount empty. Under the scoring code, an extra amount counts as one false positive. A wrong policy number counts once for the missing correct number and once for the extra wrong number. The links at the bottom open the scoring code and both saved JSON files, so you can check this example.

## Slide 7

Here are the results for all 50 claims. The score called field F1 combines how many correct fields the model found with how many wrong fields it added. GPT-4o scored 86.10 percent. Base Qwen scored 55.40 percent. Qwen with the revised adapter scored 68.32 percent. So the adapter improved Qwen by 12.92 points. GPT-4o still had the highest score. Almost all answers followed the required JSON structure: 100 percent for GPT-4o, 96 percent for base Qwen, and 98 percent for adapted Qwen. The two Qwen runs used the same GPU type. The time numbers are shown, but GPT-4o runs through an API, so its time also includes the network.

## Slide 8

I also checked how steady the improvement was across claims. I repeated the comparison many times by drawing whole claims from the test set, using the same draws for both Qwen versions. The estimated range for the gain was 9.61 to 16.11 points. That range stays above zero on this test set. The earlier 30-claim development set showed a smaller gain of 1.92 points, and its range included zero. I used that earlier set to improve the training data, so I treat it as development work. The final 50 claims came from another synthetic source and were fixed before the model runs. Their reference answers were checked with source information and an assistant review, without an independent human reviewer. These results describe the synthetic test, not real insurer claims.

## Slide 9

I looked at 15 individual claims to understand the errors. In one storm claim, the notice gives no damage amount or property value. Base Qwen invented 15,000 dollars of damage and a 500,000-dollar property value. Adapted Qwen removed the property value but still invented 50,000 dollars of damage. Across all 50 claims, extra filled fields fell from 326 with base Qwen to 241 with adapted Qwen. Wrong values fell from 57 to 21. This helps explain the score gain: the adapter made fewer unsupported guesses. I also found cases where it missed a detail that was present. The saved examples and my error review make those patterns visible.

## Slide 10

I completed the extraction code, two QLoRA training runs, and the final three-model test. On the new 50-claim set, the revised adapter improved Qwen by 12.92 field-F1 points, while GPT-4o led overall. The repository includes the code and saved answers behind these numbers. Next, I would try the same method on vehicle and household claims, test how training-set size changes the result, and build a simple demo that shows a claim becoming JSON. I would also work with insurance experts to test on real claims with expert labels. Thank you.
