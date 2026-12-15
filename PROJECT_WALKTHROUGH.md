# Gordon RAMsay — what we built and what we learned

Gordon RAMsay takes a short cooking video and tries to reconstruct a recipe. It collects evidence about ingredients, actions, quantities and times, then puts the steps in chronological order. Each step keeps a timestamp so a viewer can jump back to the video and check it.

The most interesting computer vision question turned out to be **when is an egg actually frying?** A cook can show the finished egg at the beginning, cut to the pan, then show the same egg on a plate. Recognizing an egg in all three shots still leaves us with the problem of finding the cooking step.

Our strongest result across 18 videos came from making the model consider a sequence of frames together. That cut 65 predicted frying intervals down to 20 and increased the number of correctly located intervals from 10 to 12. The simpler color detector still won on our three designated test clips. Both results matter when deciding whether to use the new model in the app.

**Start with the [42-second demo](runs/experiment/localization/frying-demo.mp4).** The moving white line shows the current video time. The top bar shows the annotated frying interval. The other bars show predictions from the earlier color method and the learned model.

## 1. How the recipe pipeline works

Each extractor writes an observation with a label, a source and a start and end time. For example, an ingredient detector might spot an egg at 5.5 seconds. Speech recognition might pick up “flip it over” later in the clip. The recipe builder keeps those observations separate so the time someone speaks can differ from the time they perform the action.

| Source | What it contributes | A limitation we observed |
| --- | --- | --- |
| Whisper | English narration, including spoken instructions and measurements | Across five pasta clips, the speech parser recovered one ingredient and no steps. |
| EasyOCR | Words and numbers displayed on screen | It read “Add 2 cups tomatoes” in an early run, but the parser missed the plural when extracting the quantity. |
| YOLOv8n trained on Open Images | Ingredient names from detected objects | It labeled shaped pasta dough as egg. The recipe did contain eggs, so clip-level scoring hid the error. |
| CLIP | Scores for how closely a frame resembles phrases describing cooking actions | It interpreted a finished-dish preview as mixing pasta with sauce. |
| Our visual and temporal methods | Evidence about the pan, the food, motion and the duration of an action | A sustained view of a plated egg can still look like active frying. |

The [recipe builder](gordon_ramsay/recipe.py) sorts actions by time, combines repeated ingredient names and leaves a quantity blank when evidence is missing or contradictory. It preserves the original measurements for review. A 15-second video can describe a two-minute cooking step, so the clip length and the cooking time are separate.

The **upload app** supports speech and color detection by default. Start it with `--research` to use OCR, YOLO and CLIP. Egg mode applies the learned classifier and fixed-cost decoder. Pasta mode smooths CLIP scores. The optional local language model can select steps from those observations. It keeps the original timestamps and measurements, and the app shows the full instructions alongside its selections.

## 2. What we labeled and how we tested it

We used 13 egg clips and five pasta clips. The egg videos include a plated-only example, an over-medium flip and three demonstrations edited into a single video. The pasta clips let us test how often a detector mistakes other cooking activity for egg frying.

The egg references contain 14 frying intervals. The pasta references contain 60 action labels, including draining penne, kneading dough and adding tomatoes. The pasta annotations came from AI-assisted review of frames sampled every one or two seconds. Their boundaries are approximate, and the ingredient lists are incomplete.

For the frying experiment, we sampled **933 frames at two frames per second**. We kept whole videos together because two frames taken half a second apart can be nearly identical. Splitting those frames randomly could let the model see the same kitchen, pan and egg during training and testing.

- Three designated test videos stayed out of every model fit. We trained on 837 frames from the other 15 clips and evaluated on 96 test frames.
- For each of the other 15 videos, we held that video out and trained on the remaining 14. That produced a prediction for every clip from a classifier that had never trained on it.
- We had already seen these clips when choosing the task and prompts. The results are exploratory. New videos from different creators would give us a stronger test.

## 3. What we built for the vision experiment

### Find regions that resemble an egg in a pan

The [color detector](gordon_ramsay/visual.py) converts the frame to HSV, which separates color, saturation and brightness. It looks for compact yellow-orange regions that could be yolks, then checks for nearby white pixels and a darker pan. A second version accepts weaker evidence near repeated clear detections, which can help when the egg white is still translucent.

Tomatoes in a shiny pan fooled this method. In the garlic and basil spaghetti clip, it predicted egg frying from 7 to 10 seconds while the cook was crushing tomatoes.

### Add scene context and motion

We kept the pretrained CLIP model fixed. For each sampled frame, we measured how closely it matched seven descriptions, including eggs frying, an egg on a plate, an empty pan and pasta cooking. Those seven scores let a small classifier learn how much each description matters.

We added two color indicators and two motion measurements, giving the classifier **11 inputs per frame**. One motion measurement tracks brightness changes. The other uses optical flow to estimate how pixels move between frames. We subtract the typical movement across the image to reduce the effect of a camera moving sideways. Zooms, cuts and hands passing in front of the pan can still affect the result.

We trained a class-balanced ridge regression model to give frying frames positive scores and other frames negative scores. Each class received half the training weight. This kept the more common class from dominating the fit. The code computes normalization statistics using only that fold’s training videos.

### Turn frame scores into cooking intervals

Suppose a spatula briefly hides the yolk. Independent predictions might say **frying → frying → stopped → frying**. That single uncertain frame can split one useful recipe step into two.

We used dynamic programming to find the sequence that best agrees with the frame scores while charging a penalty every time the label switches. We compared two rules.

- **Fixed cost.** Every switch costs 0.6. A brief interruption needs enough evidence to justify switching off and back on.
- **Cut-aware cost.** A large brightness change lowers the penalty because it might mark a video edit. This also makes it easier to split an action when the camera moves.

Both methods can look ahead in the recording. The implementation is in [localize.py](gordon_ramsay/localize.py).

## 4. How to read the results

**Frame F1** balances how often a predicted frying frame is correct with how many real frying frames the model finds. **Temporal IoU** measures the duration shared by a prediction and a reference divided by the duration covered by either. A prediction from 5 to 15 seconds against a reference from 5 to 10 seconds has an IoU of 0.5.

**Segment F1** rewards finding whole intervals. A match needs IoU of at least 0.5, and each reference can match only one prediction in order. This penalizes a model that breaks one action into many pieces.

| Method across all 18 clips | Frame F1 | Mean best IoU | Correct intervals / predicted | Segment F1 |
| --- | ---: | ---: | ---: | ---: |
| Original color detector | 65.7% | 47.5% | 8 / 17 | 51.6% |
| Color with temporal grouping | 63.6% | 51.8% | 8 / 20 | 47.1% |
| Best matching CLIP prompt | 70.0% | 66.0% | 11 / 61 | 29.3% |
| Learned CLIP scores | 71.7% | 64.8% | 10 / 72 | 23.3% |
| Learned scores plus color | 74.6% | 66.1% | 11 / 59 | 30.1% |
| All 11 inputs, independent frames | 73.7% | 66.4% | 10 / 65 | 25.3% |
| All inputs with fixed cost | **78.5%** | **71.5%** | **12 / 20** | **70.6%** |
| All inputs with cut-aware cost | 76.3% | 67.2% | 11 / 33 | 46.8% |

The cleanest comparison is between the last three rows. They use the same frame scores. Changing how we join frames into intervals accounts for the difference. Motion alone slightly lowered frame F1. The biggest gain came from preventing brief score changes from repeatedly splitting a cooking step.

We also resampled whole videos 10,000 times to see how sensitive the result was to the particular clips. The middle 95% of the fixed-cost model’s frame F1 gains over independent predictions ranged from 0.6 to 9.2 percentage points. This check reused the fitted predictions, so it leaves out uncertainty from retraining and labeling.

![Comparison of eight methods on frame F1, overlap and segment F1](runs/experiment/localization/ablation.png)

## 5. Where the model succeeded and failed

In the three-egg demonstration, the second frying step lasted from 28 to 31 seconds. Temporal color predicted 18.5 to 38.5 seconds. The fixed-cost model predicted 27.5 to 30.5 seconds and matched all three demonstrations.

The over-medium video shows the opposite problem. The reference starts at 5 seconds, but the fixed-cost model started at the opening preview and kept predicting frying until 10.5 seconds. It also marked the first 4.5 seconds of the plated-only clip as frying.

On the **three designated test clips**, the original color detector achieved 86.0% frame F1 and matched both frying intervals. The fixed-cost model achieved 70.8% and matched one. With only two positive intervals in that group, a single mistake changes the result substantially.

![Source frames and predicted frying intervals for three contrasting cases](runs/experiment/localization/timelines.png)

## 6. Did the recipes get better?

Combining speech and OCR recovered 21 of 52 reference ingredients. Adding unfiltered visual evidence increased that to 25, raising ingredient F1 from 53.2% to 60.2%. Requiring repeated detections lost some ingredients that were visible only briefly.

The pasta experiment also exposed a tradeoff. Averaging CLIP scores across three frames reduced predicted actions from 113 to 70. Ordered-step F1 improved from 20.8% to 26.2%, while correctly timed matches fell from eight to four. The 14 action prompts covered only 30 of the 60 annotated steps.

For the final check, we kept speech, OCR and YOLO fixed and swapped only the frying predictions. Both temporal color and the fixed-cost classifier recovered **16 of 100 ordered recipe steps**. Better timing can make a video easier to navigate, but the recipe still lacks many instructions. Recognizing more cooking actions is the largest remaining gap.

## 7. What happened in the final checks?

The classifier found the sandwich video's egg-frying step at 28.5–31 seconds. The testing-branch reference starts at 27.5 seconds. It produced no frying detections on the four other new videos. That gives us one positive example beyond the main study.

On the original 18 clips, the local Qwen model reduced 31 candidate steps to 13. Ordered matches fell from 16 to six. This is why the interface keeps the original instructions visible. A model that is allowed only to select existing steps cannot recover actions that the detectors missed.

## 8. Where to find the work

- [README and reproduction commands](README.md)
- [Per-video localization scores](runs/experiment/localization/clips.csv) and [predicted intervals](runs/experiment/localization/timelines.json)
- [Multimodal experiment results](runs/experiment/summary.csv) and [comparison code](gordon_ramsay/experiment.py)
- [Pasta action classifier](gordon_ramsay/pasta_actions.py) and [pasta references](examples/pasta/manifest.json)
- [Tests for the classifier and decoder](tests/test_localize.py)

The figures, video and results live under the local `runs/` folder, which Git ignores. The README explains how to regenerate them. The walkthrough describes the project as a whole. For the course report, the team should separately identify each member’s contributions and acknowledge the pretrained models, external libraries and Codex assistance.
