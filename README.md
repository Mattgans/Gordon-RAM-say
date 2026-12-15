# Gordon RAMsay

CS 543 project that converts short cooking videos into structured recipes. The first milestone is a clip under one minute with up to three ingredients and one cooking action, such as frying an egg.

## Vision study: when is an egg actually frying?

The same golden and white regions appear in a frying pan, on a plate and
in pasta footage. We tested whether a video model could use scene context
and motion to distinguish these cases and predict the start and end of
active frying. This experiment trains a small supervised classifier on
frozen features. The earlier multimodal study below used pretrained models
without fitting a classifier.

### Protocol

The positive class is the annotated first-side frying interval, including
covered phases where labeled. Everything outside those intervals is
negative, including finished-dish previews. The plated-only egg and five
pasta clips have no positive intervals. The three previously designated
test clips are excluded from every fit. For each remaining clip we fit on
the other 14 non-test videos. For each designated test clip we use all 15
non-test videos. All frames of a video stay together. Prior inspection of
these clips informed the task and prompts, so the test results are
exploratory. The split controls frame leakage but cannot establish transfer
to new creators.

1. At 2 samples/s, compare frozen CLIP ViT-B/32 embeddings to seven text
   prompts covering frying, serving, preparation, empty pans, pasta and
   presenters. The zero-shot baseline predicts frying when either of the
   two frying prompts wins. The learned baseline uses all seven cosine
   similarities. See [Radford et al., ICML 2021](https://proceedings.mlr.press/v139/radford21a.html).
2. Add two HSV and connected-component indicators for strong and weak
   yolk/pan evidence. Then add grayscale frame difference and dense
   Farnebäck optical flow on 96 × 128 samples. Subtract the spatial median
   flow vector before measuring median residual speed to reduce camera
   translation. Large cuts, zooms and steam can still mimic motion.
3. Standardize using training frames only. Fit ridge regression to labels
   −1 and +1, assigning each class half the total weight. We minimize
   weighted squared error plus 0.1 times the squared slope norm and leave
   the intercept unpenalized. The sign of the score gives a frame label.
4. Decode the whole sequence with dynamic programming. For signs
   y(t) ∈ {−1,+1} and scores s(t), maximize the sum of y(t)s(t) minus
   a cost for each label change. Compare a constant 0.6 cost with
   0.6 × max(0, 1 − D(t)/55), where D is mean absolute grayscale change
   on the 0–255 scale. The latter allows an inexpensive switch at an edit.
   The cutoff comes from the existing shot detector. No parameter sweep
   was used. Both decoders use future evidence.

### Localization results

We scored 933 sampled frames from 18 videos and 14 reference frying
intervals. Each non-test fold trained on 718–819 frames. The designated
test model trained on 837 frames and predicted the other 96. Counts exclude
other cooking actions. Frame F1 pools positive-frame decisions. Mean best
IoU averages each reference interval's highest overlap, using zero for
misses. Segment F1 requires an ordered one-to-one match at IoU ≥ 0.5.
Negative clips count once if any sample was falsely marked as frying.

| Visual method | Frame F1 | Mean best IoU | Matches / predictions | Segment F1 | Negative clips triggered / 6 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Color | .657 | .475 | 8 / 17 | .516 | 1 |
| Temporal color | .636 | .518 | 8 / 20 | .471 | 3 |
| CLIP prompt winner | .700 | .660 | 11 / 61 | .293 | 4 |
| Learned CLIP scores | .717 | .648 | 10 / 72 | .233 | 6 |
| Add color | .746 | .661 | 11 / 59 | .301 | 4 |
| Add motion and frame difference | .737 | .664 | 10 / 65 | .253 | 4 |
| All cues with fixed transition cost | **.785** | **.715** | **12 / 20** | **.706** | 2 |
| All cues with cut-aware cost | .763 | .672 | 11 / 33 | .468 | 2 |

**The main gain came from suppressing fragmentation.** With the same
classifier, the fixed cost reduced 65 predicted segments to 20 and increased
matches from 10 to 12. Adding motion alone lowered frame F1. Allowing cheap
switches at large brightness changes split the first egg in Three Levels
into 7.5–11 s and 12–14 s. The fixed decoder produced 7.5–14 s and matched
all three demonstrations. A large frame difference can come from a moving
hand or camera as well as a true transition.

Across 10,000 paired video bootstrap draws (seed 543), the central 95%
interval for the fixed decoder's frame F1 gain over temporal color was
[.015, .306]. Against the identical classifier without decoding it was
[.006, .092]. These resample fixed predictions. They omit uncertainty
from refitting, prompt design and annotation errors.

**The test subset reverses the pooled ranking.** On its three clips, color
achieved .860 frame F1 and matched 2/2 spans with two predictions. The fixed
decoder achieved .708 and matched 1/2 with three predictions. It started
the over-medium clip at 0 s instead of 5 s and called the first 4.5 s of
the plated-only clip frying. The cut-aware variant achieved .721 and matched
2/2 with five predictions. Prior inspection, just two positive intervals
and six negative clips overall limit any accuracy claims.

**Recipe utility.** Swapping the frying spans in raw fusion while holding
OCR, speech and YOLO fixed left both temporal color and fixed cost at 16
ordered matches from 31 predictions against 100 steps. Cut-aware decoding
produced 44 steps with 16 matches. Better temporal alignment can help a
viewer jump to a step, yet the system still misses most other cooking verbs.
The baseline ordered metric ignores timing and can award credit for the
right action at the wrong moment.

### Reproduction

Use the CLIP and video dependencies in the experiment setup below. Run from
the repository root. The first command reads the 18 local videos. The second
uses only cached features and annotations. The recipe comparison additionally
requires the earlier raw fusion outputs.

```powershell
python -m gordon_ramsay.localize extract
python -m gordon_ramsay.localize score
python -m gordon_ramsay.localize recipes
python -m pip install matplotlib
python -m gordon_ramsay.figures
python -m gordon_ramsay.demo
python -m unittest discover -s tests
```

See `runs/experiment/localization/` for per-video feature arrays, `clips.csv`,
`timelines.json`, recipe evidence and the two PDF/PNG figures. Open a
prediction with `python -m gordon_ramsay runs/experiment/localization/over_medium_egg-recipe-evidence.json`.
The exported recipe evidence uses the fixed-cost predictions.
Research uploads use a single fit on all 15 non-test videos. Cross-validation
uses separate fits, so a training-clip upload is not a held-out evaluation.

### Five additional videos and grounded recipe selection

We fetched the team's testing branch at `f4de49f` and copied its five extra
MP4s and annotations into `runs/transfer`. The branch also contains a YOLO
training utility, action probe and recipe generator. The numbers here use
the local classifier and constrained selector described below. For a fresh
checkout, run `git fetch origin testing`, then `python -m gordon_ramsay.prepare_transfer`.
Run `python -m gordon_ramsay.localize transfer` after the main feature pass.
The 837-frame fit located the sandwich egg at 28.5–31 s against 27.5–31 s
(IoU 0.714). No frying was predicted on the four negatives. These 305
samples are separate from the original 933. See `localization/transfer.json`
under `runs/experiment`.

After running the recipe comparison, start [Ollama](https://ollama.com/),
install the model with `ollama pull qwen3.5:0.8b`, then run
`python -m gordon_ramsay.grounded`. The local model selects indices from
timestamped observations. Code rejects invalid IDs, restores chronological
order and preserves ingredients and measurements. Temperature was zero with
seed 543. The deterministic builder recovered 16/100 ordered steps from 31
candidates. Selection recovered 6/100 from 13, leaving only five clips with
instructions. See `runs/experiment/localization/selection-scores.json`.
The app retains the full list alongside the comparison.

The paper source is `report.tex`. After rendering the figures, run
`pdflatex -output-directory=runs report.tex` twice. Confirm the actual
individual contributions, original clip credits and external demonstration
URL before submission. Human ratings have not been collected.

The demo uses PyAV from the speech environment to write a silent 1280 × 720
H.264 video at 10 fps. In `runs/experiment/localization/frying-demo.mp4`,
the cursor follows the source clip clock while the bars show the reference,
temporal color and fixed-cost predictions. The excerpts cover three eggs
(20–38 s), garlic basil spaghetti (3–13 s) and the over-medium egg (0–14 s).
The overlay uses predictions from the same 2 fps experiment. Playback at
10 fps does not add model observations. The demo is local and requires a
shareable external link for the course report.

The experiment code, evaluation and annotations were developed with Codex
assistance. The project uses [OpenCV](https://github.com/opencv/opencv)
for video and flow, [NumPy](https://numpy.org/) for fitting and decoding,
[PyAV](https://pyav.org/) for encoding and [Matplotlib](https://matplotlib.org/)
for figures. The source archive excludes model files, libraries and videos.

## Run the recipe baseline

From the repo root, run with Python 3.10 or newer.

```powershell
python -m gordon_ramsay examples/fried_egg.json
python -m gordon_ramsay examples/fried_egg.json --format markdown
python -m gordon_ramsay.generate examples/fried_egg_nonstick.json --format markdown --compare
python -m gordon_ramsay.pipeline "Short Videos/Eggs/The Perfect Fried Egg.mp4" --output-dir runs/pipeline
```

The recipe baseline uses only the Python standard library. The synthetic example uses manually written evidence. The baseline produces ingredients, chronologically sorted action steps, and explicit text evidence as JSON. `gordon_ramsay.generate` adds step consolidation across modalities, inline temperature/cook-time attachment, Markdown recipe formatting, grounding verification (`--compare`), and an optional LLM adapter (`--llm-url` / `--llm-model` for OpenAI-compatible or Ollama endpoints, or `--hf-model` for local Hugging Face `transformers`). `gordon_ramsay.pipeline` runs extraction, recipe synthesis, grounding audit, and reference evaluation (including `--quality` completeness/clarity metrics) in one command, or across all annotated clips with `--all`.

The first real-video reference is `examples/nick_digiovanni_fried_egg.json`. It covers the 49.9-second clip `Short Videos/Eggs/How To Fry The Perfect Egg NickDiGiovanni.mp4`. Action boundaries are approximate. The `ocr` event comes from a caption read by hand at 43.23 seconds and describes cooking the second side. Quantities and temperature are left unspecified in this reference.

## Sample frames from a video

```powershell
python -m pip install -r requirements-video.txt
python -m gordon_ramsay.video data/fried_egg.mp4 --interval-seconds 0.5
```

Use a constant-frame-rate clip. The CLI prints timestamps in seconds, and model adapters can call `sample_frames` to get each timestamp with its decoded BGR image. Timing uses the file's frame-rate metadata, so convert variable-frame-rate clips before using them for timestamped evaluation.

## Run the caption baseline on the reference clip

Use a clean Python environment. Install CPU or CUDA PyTorch for your machine, then install the OCR requirements. EasyOCR downloads its English weights to `weights/easyocr/` on first use.

```powershell
python -m pip install -r requirements-ocr.txt
python -m gordon_ramsay.extract "Short Videos/Eggs/How To Fry The Perfect Egg NickDiGiovanni.mp4" --ocr --ingredient egg --ingredient oil --output runs/fried-egg-evidence.json
python -m gordon_ramsay runs/fried-egg-evidence.json
python -m gordon_ramsay.evaluate runs/fried-egg-evidence.json examples/nick_digiovanni_fried_egg.json
```

The OCR baseline reads English captions for ingredient mentions from the supplied vocabulary, explicit measurements, and simple imperative actions. An ingredient mention is a candidate, since captions can mention ingredients the cook does not use. Use `--gpu` with a CUDA-enabled PyTorch install.

For visual ingredient evidence, install `requirements-yolo.txt` and pass `--weights weights/ingredients.pt` with a locally available Ultralytics detection checkpoint trained to recognize the supplied ingredient names, or `--open-vocab-weights weights/yolov8s-worldv2.pt` to run open-vocabulary `YOLOWorld` detection with `--min-visual-hits 2` temporal persistence. Pass `--ingredient` once per allowed class. You can combine adapters in one run. The repository ships no ingredient checkpoint. To prepare a Roboflow YOLOv8 dataset zip, train `weights/ingredients.pt`, and measure clip-level ingredient precision/recall:

```powershell
python -m gordon_ramsay.yolo_train prepare --zip "FOOD-INGREDIENTS dataset.v1i.yolov8.zip"
python -m gordon_ramsay.yolo_train train --epochs 40 --imgsz 640
python -m gordon_ramsay.yolo_train eval-clips --weights weights/ingredients.pt
python -m gordon_ramsay.yolo_train eval-clips --open-vocab-weights weights/yolov8s-worldv2.pt
```

For English speech evidence, install `requirements-asr.txt` and add `--asr-model base.en`. Faster Whisper downloads the model to `weights/whisper/` on first use. It supplies transcript segment timestamps to the same measurement and instruction parser. Segment timestamps describe when an instruction was spoken.

On the 49.9-second reference clip, the CPU speech baseline matched both ingredients from the supplied vocabulary and the cook-time range. It recovered one of four action labels, `flip`. This single-clip run measures the text baseline against the manual reference.

A three-frame OCR smoke test completed on CPU with `--interval-seconds 21.6`. It missed the reference range. A closer frame check showed OCR reading the seconds suffix `S` as `8`. The sparse run verifies execution and gives limited evidence about OCR accuracy.

The evaluator reports precision and recall for ingredient names, action occurrences, ordered action occurrences, localized ordered steps, and measurements. Ordering uses the longest common subsequence of action IDs. Localization also needs at least 50% temporal intersection over union and excludes speech and caption timestamps. Numeric cooking durations match across equivalent units and abbreviations. Other measurements use case-insensitive text matching. An undefined denominator yields `null`.

## Run the visual frying baseline

```powershell
python -m pip install -r requirements-video.txt
python -m gordon_ramsay.extract "Short Videos/Eggs/How To Fry The Perfect Egg NickDiGiovanni.mp4" --visual-fry --interval-seconds 1 --output runs/fried-egg-visual.json
python -m gordon_ramsay.evaluate runs/fried-egg-visual.json examples/nick_digiovanni_fried_egg.json
```

This CPU baseline detects a yellow yolk surrounded by egg white and a dark background in the central crop. It groups persistent detections into a frying span. The thresholds were developed on the Nick DiGiovanni clip, where it predicted 15–36 seconds against the annotated 13–34 seconds, for 0.83 temporal intersection over union.

The unchanged detector predicted 2–9 seconds and 20–42 seconds on the second clip, `Short Videos/Eggs/The Perfect Fried Egg.mp4`. Its annotated frying step is 18–37.3 seconds, giving the second prediction 0.72 temporal intersection over union. The opening montage produced a false positive, and the main prediction continued into plating. The reference in `examples/the_perfect_fried_egg.json` covers the main demonstration. The on-screen temperatures describe when parts of the egg set, and the reference leaves the pan temperature unspecified.

Add `--respect-shot-cuts` to try an experimental variant that splits spans at large frame-to-frame brightness changes and requires four seconds of persistent detections. At one frame per second, this reduced the second clip to a single 20–38 second detection and raised its best overlap to 0.86. On the Nick DiGiovanni clip, it split one frying step into 17–25 and 32–36 seconds, dropping the best overlap from 0.83 to 0.38. The default still uses the original grouping. These two clips were used to develop the variant.

Two additional clips were held out from tuning. Both variants used one frame per second. Times are video time, including for the timelapse.

| Held-out clip | Annotated yolk-side-up frying | Default prediction | Shot-aware prediction |
| --- | --- | --- | --- |
| Non-stick pan | 12.5–16.5 s | 14–16 s, 0.50 IoU | No detection |
| Timelapse | 4.5–19.3 s | 14.01–19.99 s, 0.34 IoU, plus a plating false positive | 14.01–19.99 s, 0.34 IoU |

The shot-aware variant removed the timelapse plating false positive. Its four-second persistence rule also removed the short true detection in the non-stick clip. Both variants started late in the timelapse because the egg whites stayed translucent early on. The manual references are `examples/fried_egg_nonstick.json` and `examples/fried_eggs_timelapse.json`.

Add `--asr-model base.en --ingredient egg --ingredient oil` to the extraction command to combine visual and speech evidence. Use a separate output path for the combined results.

The combined run matched 2 of 4 ordered steps, up from 1 with speech alone. It matched both ingredients from the supplied vocabulary and the cook-time range. Only the visual frying step has a localized action span.

### Temporal frying experiment

Pass `--temporal-fry --interval-seconds 0.5` in place of
`--visual-fry` to try the temporal variant. It uses weaker yolk and pan
evidence within two seconds of repeated clear detections. The original
detector remains the default visual baseline.

Both modes used the same half-second sample interval. The table reports the
best temporal intersection over union with each reference frying span.

| Split | Clip | Reference (s) | Baseline span (s) and IoU | Temporal span (s) and IoU |
| --- | --- | --- | --- | --- |
| Development | Griddle | 6–17.5 | 4–17 (0.82) | 2–17 (0.71) |
| Development | No oil | 2–9.5 | 2–9.5 (1.00) | 2–9.5 (1.00) |
| Development | The Trick | 4.5–12 | No detection (0.00) | 0–10.5 (0.50) |
| Test | Sunny-side-up pour | 7–22.5 | 3–23 (0.78) | 3–23 (0.78) |
| Test | Over-medium | 5–9.5 | 6.5–12 (0.43) | 4.5–12 (0.60) |
| Test | Plated ASMR | No frying | No detection | No detection |

The temporal variant improved onset on the over-medium clip, but both methods
continued 2.5 seconds past the annotated first-side endpoint. The development
results also show that weak evidence can pull a prediction into preview
footage. The small test group measures these clips only.

The challenge clips use the same half-second sampling. Each row gives the best
IoU for a single annotated frying interval.

| Clip | Reference (s) | Baseline IoU | Temporal IoU |
| --- | --- | --- | --- |
| Three levels, first egg | 8.5–13 | 0.47 | 0.39 |
| Three levels, second egg | 28–31 | 0.00 | 0.18 |
| Three levels, third egg | 41–50.5 | 0.21 | 0.21 |
| Sunny-side-up with butter | 5.5–10.033 | 0.54 | 0.41 |
| Breakfast Goals | 0.5–8.667 | 0.24 | 0.37 |

The temporal variant recovered the second demonstration, but its prediction
ran from 21.5 to 38 seconds. Both modes detected an extra span at 52–56.5 seconds
after the last annotated interval. On Breakfast Goals, both stopped at 4 seconds
while frying was still visible at the end of the clip.

### Multi-second window frying experiment

Pass `--window-fry --interval-seconds 0.5` to `gordon_ramsay.extract` to run
the multi-second sliding-window detector (`window_frying_spans`). It combines
wider cookware-ring darkness checks with shot-cut rate limits, nearest-neighbor
yolk displacement tracking, and transfer-transition breaks.

To compare `visual`, `temporal`, and `window` across all 18 annotated real clips and
track false-positive spans and seconds:

```powershell
python -m gordon_ramsay.benchmark --save-runs runs/benchmark --output runs/benchmark-summary.json
```

At `--interval-seconds 0.5` across the four dataset groups (`development`,
`earlier`, `test`, and `challenge`):

| Split | Clips | Visual IoU (FP s) | Temporal IoU (FP s) | Window IoU (FP s) |
| --- | --- | --- | --- | --- |
| Development | 3 | 0.567 (3.5) | 0.726 (10.0) | 0.803 (0.0) |
| Earlier | 4 | 0.607 (18.89) | 0.612 (23.89) | 0.394 (7.67) |
| Test | 6 | 0.465 (4.5) | 0.539 (23.0) | 0.183 (2.0) |
| Challenge | 5 | 0.227 (27.5) | 0.248 (53.0) | 0.283 (6.5) |
| Overall | 18 | 0.444 (54.39) | 0.499 (109.89) | 0.397 (16.17) |

The multi-second window detector raised `development` mean frying IoU from 0.567
to 0.803 with zero false-positive seconds, raised `the_perfect_fried_egg` from
0.727 to 0.855 (dropping false-positive seconds from 12.20 to 0.00), raised
`sunny_side_up_trick` from 0.00 to 0.80, raised `sunny_side_up_butter` from
0.166 to 0.894, kept `sunny_side_up_asmr`, `candied_pecans`, `almond_creme`,
and `baked_crab_dip` at zero false positives, and cut overall false-positive
duration from 54.39 s (`visual`) and 109.89 s (`temporal`) to 16.17 s
(`window`). On held-out and expanded clips, the heuristic detectors show expected
generalization limits: short or rapidly cut segments (`over_medium_egg`,
`three_levels_fried_eggs`, `fried_egg_nonstick`, and the brief egg-basting step
in `pork_belly_sandwich`) are dropped by `window` (while `temporal` gets
0.222 IoU on `pork_belly_sandwich`), and yellow sugar cookie dough in
`sugar_cookies` triggers `3.0`–`9.0` s of false-positive frying spans.

## Zero-shot action segmentation with CLIP

`gordon_ramsay.actions` recognizes cooking actions beyond egg frying without any
training. Each frame sampled every 0.5 s is embedded with CLIP ViT-B/32
(`weights/clip/ViT-B-32.pt`) and compared with short prompt sets for 25 action
IDs taken from `examples/`. These cover egg steps (`crack`, `fry`, `flip`,
`baste`, `plate`, `heat_pan`, ...) and multi-step verbs (`add`, `stir`, `mix`,
`blend`, `fold`, `roll`, `cut`, `place`, `bake`, `roast`, `slice`, `assemble`,
...). A `background` class covers title cards, talking heads and finished-dish
shots. The decoder then:

1. subtracts half of each action's mean score over the clip, so a step has to
   stand out from the clip's usual scene ("fry" matches every egg shot),
2. averages probabilities over a 2 s window,
3. runs Viterbi decoding with a fixed label-switch penalty, and
4. keeps non-background segments that last at least 1 s with mean probability
   of at least 0.15.

`fuse_action_events` combines the spans with the other modalities. Caption and
speech instructions with the same action ID fold into the overlapping CLIP span,
which keeps the CLIP timing and the more specific text. A CLIP span replaces an
overlapping same-ID span from the egg-frying heuristics.

```powershell
python -m pip install -r requirements-clip.txt
# One clip, actions only
python -m gordon_ramsay.actions "Short Videos/Eggs/Over-Medium Egg!.mp4"
# Inside extraction / the end-to-end pipeline (combinable with the other adapters)
python -m gordon_ramsay.extract "Short Videos/WinterFest Sugar Cookie Recipe.mp4" --clip-actions weights/clip/ViT-B-32.pt --output runs/sugar-cookies-clip.json
python -m gordon_ramsay.pipeline --all --clip-actions weights/clip/ViT-B-32.pt --output-dir runs/pipeline-clip
# Benchmark on all 18 clips: CLIP alone, the earlier run folder, and the two fused
python -m gordon_ramsay.action_benchmark --base-runs runs/multimodal-vlm --output-dir runs/multimodal-clip --output runs/action-benchmark-summary.json
```

The benchmark caches frame embeddings in `runs/clip-cache/`, so changes to
prompts or the decoder rerun in seconds. On CPU, a full run without the cache
takes about 75 s. Fused evidence, recipes and evaluations go to
`runs/multimodal-clip/`, which the recipe browser picks up.

Results are means over clips. "Base" is the existing `runs/multimodal-vlm`
evidence: YOLO-World ingredients, OCR, ASR, and the window frying detector.

| Split (clips) | Variant | Action P | Action R | Ordered-step R | Localized P | Localized R | Recipe completeness |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Overall (18) | Base | 0.584 | 0.382 | 0.382 | 0.591 | 0.169 | 0.623 |
| Overall (18) | CLIP only | 0.539 | 0.565 | 0.550 | 0.374 | 0.351 | 0.224 |
| Overall (18) | Base + CLIP | 0.486 | **0.652** | **0.637** | 0.371 | **0.351** | **0.724** |
| Dev + earlier (7) | Base + CLIP | 0.540 | 0.643 | 0.643 | 0.417 | 0.336 | 0.769 |
| Test + challenge (11) | Base + CLIP | 0.452 | 0.658 | 0.633 | 0.343 | 0.362 | 0.696 |

The decoder settings (smoothing, switch penalty, confidence floor, centering
weight) and the CLIP-over-heuristic fusion rule were chosen by a small grid
search on the 7 development and earlier clips. The 11 test and challenge clips
were scored only afterward. Prompts were written once from the action names and
not tuned. Adding CLIP raises ordered-step recall from 0.38 to 0.64,
doubles localized-step recall, and raises recipe completeness from 0.62 to 0.72.
Precision falls from 0.58 to 0.49 because CLIP adds extra steps.

Per-action recall with CLIP alone (`per_action_recall` in the summary):

- **Recovered:** `fry` 15/15, `add` 3/3, `season` 2/2, `bake` 2/3, and one of
  one for `heat_pan`, `heat_oil`, `roll`, `place`, `fold`, `slice`, `roast`,
  `garnish`, `saute` and `assemble`.
- **Weak:** brief hand actions such as `crack` (1/8), `flip` (1/3) and `plate`
  (3/10), along with `mix` (1/3).
- **Missed:** `cut`, `spread`, `stir`, `blend`, `baste`, `melt_butter` and
  `cook`. The reference also labels one flip as `turn`, which never matches.

Single-frame CLIP misses these short actions because their frames look like the
surrounding `fry` or `add` scene. The next steps are a clip-level video model or
fine-tuning on the annotated spans. Known false positives include CLIP `saute`
between `heat_oil` and `fry` in the Nick DiGiovanni clip, and stray `place` or
`stir` spans in the sugar-cookie preview and outro.

## Cooking action probe

With the CLIP dependencies and checkpoint above, run the trained classifier
on a new video from the repository root. It prints timestamped actions as JSON.
The first run caches frame features for seven annotated egg clips. The classifier
fits on those clips each time. The web uploader still uses its existing modes.

```sh
python -m gordon_ramsay.action_probe --video "path/to/video.mp4"
python -m gordon_ramsay.action_probe --train-split development --train-split earlier
```

The second command benchmarks all 18 clips. Read `splits.held_out.probe_only`
in `runs/action-probe-summary.json` for the six test and five challenge clips
combined. The seven training clips
are scored separately by leaving one out at a time. Omitting both training
flags in benchmark mode instead trains on all other clips.

The probe starts from CLIP text weights and blends its predictions equally
with zero-shot probabilities. We sampled at 2 Hz. To test whether a change
in appearance helps identify short actions, we appended the next frame's
embedding minus the previous frame's embedding (`--motion-lag 1`). We also
tested how readily the decoder switches actions and when it rejects weak spans.

| Probe flags | Matched / predicted | Action precision | Action recall | Localized recall |
| --- | --- | ---: | ---: | ---: |
| Previous default `--min-confidence 0.15` | 19 / 26 | .735 | .498 | .390 |
| New default (confidence .25, switch penalty 4) | 19 / 24 | .802 | .498 | .390 |
| `--switch-penalty 1` | 21 / 37 | .601 | .564 | .502 |
| `--switch-penalty 1 --motion-lag 1` | 21 / 37 | .632 | .548 | .452 |

Counts pool 40 reference actions across the 11 held-out clips. Rates
are per-clip means. Precision excludes empty predictions (candied pecans
for both penalty-4 runs). Localized recall requires order and timing.
The lower penalty recovered two of four cracks versus one at the default,
but produced 16 unmatched predictions versus five. Adding motion reduced
localized recall relative to the same decoder without motion.
Ordered-step recall also fell from .485 to .460 with the stricter default.
On the separate Gigi Hadid pasta clip the default returned no actions.
Penalty 1 predicted sauté at 4–6 s and mix at 6–8.5 s. These predictions
have not been manually verified.

We compared 48 configurations on seven development/earlier clips using the
sum of action and localized F1. The best used penalty 1 and confidence .25
without motion. After reviewing the held-out results we chose penalty 4 and
confidence .25 for fewer false instructions. These are exploratory scores.
Use fresh videos for an independent estimate of that choice.

## Which clips each experiment uses

Both evaluations use the same 13 egg videos in `Short Videos/Eggs/`. The
localization and recipe ablations add five pasta clips from `Short Videos/Pasta/`.
The benchmark and gallery references add five other recipes directly under
`Short Videos/` (almond creme, crab dip, candied pecans, pork belly sandwich
and sugar cookies). Each set has 18 clips, with 23 unique videos across both.
Keep the sets separate when comparing results.

## Recipe browser

Run `python -m gordon_ramsay.gallery` from the repository root, then open
`runs/recipe-gallery.html` in your browser. The page includes a **References**
tab from `examples/` and a **Model Runs** tab from valid extracted evidence
JSONs under `runs/` (with evaluation metrics, side-by-side reference steps,
and raw evidence JSON), linking to the local source clips when available.
Search by title, ingredient, or path, filter by split or run folder, and
select a cooking step to jump to its timestamp. Run the command again after
editing examples or producing new runs.

To generate a recipe from an uploaded video, install the speech and video
dependencies and start the local app from the repository root.

```sh
python -m pip install -r requirements-asr.txt
python -m gordon_ramsay.server
```

Open [the local recipe gallery](http://127.0.0.1:8765/). The first run
downloads Whisper unless you pass an existing model directory with
`--asr-model`. Uploads are processed on your machine and the server deletes
its temporary copy. Generated recipes appear under **Model Runs ? Uploads** for the current browser session.

Uploads can be up to 250 MB. The default server supports speech and color
egg detection. For research modes, install the experiment dependencies,
download the YOLO checkpoint and run the localization feature pass first.
From the project root, start
`python -m gordon_ramsay.server --research --llm-model qwen3.5:0.8b --port 8766`
and open [the research uploader](http://127.0.0.1:8766/). Omit
`--llm-model qwen3.5:0.8b` to skip Ollama. Choose egg or pasta under
**Visual analysis**. Both use all YOLO detections, OCR and speech where
available. Egg mode uses the fixed-cost model. Pasta mode uses smoothed
CLIP labels. The offline pasta fusion table instead requires repeated YOLO
sightings. Both upload modes were exercised through HTTP with real clips.

## Evidence format

Each clip has a `duration_seconds` and an `events` list. All event timestamps are seconds relative to the start of the source clip. Use equal timestamps for a point observation.

| Event kind | Meaning of `label` | Extra fields |
| --- | --- | --- |
| `ingredient` | Canonical ingredient name | |
| `action` | Action label or short instruction | Optional `action_id` for evaluation |
| `quantity` | Explicit measurement | `ingredient`, `source` |
| `temperature` | Explicit temperature | `source` |
| `cook_time` | Explicit cooking duration | `source` |

Every event includes `kind`, `label`, `start_seconds`, and `end_seconds`. Measurement sources are `ocr` or `asr`. Use the same canonical ingredient name in detection and quantity events. Unknown or conflicting quantities appear as `null`, with the original measurements preserved under `text_evidence`. Video timestamps order steps. Explicit cooking durations can exceed clip length because videos may skip elapsed cooking time.

## Do temporal cues improve recipe extraction?

We tested 18 real videos, 13 egg clips and five pasta clips. We trained on
zero project frames. The synthetic `fried_egg.json` fixture is excluded.
Four older egg examples supplement the nine in the split below. All five
pasta clips are exploratory, with 60 action annotations made by reviewing
sampled frames. Their boundaries are approximate to one second, or two for
Bolognese. The annotation pass used AI assistance and needs independent
review. The pasta ingredient lists in `examples/pasta/ingredients.json`
are partial clip-level references based on those frames and visible captions.
An omitted ingredient can count as a false positive. No pasta measurements
were exhaustively annotated. We did not use filenames, preview spans or
reference times as detector inputs.

### Reproduce the comparison

From the project root, use a Python environment with PyTorch and torchvision.
The model commands can run in separate environments. They share JSON files
under `runs/experiment/`. Each collection command overwrites its own cache.
Use distinct video stems across folders and rerun all passes after changing
a video, vocabulary, model or sampling rate.

```powershell
python -m pip install -r requirements-asr.txt -r requirements-ocr.txt -r requirements-yolo.txt
New-Item -ItemType Directory -Force weights
curl.exe -fL https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n-oiv7.pt -o weights/yolov8n-oiv7.pt
python -m gordon_ramsay.experiment vision
python -m gordon_ramsay.experiment speech
python -m gordon_ramsay.experiment ocr
python -m pip install openai-clip==1.0.1 ftfy regex tqdm
python -m gordon_ramsay.pasta_actions
python -m gordon_ramsay.experiment score
python -m unittest discover -s tests
```

1. Sample every 0.5 seconds. Run [Ultralytics YOLOv8n](https://docs.ultralytics.com/datasets/detect/open-images-v7/)
   pretrained on [Open Images V7](https://storage.googleapis.com/openimages/web/factsfigures_v7.html)
   with default prediction settings. Keep classes in the uploader vocabulary,
   mapping `Egg (Food)` to `egg`. The checkpoint lacks garlic and onion.
   The run used Ultralytics 8.4.234 and checkpoint SHA-256
   `3851dfbf39ed2a076b1f39215cc22dba64eb5646f282bf964703785b0bed6a41`.
2. Compare any detection with a persistence rule. Keep a class when it
   appears at two distinct sample times within 0.75 seconds. This tests
   whether discarding isolated detections removes more errors than true
   ingredients. It tracks class presence across frames, without object IDs.
3. Run the temporal frying detector on both groups. Compare every proposed
   span with a stricter rule requiring at least one overlapping YOLO egg
   observation. Pasta provides negative examples for egg frying.
4. Run [Faster Whisper](https://github.com/SYSTRAN/faster-whisper) base.en
   on English audio with CPU int8 and beam size 1. Run
   [EasyOCR](https://github.com/JaidedAI/EasyOCR) on frames every two
   seconds. A preliminary 960-pixel run was slow on CPU, so we restarted
   all clips at a maximum long edge of 480 pixels. This can lose small text.
   Only the `ocr480` cache enters the comparison. Parse each source
   independently using the same vocabulary.
5. Combine the evidence using the existing recipe builder. It sorts by time,
   merges identical ingredient names and preserves conflicting measurements.
   Raw fusion uses all YOLO detections and frying spans plus both text sources.
   Filtered fusion applies persistence and the egg overlap rule first.
   The optional research server also supports learned action detection.

The scorer writes pooled counts, precision, recall and F1 by split to
`runs/experiment/summary.csv`, per-video results to `runs/experiment/scores.json` and
evidence files ending in `-fusion.json` and `-raw_fusion.json`. Run
`python -m gordon_ramsay runs/experiment/over_medium_egg-fusion.json`
to inspect a recipe. Counts are pooled across clips. Ingredient scoring
uses unique names per clip. Action scoring matches exact IDs with multiplicity.
Ordered scoring uses the longest common subsequence. Localization also
requires temporal IoU of at least 0.5 and excludes point references and
speech or OCR timestamps. Measurement scoring compares explicit evidence,
normalizing duration ranges. Missing annotations limit all scores.

### Results on the 18 clips

Each cell gives matches / predictions. Column headers give the number of
reference items. These are pooled exploratory results, including clips used
for development. The general comparison uses the egg action heuristic on
every video. The pasta-specific CLIP comparison follows separately.

| Method | Ingredients (52) | Ordered steps (100) | Timed steps (98) | Measurements (5) |
| --- | ---: | ---: | ---: | ---: |
| Speech | 13 / 18 | 2 / 6 | 0 / 0 | 1 / 3 |
| OCR | 18 / 21 | 0 / 5 | 0 / 0 | 1 / 2 |
| Speech + OCR | 21 / 27 | 2 / 11 | 0 / 0 | 2 / 5 |
| YOLO | 7 / 7 | 0 / 0 | 0 / 0 | 0 / 0 |
| Repeated YOLO | 3 / 3 | 0 / 0 | 0 / 0 | 0 / 0 |
| Repeated YOLO + temporal frying | 3 / 3 | 14 / 20 | 8 / 20 | 0 / 0 |
| Repeated YOLO + gated frying | 3 / 3 | 2 / 2 | 2 / 2 | 0 / 0 |
| Filtered fusion | 23 / 29 | 4 / 13 | 2 / 2 | 2 / 5 |
| Raw fusion | 25 / 31 | 16 / 31 | 8 / 20 | 2 / 5 |

Raw fusion had the highest ingredient F1 here, 60.2% versus 53.2% for
speech plus OCR and 56.8% for filtered fusion. Its ingredient precision
was 80.6% and recall was 48.1%. Only 16% of ordered steps were recovered.
On the three designated egg test clips, raw fusion recovered 2/4 ingredients,
3/6 ordered steps and both annotated frying spans at IoU ≥ 0.5. Filtered
fusion recovered 2/4 ingredients, 2/6 ordered steps and one frying span.
The small test group has already been inspected, so a fresh test set is
needed to estimate generalization.

Clip-level agreement can conceal visual errors. YOLO reported egg at 32 s
in Bolognese, where the sampled frame shows shaped dough. Eggs appeared
earlier, so the evaluator awarded a match. The seven matching ingredient
names do not establish bounding-box accuracy. Likewise, OCR's generic
`heat` and the reference's `heat_pan` score as different actions. The five
measurement references are too sparse to judge measurement accuracy broadly.

### Frying localization and false alarms

For each of 14 annotated frying intervals, we took the largest IoU with
any predicted frying span in the same video, counting a miss as zero. Mean
best IoU fell from **0.518 to 0.114** when we required an overlapping egg
detection. This metric allows the same prediction to match multiple intervals.
The ordered localization metric above enforces one-to-one matches.

The overlap rule eliminated all three pasta false alarms. The color and
timing heuristic predicted frying at 3–6.5 s in fettuccine, 7–10 s in
spaghetti and 10–17.5 s in penne. These intervals include adding ingredients,
cooking tomatoes and draining pasta. On the sunny-side-up pour clip, the
visual heuristic found 3–22.5 s while YOLO first detected egg at 23.5 s.
The gate discarded the entire interval. An ingredient can be easiest to
recognize after cooking, so strict overlap is a poor default here.

Several model dependencies were installed in separate local Python paths
under `.venv` for this CPU run. The commands above describe a fresh setup.
The first OCR attempt at 960 pixels stopped after three clips. The CLIP
environment also required installing missing tokenizer dependencies before
the run succeeded.

### Pasta action experiment

We used [CLIP ViT-B/32](https://github.com/openai/CLIP) via the
[openai-clip package](https://pypi.org/project/openai-clip/) to compare
each half-second sample with 14 action descriptions and a background prompt.
The model downloads into `weights/clip`. The prompts in
`gordon_ramsay/pasta_actions.py` were chosen with knowledge of these clips.
They cover 30 of 60 labeled actions. We report all 60 to show the effect of
limited coverage. The task assumes the input is a pasta video.

Take the highest cosine similarity per frame, discard background and merge
consecutive identical labels. For smoothing, average the scores across the
current sample and its available immediate neighbors before choosing the
label. Both methods use identical embeddings. Smoothing uses a future sample,
so this is an offline comparison. The ten predictions are in
`runs/experiment/clip/`. A second CPU run reproduced all ten file hashes.

| Pasta clip | Frame segments | Smoothed segments | Ordered matches, frame / smooth | Timed matches, frame / smooth |
| --- | ---: | ---: | ---: | ---: |
| Creamy tomato fettuccine | 10 | 7 | 3 / 2 | 1 / 0 |
| Gigi Hadid pasta | 11 | 7 | 0 / 1 | 0 / 0 |
| Bolognese | 46 | 31 | 5 / 5 | 3 / 2 |
| Garlic basil spaghetti | 19 | 10 | 3 / 4 | 0 / 0 |
| White sauce penne | 27 | 15 | 7 / 5 | 4 / 2 |
| Total | 113 | 70 | 18 / 17 | 8 / 4 |

Smoothing raised ordered precision from 15.9% to 24.3% and ordered F1 from
20.8% to 26.2%. Ordered recall fell from 30.0% to 28.3%. Only 58 reference
steps have positive duration. Timed matches fell from 8 to 4. Short cuts and
approximate annotations make a half-second boundary shift consequential.
The fettuccine preview at 0–3 seconds was misread as mixing pasta, and
pouring oil at 3–4 seconds was misread as adding dairy. A fixed set of
prompts can force an unsupported choice when none fits well.

On pasta alone, speech plus OCR recovered 6/23 ingredient names and zero
exact ordered action IDs. Adding repeated YOLO detections and smoothed CLIP
actions (`smooth_fusion`) recovered 7/23 ingredient names, 17/60 ordered
steps from 71 predictions and 4/58 timed steps. The corresponding
`frame_fusion` recovered 18 ordered steps from 114 predictions and 8 timed
steps. Both combinations preserve speech and OCR evidence alongside CLIP.
The predicted instructions still need review before use as recipes.

### Egg splits and remaining work

Fourteen clips in `examples/fried_egg_video_split.json` plus four earlier
references (`18` annotated real short-form recipe clips total, alongside the
synthetic `examples/fried_egg.json` reference) have visual and text annotations
in `examples/`. `examples/fried_egg_video_split.json` maps each MP4 to its
reference, lists approximate preview spans, and records the development, test,
and challenge groups. Timing comes from sampled frames. Five open-licensed
short-form recipe clips added past the 15-clip proposal target (`How to Make
Candied Pecans (15 Secs).mp4`, `How to Make Almond Creme (15 Secs).mp4`,
`Roast Pork Belly Sandwich Recipe.mp4`, `Baked Crab Dip with Crostini
Recipe.mp4`, and `WinterFest Sugar Cookie Recipe.mp4`) were sourced from
Wikimedia Commons (Creative Commons) and normalized to 30 fps CFR MP4s.

Use the development clips to choose settings. The test clips cover sunny-side-up
demonstrations, an over-medium flip, a plated-only egg negative control
(`sunny_side_up_asmr`), narrated/captioned short-form recipes (`candied_pecans`,
`almond_creme`), and a multi-step pork belly sandwich recipe containing egg
frying (`pork_belly_sandwich`). The challenge clips cover multiple egg
demonstrations, clips ending before frying finishes, and caption-only Tasty-style
short-form baking/skillet recipes (`baked_crab_dip` and `sugar_cookies`).

Before making generalization claims, independently review ingredient and
measurement references, freeze the prompts and test on unseen creators.
Review whether a cook could follow the output without the video. The scores
above measure agreement with annotations, not human recipe usability.

1. **Short action recognition:** the zero-shot CLIP segmenter covers multi-step recipe verbs, but brief hand actions (`crack`, `flip`, `plate`, `stir`) still need a clip-level model (for example an action-recognition backbone on 1–2 s windows, or a linear probe fine-tuned on the annotated spans with leave-one-clip-out evaluation).
2. **Fine-tuned ingredient detection:** expand custom YOLO training beyond the 5 egg-focused Roboflow classes (`FOOD-INGREDIENTS dataset.v1i.yolov8.zip`) and filter zero-shot `YOLOWorld` false positives (such as `egg` detected on `almond_creme` and `butter` on `baked_crab_dip`); unconfirmed predictions below threshold are surfaced under `ingredient_guesses` in the recipe browser.
3. **Human review and LLM comparison:** compare deterministic Markdown recipe synthesis with local `--hf-model` / `--llm-url` generation across the 18 validation clips for completeness and sentence clarity.

Store local videos and annotations under `data/` or `Short Videos/`, checkpoints under `weights/`, and model outputs under `runs/`. Share dataset setup and access instructions alongside the adapters.
