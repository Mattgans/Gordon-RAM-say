    # Gordon RAMsay

CS 543 project that converts short cooking videos into structured recipes. The first milestone is a clip under one minute with up to three ingredients and one cooking action, such as frying an egg.

## Run the recipe baseline

From the repo root, run with Python 3.10 or newer.

```powershell
python -m gordon_ramsay examples/fried_egg.json
python -m gordon_ramsay examples/fried_egg.json --format markdown
python -m gordon_ramsay.generate examples/fried_egg_nonstick.json --format markdown --compare
python -m gordon_ramsay.pipeline "Short Videos/The Perfect Fried Egg.mp4" --output-dir runs/pipeline
```

The recipe baseline uses only the Python standard library. The synthetic example uses manually written evidence. The baseline produces ingredients, chronologically sorted action steps, and explicit text evidence as JSON. `gordon_ramsay.generate` adds step consolidation across modalities, inline temperature/cook-time attachment, Markdown recipe formatting, grounding verification (`--compare`), and an optional LLM adapter (`--llm-url` / `--llm-model` for OpenAI-compatible or Ollama endpoints, or `--hf-model` for local Hugging Face `transformers`). `gordon_ramsay.pipeline` runs extraction, recipe synthesis, grounding audit, and reference evaluation (including `--quality` completeness/clarity metrics) in one command, or across all annotated clips with `--all`.

The first real-video reference is `examples/nick_digiovanni_fried_egg.json`. It covers the 49.9-second clip `Short Videos/How To Fry The Perfect Egg NickDiGiovanni.mp4`. Action boundaries are approximate. The `ocr` event comes from a caption read by hand at 43.23 seconds and describes cooking the second side. Quantities and temperature are left unspecified in this reference.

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
python -m gordon_ramsay.extract "Short Videos/How To Fry The Perfect Egg NickDiGiovanni.mp4" --ocr --ingredient egg --ingredient oil --output runs/fried-egg-evidence.json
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
python -m gordon_ramsay.extract "Short Videos/How To Fry The Perfect Egg NickDiGiovanni.mp4" --visual-fry --interval-seconds 1 --output runs/fried-egg-visual.json
python -m gordon_ramsay.evaluate runs/fried-egg-visual.json examples/nick_digiovanni_fried_egg.json
```

This CPU baseline detects a yellow yolk surrounded by egg white and a dark background in the central crop. It groups persistent detections into a frying span. The thresholds were developed on the Nick DiGiovanni clip, where it predicted 15–36 seconds against the annotated 13–34 seconds, for 0.83 temporal intersection over union.

The unchanged detector predicted 2–9 seconds and 20–42 seconds on the second clip, `Short Videos/The Perfect Fried Egg.mp4`. Its annotated frying step is 18–37.3 seconds, giving the second prediction 0.72 temporal intersection over union. The opening montage produced a false positive, and the main prediction continued into plating. The reference in `examples/the_perfect_fried_egg.json` covers the main demonstration. The on-screen temperatures describe when parts of the egg set, and the reference leaves the pan temperature unspecified.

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

## Recipe browser

Run `python -m gordon_ramsay.gallery` from the repository root, then open
`runs/recipe-gallery.html` in your browser. The page includes a **References**
tab from `examples/` and a **Model Runs** tab from valid extracted evidence
JSONs under `runs/` (with evaluation metrics, side-by-side reference steps,
and raw evidence JSON), linking to the local source clips when available.
Search by title, ingredient, or path, filter by split or run folder, and
select a cooking step to jump to its timestamp. Run the command again after
editing examples or producing new runs.

To serve the page over HTTP, run `python -m http.server 8765 --bind 127.0.0.1`
from the repository root and open
[the local recipe gallery](http://127.0.0.1:8765/runs/recipe-gallery.html).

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

## Next steps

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

1. **Action recognition beyond color heuristics:** replace or supplement yolk-and-pan heuristics with a learned/VLM action classifier covering multi-step recipes (`add`, `stir`, `blend`, `mix`, `roll`, `bake`, `saute`) and short egg-frying segments inside multi-step recipes (`pork_belly_sandwich`).
2. **Fine-tuned ingredient detection:** expand custom YOLO training beyond the 5 egg-focused Roboflow classes (`FOOD-INGREDIENTS dataset.v1i.yolov8.zip`) and filter zero-shot `YOLOWorld` false positives (such as `egg` detected on `almond_creme` and `butter` on `baked_crab_dip`); unconfirmed predictions below threshold are surfaced under `ingredient_guesses` in the recipe browser.
3. **Human review and LLM comparison:** compare deterministic Markdown recipe synthesis with local `--hf-model` / `--llm-url` generation across the 18 validation clips for completeness and sentence clarity.

Store local videos and annotations under `data/` or `Short Videos/`, checkpoints under `weights/`, and model outputs under `runs/`. Share dataset setup and access instructions alongside the adapters.
