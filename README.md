# Gordon RAMsay

CS 543 project that converts short cooking videos into structured recipes. The first milestone is a clip under one minute with up to three ingredients and one cooking action, such as frying an egg.

## Run the recipe baseline

From the repo root, run with Python 3.10 or newer.

```powershell
python -m gordon_ramsay examples/fried_egg.json
```

The recipe baseline uses only the Python standard library. The synthetic example uses manually written evidence. The baseline produces ingredients, chronologically sorted action steps, and explicit text evidence as JSON. Model-backed recipe generation is pending.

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

For visual ingredient evidence, install `requirements-yolo.txt` and pass `--weights weights/ingredients.pt` with a locally available Ultralytics detection checkpoint trained to recognize the supplied ingredient names. Pass `--ingredient` once per allowed class. You can combine the two adapters in one run. The repository ships no ingredient checkpoint.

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

Add `--asr-model base.en --ingredient egg --ingredient oil` to the extraction command to combine visual and speech evidence. Use a separate output path for the combined results.

The combined run matched 2 of 4 ordered steps, up from 1 with speech alone. It matched both ingredients from the supplied vocabulary and the cook-time range. Only the visual frying step has a localized action span.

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

## Integration milestones

1. **Eric and Matthew** — Record or source one fried-egg clip under 60 seconds. Write a reference recipe and annotate ingredient names, the frying interval, and any explicit measurements.
2. **Eric** — Find or train ingredient-specific YOLO weights and evaluate them through the detection adapter. Measure caption and speech extraction misses on the reference clips.
3. **Matthew** — Evaluate the frying heuristic on fresh clips. Compare it with a model that uses temporal windows and can distinguish more actions.
4. **Matthew** — Add model-backed recipe generation. Use the deterministic recipe baseline for comparison and preserve explicit quantities, temperatures, and times.
5. **Eric and Matthew** — Grow the validation set toward 15 annotated clips. Run the per-clip evaluator and review recipe clarity and completeness.

Store local videos and annotations under `data/`, checkpoints under `weights/`, and model outputs under `runs/`. Share dataset setup and access instructions alongside the adapters.
