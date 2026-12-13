"""Run the end-to-end video-to-recipe pipeline: extract, synthesize, audit, and evaluate."""

import argparse
import json
import os
from pathlib import Path

from .benchmark import frying_overlap_metrics, load_dataset_entries
from .evaluate import evaluate, evaluate_recipe_quality
from .extract import extract_evidence, load_open_vocab_detector
from .gallery import write_gallery
from .generate import (
    audit_recipe_grounding,
    generate_with_llm,
    render_markdown,
    synthesize_recipe,
)


_VISUAL_MODE_FLAGS = {
    "window": {"window_fry": True},
    "visual": {"visual_fry": True},
    "shot_cuts": {"visual_fry": True, "respect_shot_cuts": True},
    "temporal": {"temporal_fry": True},
    "none": {},
}


def find_reference_entry(root, video_path):
    """Locate the manifest or earlier reference entry matching a video path, if any."""
    resolved = video_path.resolve()
    for entry in load_dataset_entries(root):
        if (root / entry["video"]).resolve() == resolved:
            return entry
    return None


def run_clip_pipeline(
    video_path,
    *,
    root=None,
    output_dir=None,
    reference_path=None,
    visual_mode="window",
    interval_seconds=0.5,
    reader=None,
    detector=None,
    open_vocab_detector=None,
    prompt_map=None,
    speech=None,
    ingredients=(),
    yolo_conf=0.35,
    open_vocab_conf=0.20,
    min_visual_hits=1,
    guess_conf=0.05,
    llm_url=None,
    llm_model=None,
    llm_api_key=None,
    hf_model=None,
    complete_fn=None,
    clip_id=None,
    action_model=None,
    action_vocab=None,
):
    """Run extraction, recipe synthesis, grounding audit, and optional reference evaluation."""
    if visual_mode not in _VISUAL_MODE_FLAGS:
        raise ValueError(f"Unsupported visual mode: {visual_mode}")

    root = Path(root) if root is not None else Path(__file__).resolve().parents[1]
    entry = find_reference_entry(root, video_path) if reference_path is None and (root / "examples").is_dir() else None
    resolved_ref = reference_path or (root / entry["reference"] if entry else None)
    stem = clip_id or (entry["id"] if entry else video_path.stem.replace(" ", "_").lower())
    title = stem.replace("_", " ").replace("-", " ").title()

    evidence = extract_evidence(
        video_path,
        interval_seconds,
        reader=reader,
        detector=detector,
        open_vocab_detector=open_vocab_detector,
        prompt_map=prompt_map,
        speech=speech,
        ingredients=ingredients,
        yolo_conf=yolo_conf,
        open_vocab_conf=open_vocab_conf,
        min_visual_hits=min_visual_hits,
        guess_conf=guess_conf,
        action_model=action_model,
        action_vocab=action_vocab,
        **_VISUAL_MODE_FLAGS[visual_mode],
    )

    if complete_fn is not None or hf_model or (llm_url and llm_model):
        recipe, audit = generate_with_llm(
            evidence,
            title=title,
            base_url=llm_url,
            model=llm_model,
            api_key=llm_api_key,
            hf_model=hf_model,
            complete_fn=complete_fn,
        )
    else:
        recipe = synthesize_recipe(evidence, title=title)
        audit = audit_recipe_grounding(recipe, evidence)

    markdown = render_markdown(recipe)
    evaluation = None
    if resolved_ref is not None and resolved_ref.is_file():
        ref_evidence = json.loads(resolved_ref.read_text(encoding="utf-8-sig"))
        evaluation = {
            **evaluate(evidence, ref_evidence),
            "frying": frying_overlap_metrics(evidence, ref_evidence),
            "recipe_quality": evaluate_recipe_quality(recipe, ref_evidence),
        }

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / f"{stem}.json").write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
        (output_dir / f"{stem}.recipe.json").write_text(json.dumps(recipe, indent=2) + "\n", encoding="utf-8")
        (output_dir / f"{stem}.md").write_text(markdown, encoding="utf-8")
        if evaluation is not None:
            (output_dir / f"{stem}.eval.json").write_text(json.dumps(evaluation, indent=2) + "\n", encoding="utf-8")

    return {
        "id": stem,
        "video": str(video_path),
        "evidence": evidence,
        "recipe": recipe,
        "markdown": markdown,
        "grounding_audit": audit,
        "evaluation": evaluation,
    }


def _load_adapters(args):
    reader = detector = open_vocab_detector = prompt_map = speech = action_model = None
    if args.clip_actions:
        from .actions import ClipActionModel

        action_model = ClipActionModel.load(args.clip_actions)
    if args.ocr:
        import easyocr

        reader = easyocr.Reader(
            ["en"], gpu=args.gpu, model_storage_directory="weights/easyocr",
            user_network_directory="weights/easyocr/user_network", verbose=False,
        )
    if args.weights:
        from ultralytics import YOLO

        detector = YOLO(str(args.weights))
    if args.open_vocab_weights:
        open_vocab_detector, prompt_map = load_open_vocab_detector(args.open_vocab_weights, args.ingredient)
    if args.asr_model:
        from faster_whisper import WhisperModel

        speech = WhisperModel(
            args.asr_model, device="cpu", compute_type="int8",
            download_root="weights/whisper",
        )
    return reader, detector, open_vocab_detector, prompt_map, speech, action_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path, nargs="?", help="Path to a single source video")
    parser.add_argument("--all", action="store_true", help="Run across all annotated clips in examples/")
    parser.add_argument("--split", action="append", choices=("development", "test", "challenge", "earlier"))
    parser.add_argument("--visual-mode", choices=tuple(_VISUAL_MODE_FLAGS), default="window")
    parser.add_argument("--ocr", action="store_true")
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--asr-model", help="Faster Whisper model name or local path")
    parser.add_argument("--weights", type=Path, help="Local YOLO ingredient checkpoint")
    parser.add_argument("--open-vocab-weights", type=Path, help="Local YOLOWorld open-vocabulary checkpoint")
    parser.add_argument("--yolo-conf", type=float, default=0.35)
    parser.add_argument("--open-vocab-conf", type=float, default=0.20)
    parser.add_argument("--guess-conf", type=float, default=0.05)
    parser.add_argument("--min-visual-hits", type=int, default=2)
    parser.add_argument("--ingredient", action="append", default=[])
    parser.add_argument("--clip-actions", type=Path, metavar="WEIGHTS", help="Zero-shot CLIP action segmentation checkpoint (e.g. weights/clip/ViT-B-32.pt)")
    parser.add_argument("--action", action="append", help="Restrict --clip-actions to these action IDs")
    parser.add_argument("--interval-seconds", type=float, default=0.5)
    parser.add_argument("--reference", type=Path, help="Optional reference evidence JSON")
    parser.add_argument("--output-dir", type=Path, default=Path("runs/pipeline"))
    parser.add_argument("--llm-url", help="OpenAI-compatible base URL")
    parser.add_argument("--llm-model", help="Model name for --llm-url")
    parser.add_argument("--llm-api-key", default=os.environ.get("OPENAI_API_KEY"))
    parser.add_argument("--hf-model", help="Local Hugging Face transformers model name/path")
    parser.add_argument("--refresh-gallery", action="store_true", help="Regenerate runs/recipe-gallery.html afterward")
    args = parser.parse_args()

    if not args.all and args.video is None:
        parser.error("Provide a video path or --all")
    if args.all and args.video is not None:
        parser.error("Choose either a single video path or --all")
    if args.gpu and not args.ocr:
        parser.error("--gpu requires --ocr")
    if args.weights and (not args.weights.is_file() or not args.ingredient):
        parser.error("YOLO requires an existing checkpoint and at least one --ingredient")
    if args.open_vocab_weights and (not args.open_vocab_weights.is_file() or not args.ingredient):
        parser.error("Open-vocabulary YOLO requires an existing checkpoint and at least one --ingredient")
    if args.clip_actions and not args.clip_actions.is_file():
        parser.error("--clip-actions requires an existing CLIP checkpoint")
    if args.visual_mode == "none" and not (args.clip_actions or args.ocr or args.weights or args.open_vocab_weights or args.asr_model):
        parser.error("Choose at least one extraction modality")

    root = Path(__file__).resolve().parents[1]
    try:
        reader, detector, open_vocab_detector, prompt_map, speech, action_model = _load_adapters(args)
        if args.all:
            entries = load_dataset_entries(root)
            if args.split:
                allowed = set(args.split)
                entries = [entry for entry in entries if entry["split"] in allowed]
            targets = [(root / entry["video"], root / entry["reference"], entry["id"]) for entry in entries]
        else:
            targets = [(args.video, args.reference, None)]

        results = []
        for video_path, ref_path, cid in targets:
            res = run_clip_pipeline(
                video_path,
                root=root,
                output_dir=args.output_dir,
                reference_path=ref_path,
                visual_mode=args.visual_mode,
                interval_seconds=args.interval_seconds,
                reader=reader,
                detector=detector,
                open_vocab_detector=open_vocab_detector,
                prompt_map=prompt_map,
                speech=speech,
                ingredients=args.ingredient,
                yolo_conf=args.yolo_conf,
                open_vocab_conf=args.open_vocab_conf,
                min_visual_hits=args.min_visual_hits,
                guess_conf=args.guess_conf,
                llm_url=args.llm_url,
                llm_model=args.llm_model,
                llm_api_key=args.llm_api_key,
                hf_model=args.hf_model,
                clip_id=cid,
                action_model=action_model,
                action_vocab=args.action,
            )
            results.append(res)
            if args.all:
                ev = res["evaluation"] or {}
                iou = (ev.get("frying") or {}).get("mean_iou")
                comp = (ev.get("recipe_quality") or {}).get("completeness_score")
                print(f"{res['id']:30s} | fry_iou={iou} | completeness={comp} | grounded={res['grounding_audit']['grounded']}")
            else:
                print(res["markdown"], end="")
                if res["evaluation"] is not None:
                    print("\nEvaluation:", json.dumps(res["evaluation"], indent=2))
        if args.refresh_gallery:
            gallery_path = write_gallery(root)
            print(f"Gallery updated: {gallery_path}")
    except (ImportError, KeyError, TypeError, ValueError, OSError, RuntimeError) as error:
        parser.exit(1, f"Pipeline failed: {error}\n")


if __name__ == "__main__":
    main()
