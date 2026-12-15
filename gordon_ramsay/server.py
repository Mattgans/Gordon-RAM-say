"""Serve the recipe gallery and process uploaded videos on localhost."""

import argparse
import json
import logging
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from urllib.parse import unquote, urlsplit

from . import gallery
from .extract import extract_evidence
from .recipe import build_recipe

ROOT = Path(__file__).resolve().parents[1]
MAX_UPLOAD = 250 * 1024 * 1024
INGREDIENTS = (
    "egg", "oil", "butter", "salt", "pepper", "water", "flour", "sugar", "milk",
    "cream", "cheese", "garlic", "onion", "tomato", "potato", "rice", "pasta",
    "chicken", "beef", "pork", "fish", "lemon", "vinegar", "soy sauce",
)


class Handler(SimpleHTTPRequestHandler):
    processing = Lock()

    def translate_path(self, path):
        # Only the generated gallery and the bundled clips are public.
        path = unquote(urlsplit(path).path)
        if path in ("/", "/runs/recipe-gallery.html"):
            return str(ROOT / "runs" / "recipe-gallery.html")
        videos = (ROOT / "Short Videos").resolve()
        candidate = (ROOT / path.lstrip("/")).resolve()
        if candidate.parent in (videos, videos / "Eggs", videos / "Pasta") and candidate.suffix.lower() == ".mp4":
            return str(candidate)
        return str(ROOT / "runs" / ".gallery-not-found")

    def reply(self, status, result):
        body = json.dumps(result).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if self.path != "/api/recipe" or self.headers.get("X-Recipe-Upload") != "1":
            self.send_error(404)
            return
        size = self.headers.get("Content-Length", "")
        if not size.isascii() or not size.isdecimal() or len(size) > 10:
            self.reply(400, {"error": "Choose a video file to upload."})
            return
        size = int(size)
        if not 0 < size <= MAX_UPLOAD:
            self.reply(413, {"error": "Choose a nonempty video under 250 MB."})
            return

        try:
            with TemporaryDirectory() as folder:
                video = Path(folder) / "upload"
                with video.open("wb") as destination:
                    remaining = size
                    while remaining:
                        chunk = self.rfile.read(min(remaining, 1024 * 1024))
                        if not chunk:
                            raise ValueError("The upload ended early. Please try again.")
                        destination.write(chunk)
                        remaining -= len(chunk)
                with self.processing:
                    result = self.extract_recipe(video)
        except (ValueError, OSError) as error:
            logging.info("Video rejected: %s", error)
            message = "Could not decode the video. Try an MP4 with H.264 video."
            if type(error) is ValueError and not str(error).startswith("Cannot open video:"):
                message = str(error)
            self.reply(422, {"error": message})
        except Exception:
            logging.exception("Recipe extraction failed")
            self.reply(500, {"error": "Recipe extraction failed. Check the server terminal for details."})
        else:
            self.reply(200, result)

    def extract_recipe(self, video):
        import av

        mode = self.headers.get("X-Vision", "")
        if mode not in ("", "egg", "pasta"):
            raise ValueError("Unknown visual analysis mode.")
        if mode and not self.server.research:
            raise ValueError("Start the server with --research to enable learned vision.")
        with av.open(str(video)) as container:
            if not container.streams.video:
                raise ValueError("Choose a file with a video track.")
            speech = self.server.speech if container.streams.audio else None
        evidence = extract_evidence(
            video, 0.5, speech=speech, ingredients=INGREDIENTS,
            temporal_fry=not mode and self.headers.get("X-Egg-Detection") == "1",
            detector=self.server.detector if mode else None,
        )
        if mode:
            from . import localize, pasta_actions

            captions = extract_evidence(video, 2, reader=self.server.reader,
                                        ingredients=INGREDIENTS, ocr_size=480)
            evidence["events"].extend(captions["events"])
            data = localize.encode_video(video, self.server.encoder)
            if mode == "egg":
                actions = localize.infer(data, self.server.coefficients)
            else:
                scores = data["embeddings"] @ self.server.pasta_text.T
                actions = pasta_actions.decode(scores, data["duration"], smooth=True)
            evidence["events"].extend(actions)
        result = {"duration": evidence["duration_seconds"], **build_recipe(evidence)}
        if self.server.llm_model:
            from .grounded import select_steps

            try:
                indices = select_steps(result, self.server.llm_model)
                result["selected_steps"] = [result["steps"][i]["action"] for i in indices]
            except (OSError, ValueError, TypeError, KeyError):
                logging.exception("Step selection unavailable")
                result["selection_error"] = True
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asr-model", default="base.en", help="Whisper model name or local directory")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--research", action="store_true", help="Load CLIP, YOLO and OCR")
    parser.add_argument("--llm-model", help="Optional local Ollama step selector")
    args = parser.parse_args()

    from faster_whisper import WhisperModel

    gallery.main()
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.speech = WhisperModel(args.asr_model, device="cpu", compute_type="int8",
                                     download_root=str(ROOT / "weights/whisper"))
        server.research = args.research
        server.llm_model = args.llm_model
        if args.research:
            import clip
            import easyocr
            import torch
            from ultralytics import YOLO
            from . import localize, pasta_actions

            server.coefficients = localize.deployment_fit()
            server.encoder = localize.load_encoder()
            with torch.inference_mode():
                text = server.encoder[0].encode_text(clip.tokenize(list(pasta_actions.PROMPTS.values())))
                server.pasta_text = (text / text.norm(dim=1, keepdim=True)).numpy()
            server.detector = YOLO(ROOT / "weights/yolov8n-oiv7.pt")
            server.reader = easyocr.Reader(["en"], gpu=False, model_storage_directory="weights/easyocr",
                                           user_network_directory="weights/easyocr/user_network")
        print(f"Recipe Library: http://127.0.0.1:{args.port}/", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
