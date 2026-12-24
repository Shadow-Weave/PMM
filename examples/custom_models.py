"""Use a compatible vision service for all roles or send only reader text to DeepSeek."""

import argparse
import json
import os

from pmm_video import PMM, Model

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("video")
parser.add_argument("question")
parser.add_argument("--url", default="http://127.0.0.1:8000/v1")
parser.add_argument("--model", required=True, help="Served vision model name")
parser.add_argument("--cloud-root", action="store_true", help="Use DeepSeek as reader")
parser.add_argument("--run", action="store_true", help="Allow model requests")
args = parser.parse_args()
if not args.question.strip():
    parser.error("Provide a non-empty question.")

vision = Model.compatible(args.url, args.model, vision=True, api_key=os.getenv("VIDEO_API_KEY"))
reader = Model.deepseek() if args.cloud_root else vision
agent = PMM(provider=vision, root=reader)
print(json.dumps(agent.preview(args.video, asr=False), indent=2), flush=True)
if args.run:
    if args.cloud_root and not os.getenv("DEEPSEEK_API_KEY"):
        parser.error("Set DEEPSEEK_API_KEY before using --cloud-root.")
    video = agent.load(args.video, asr=False)  # Matching subtitle files still apply.
    print("Build", video.usage)
    result = video.ask(args.question, verbose=True)
    print(json.dumps(result.to_dict(), ensure_ascii=False))
