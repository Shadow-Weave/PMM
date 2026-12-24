"""Preview a recording. Add --run to index it and ask a question using DeepSeek."""

import argparse
import json

from pmm_video import PMM

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("video")
parser.add_argument("question")
parser.add_argument("--run", action="store_true", help="Allow billable model requests")
args = parser.parse_args()
if not args.question.strip():
    parser.error("Provide a non-empty question.")

agent = PMM()
print(json.dumps(agent.preview(args.video), indent=2), flush=True)
if args.run:
    video = agent.load(args.video)
    print("Build", video.usage)
    result = video.ask(args.question, verbose=True)
    print(result.answer)
    print("Lookups", result.references)
    print("Question", result.usage)
    print("Warnings", result.warnings)
