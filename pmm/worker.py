"""Run the private side of a PMM REPL session."""

import argparse
import ctypes
import os
import select
import shutil
import signal
import socket
import sys
import tempfile
import threading
import time
from contextlib import ExitStack
from pathlib import Path

from . import prompts
from .frames import FrameStore
from .memory_store import MemoryStore
from .repl.lm_handler import LMHandler
from .repl.local_repl import LocalREPL
from .repl.parsing import format_execution_result
from .repl.prompts import RLM_SYSTEM_PROMPT, QueryMetadata, build_rlm_system_prompt
from .sandbox import receive, send
from .tools import Submodel, SubmodelClient, visual_tools


def watch_parent(parent, temporary):
    def exit_with_parent():
        try:
            descriptor = os.pidfd_open(parent)
            try:
                select.select([descriptor], [], [])
            finally:
                os.close(descriptor)
        except (AttributeError, OSError):
            while os.getppid() == parent:
                time.sleep(0.05)
        shutil.rmtree(temporary, ignore_errors=True)
        os._exit(1)

    if sys.platform == "linux":
        def parent_terminated(signum, frame):
            shutil.rmtree(temporary, ignore_errors=True)
            os._exit(1)

        signal.signal(signal.SIGTERM, parent_terminated)
        if ctypes.CDLL(None, use_errno=True).prctl(1, signal.SIGTERM) != 0:
            raise OSError("Cannot set parent-death signal")
    if os.getppid() != parent:
        shutil.rmtree(temporary, ignore_errors=True)
        os._exit(1)
    threading.Thread(target=exit_with_parent, daemon=True).start()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fd", type=int, required=True)
    parser.add_argument("--parent", type=int, required=True)
    parser.add_argument("--temp", type=Path, required=True)
    args = parser.parse_args()
    temporary = args.temp.resolve()
    tempfile.tempdir = str(temporary)
    with socket.socket(fileno=args.fd) as control, ExitStack() as resources:
        try:
            watch_parent(args.parent, temporary)
            job = receive(control)
            if job["command"] != "initialize":
                raise ValueError("Initialize the worker first")
            question = job["question"]
            memory = MemoryStore(job["memory_dir"], job["videos_dir"])
            context, clips = memory.load(question["video_id"], question["query_time"])
            submodel = SubmodelClient(Submodel(**job["submodel"]))
            resources.callback(submodel.close)
            handler = resources.enter_context(LMHandler(submodel, batch_max_concurrent=16))
            tools = visual_tools(clips, question["query_time"], FrameStore(cache=job["frame_cache"]), submodel)
            env = resources.enter_context(LocalREPL(
                lm_handler_address=handler.address,
                context_payload=context,
                custom_tools=tools,
                max_concurrent_subcalls=16,
            ))
            root_prompt, prologue = prompts.build(
                question["question"], question["options"], context, job["max_turns"]
            )
            messages = build_rlm_system_prompt(
                RLM_SYSTEM_PROMPT, QueryMetadata(context), tools, root_prompt
            )
            messages.append({"role": "user", "content": prologue})
            send(control, {"messages": messages})
            while True:
                request = receive(control)
                if request["command"] != "execute":
                    raise ValueError("Unknown worker command")
                result = env.execute_code(request["code"])
                send(control, {
                    "formatted_output": format_execution_result(result),
                    "final_answer": result.final_answer,
                    "exception": env.exception,
                })
        except (EOFError, BrokenPipeError):
            pass
        except BaseException as exc:
            try:
                send(control, {"error_type": type(exc).__name__})
            except OSError:
                pass


if __name__ == "__main__":
    main()
