"""Guarded Nano replay or DS4 parity. Run in the source checkout, one model at a time."""

import argparse
import ctypes
import fcntl
import hashlib
import json
import os
import re
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import contextmanager, suppress
from pathlib import Path
from statistics import median
from urllib.request import ProxyHandler, Request, build_opener

GIB = 1 << 30
SHA = "e935991be58f1984d767266063a83bf953249ddfc07d1a5d473ca23afb7dd42a"
TEKKEN = "27aeaa4a09f008272de4fb4636d39e11822ac0fe6b6c7431344a191d8f1bb70c"
PROMPT = "<s>[INST]Complete this Python function.\ndef twice(x):\n    return[/INST][THINK][/THINK]"
IDS = [
    1,
    3,
    26876,
    1769,
    19553,
    2663,
    1452,
    2884,
    38450,
    3978,
    3620,
    1284,
    1919,
    4,
    34,
    35,
]
TOOL = dict(
    type="function",
    function=dict(
        name="read_file",
        strict=True,
        parameters=dict(
            type="object",
            required=["path"],
            additionalProperties=False,
            properties=dict(path=dict(type="string", enum=["tests.txt"])),
        ),
    ),
)
HTTP = build_opener(ProxyHandler({}))


def record(event, **data):
    print(json.dumps(dict(event=event, time=time.time(), **data)), flush=True)


def snapshot(group=None):
    def output(*cmd):
        return subprocess.check_output(cmd, text=True)

    vm = output("/usr/bin/vm_stat")
    size = int(re.search(r"page size of (\d+)", vm)[1])
    pages = {k: int(v) * size for k, v in re.findall(r"^([^:\n]+):\s*(\d+)", vm, re.M)}
    swap = output("/usr/sbin/sysctl", "-n", "vm.swapusage")
    pressure = int(
        output("/usr/sbin/sysctl", "-n", "kern.memorystatus_vm_pressure_level")
    )
    processes = {}
    docker = 0
    for line in output("/bin/ps", "-ax", "-o", "pid=,pgid=,rss=,comm=").splitlines():
        pid, pgid, rss, name = line.split(None, 3)
        if "/Docker.app/" in name:
            docker += int(rss) * 1024
        if int(pgid) == group:
            data = (ctypes.c_uint64 * 29)()  # Darwin rusage_info_v3
            if (
                ctypes.CDLL("/usr/lib/libproc.dylib").proc_pid_rusage(
                    int(pid), 3, ctypes.byref(data)
                )
                == 0
            ):
                processes[pid] = dict(rss=data[8], footprint=data[9])
    return dict(
        pressure=pressure,
        compressed=pages["Pages occupied by compressor"],
        pageout=pages["Pageouts"],
        swapout=pages["Swapouts"],
        swap_mib=float(re.search(r"used = ([\d.]+)M", swap)[1]),
        free_file=pages["Pages free"] + pages["File-backed pages"],
        docker_rss=docker,
        processes=processes,
    )


def preflight(gib):
    before = snapshot()
    record("before", required_gib=gib, **before)
    if before["pressure"] != 1 or before["free_file"] < gib * GIB:
        raise SystemExit(
            "Insufficient free + file-backed memory or system pressure. Skipping load."
        )
    return before


@contextmanager
def guarded(command, env, gib, *, url=None, **kwargs):
    before = preflight(gib)
    done = threading.Event()
    errors = []
    proc = subprocess.Popen(command, env=env, start_new_session=True, **kwargs)

    def stop(sig):
        with suppress(ProcessLookupError):
            os.killpg(proc.pid, sig)

    def monitor():
        previous, rising = before, 0
        try:
            while not done.wait(0.5):
                now = snapshot(proc.pid)
                record("sample", **now)
                growth = (
                    now["swapout"] > previous["swapout"]
                    or now["swap_mib"] > previous["swap_mib"]
                )
                rising = rising + 1 if growth else 0
                if (
                    now["pressure"] != 1
                    or rising >= 3
                    or now["swapout"] - before["swapout"] >= 64 * 2**20
                    or now["swap_mib"] - before["swap_mib"] >= 64
                    or now["free_file"] < 2 * GIB
                ):
                    raise RuntimeError("memory guard triggered")
                previous = now
                if url:
                    with suppress(OSError):
                        state = status(url, proc.pid, timeout=0.25)
                        if state.get("ready"):
                            record("metal", **state["memory_actual"])
        except Exception as error:
            record("abort", reason=str(error))
            errors.append(error)
            stop(signal.SIGKILL)

    thread = threading.Thread(target=monitor)
    thread.start()
    try:
        yield proc
    finally:
        done.set()
        thread.join()
        stop(signal.SIGTERM)
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            stop(signal.SIGKILL)
            proc.wait()
        after = snapshot()
        record(
            "after",
            **after,
            delta={k: after[k] - before[k] for k in ("swapout", "swap_mib", "pageout")},
        )
        if errors:
            raise errors[0]


def references(dump):
    steps = dump["steps"]
    if dump["prompt_tokens"] != len(IDS) or len(steps) != 8:
        raise ValueError("DS4 prompt or generation mismatch")
    chosen = [s["selected"]["id"] for s in steps]
    refs = {}
    for i in (0, 1, 3, 7):
        top = [
            dict(id=t["token"]["id"], logprob=t["logprob"])
            for t in steps[i]["top_logprobs"]
        ]
        if len(top) != 5 or top[0]["id"] != chosen[i]:
            raise ValueError("expected greedy top five")
        refs[f"step-{i}"] = dict(
            prompt_tokens=IDS + chosen[:i],
            prefill_tokens=len(IDS),
            all_steps_top1=chosen[i:],
            first_step=dict(**top[0], top_logprobs=top),
        )
    return refs


def parity(args, env, root):
    ds4 = args.ds4.resolve()
    env["DS4_MTP_SPEC_DISABLE"] = "1"
    cmd = [ds4, "-m", args.gguf, "--raw-prompt", "-p", PROMPT]
    ids = subprocess.check_output(
        [*cmd, "--dump-tokens"], env=env, cwd=ds4.parent, text=True
    )
    if json.loads(ids.splitlines()[0]) != IDS:
        raise ValueError("DS4 tokenizer mismatch")
    # DS4 raw generation treats control tokens as text. Injection uses the rendered tokenizer.
    cmd = [ds4, "-m", args.gguf, "--raw-prompt", "-p", "", "--inject", PROMPT]
    if args.expert_gib:
        cmd.extend(
            ["--ssd-streaming", "--ssd-streaming-cache-experts", f"{args.expert_gib}GB"]
        )
    dump = root / "scores.json"
    with guarded(
        [
            *cmd,
            "--temp",
            "0",
            "-c",
            "4096",
            "-n",
            "8",
            "--dump-logprobs",
            dump,
            "--logprobs-top-k",
            "5",
        ],
        env,
        args.reserve if args.expert_gib else 48,
        cwd=ds4.parent,
        stdout=sys.stderr,
    ) as proc:
        if proc.wait(timeout=1200):
            raise RuntimeError("DS4 generation failed")
    ref = root / "prefixes.json"
    ref.write_text(json.dumps(references(json.loads(dump.read_text()))))
    record("references", data=json.loads(ref.read_text()))
    with guarded(
        [
            "build/engine-tests/nemochonk-benchmark",
            "build/splash.metallib",
            args.gguf,
            "--max-seq",
            "4096",
            "--no-ane-ffn",
            "--no-ane-mixer",
            *(["--expert-gib", str(args.expert_gib)] if args.expert_gib else []),
            "--parity",
            ref,
        ],
        env,
        args.reserve,
        stdout=sys.stderr,
    ) as proc:
        if proc.wait(timeout=1200):
            raise RuntimeError("Splash parity failed")


def completion(url, messages, phase):
    payload = dict(
        model="nano",
        messages=messages,
        temperature=0,
        stream=True,
        max_tokens=128,
        tools=[TOOL],
        tool_choice="required" if len(messages) == 1 else "none",
        stream_options=dict(include_usage=True),
    )
    start = time.monotonic()
    record("prefill", phase=phase)
    first = None
    content = name = args = call_id = ""
    meta = {}
    req = Request(
        url + "/v1/chat/completions",
        json.dumps(payload).encode(),
        {"Content-Type": "application/json"},
    )
    with HTTP.open(req, timeout=3600) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            event = json.loads(data)
            if "error" in event:
                raise RuntimeError(event["error"])
            for key in ("usage", "timings"):
                if event.get(key):
                    meta[key] = event[key]
            for choice in event["choices"]:
                delta = choice["delta"]
                content += delta.get("content") or ""
                for call in delta.get("tool_calls") or []:
                    if call["index"] != 0:
                        raise ValueError("multiple calls")
                    call_id += call.get("id") or ""
                    name += call["function"].get("name") or ""
                    args += call["function"].get("arguments") or ""
                if first is None and (
                    content or call_id or name or args or delta.get("reasoning_content")
                ):
                    first = time.monotonic()
                    record("decode", phase=phase)
        else:
            raise ValueError("SSE ended before DONE")
    timing = meta["timings"]
    stats = dict(
        ttft=first - start,
        seconds=time.monotonic() - start,
        prompt=meta["usage"]["prompt_tokens"],
        generated=meta["usage"]["completion_tokens"],
        cached=timing["cache_n"],
        prefill=timing["prompt_per_second"],
        decode=timing["predicted_per_second"],
    )
    record("completion", phase=phase, **stats)
    if len(messages) == 1:
        if (
            name != "read_file"
            or not call_id
            or json.loads(args) != {"path": "tests.txt"}
        ):
            raise ValueError("wrong tool call")
        call = dict(
            type="function", id=call_id, function=dict(name=name, arguments=args)
        )
        messages.append(dict(role="assistant", content=content, tool_calls=[call]))
        messages.append(
            dict(
                role="tool",
                tool_call_id=call_id,
                content=" PASS" * 109 + "\nResult: 78",
            )
        )
    elif "78" not in content or "K7N42" not in content or name:
        raise ValueError("wrong answer or failed retrieval")
    return dict(stats, content=content)


def task(context):
    # Ten Tekken v15 tokens per line. Reserve room for tools, headers and both replies.
    code = "def helper(x): return x + 1\n" * ((context - 1024) // 10)
    return [
        dict(
            role="user",
            content="# Build key K7N42\n"
            + code
            + "Call read_file once for tests.txt. Then reply with the result and the build key.",
        )
    ]


def status(url, group, timeout=5):
    with HTTP.open(url + "/status", timeout=timeout) as response:
        state = json.load(response)
    if os.getpgid(state["instance"]["pid"]) != group:
        raise RuntimeError("port belongs to another process")
    return state


def replay(args, env):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    cmd = [
        "./splash",
        "serve",
        "--model",
        "antirez/mistral-5-nano-gguf",
        "--model-dir",
        args.gguf,
        "--offline",
        "--language-only",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--served-model-name",
        "nano",
        "--announce-served-name",
        "--queue-size",
        "1",
        "--max-concurrent-requests",
        "1",
        "--max-context",
        str(args.context),
        "--max-memory",
        "36G" if args.expert_gib else "46G",
        "--default-reasoning-effort",
        "none",
        "--request-timeout",
        "1800",
        "--idle-release",
        "10m" if args.serve else "15s",
    ]
    if args.expert_gib:
        cmd.extend(["--expert-memory", f"{args.expert_gib}G"])
    if not args.ane:
        cmd.append("--disable-ane")
    start = time.monotonic()
    with guarded(cmd, env, args.reserve, url=url, stdout=sys.stderr) as proc:

        def wait_for(phase, predicate, timeout=600):
            deadline = time.monotonic() + timeout
            while proc.poll() is None and time.monotonic() < deadline:
                try:
                    state = status(url, proc.pid)
                    if predicate(state):
                        record(
                            phase,
                            **{
                                k: state[k]
                                for k in ("memory_actual", "weights", "ane_ffn")
                            },
                            streamed_experts=state.get("streamed_experts"),
                            **snapshot(proc.pid),
                        )
                        return state
                except OSError:
                    pass
                time.sleep(0.5)
            raise RuntimeError(f"{phase} timeout or exit {proc.poll()}")

        ready = wait_for("warmup", lambda s: s["ready"])
        if ready["maximum_context_tokens"] != args.context:
            raise RuntimeError("wrong context")
        if args.expert_gib:
            store = ready.get("streamed_experts")
            if not store or not 0 < store["cap_bytes"] <= args.expert_gib * GIB:
                raise RuntimeError("wrong expert cache")
        startup = time.monotonic() - start
        record("ready", url=url, startup=startup, context=args.context, ane=args.ane)
        if args.serve:
            print(f"Pi: {url}/v1  model=nano", file=sys.stderr, flush=True)
            raise SystemExit(proc.wait())
        messages = task(args.context)
        first = completion(url, messages, "cold")
        wait_for("post-tool-call", lambda s: s["ready"])
        second = completion(url, messages, "append")
        if second["cached"] < first["prompt"] - 128:
            raise ValueError(
                "tool follow-up replayed the prompt instead of restoring GDP state"
            )
        if args.context == 131072 and first["prompt"] <= 65536:
            raise ValueError("retrieval prompt too short")
        elapsed = time.monotonic() - start
        wait_for("after-task", lambda s: s["ready"])
        wait_for("idle", lambda s: s["weights"]["released"], 90)
        if completion(url, messages, "reload")["content"] != second["content"]:
            raise ValueError("greedy reply changed after idle restore")
        wait_for(
            "restored",
            lambda s: not s["weights"]["released"] and s["weights"]["restores"] > 0,
        )
        return dict(
            startup=startup,
            total=elapsed,
            task=first["seconds"] + second["seconds"],
            **{
                phase + "_" + key: value
                for phase, row in (("cold", first), ("append", second))
                for key, value in row.items()
                if key != "content"
            },
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gguf", type=Path, nargs="?")
    parser.add_argument(
        "--context", type=int, choices=[4096, 32768, 65536, 131072], default=4096
    )
    parser.add_argument("--ane", action="store_true")
    parser.add_argument(
        "--expert-gib",
        type=int,
        help="fixed expert cache in GiB, SSD streaming with 36G Metal budget",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--serve", action="store_true")
    mode.add_argument("--ds4", type=Path)
    args = parser.parse_args()
    args.reserve = (49 if args.ane else 46) + int(args.context == 131072)
    if args.expert_gib is not None:
        if not 3 <= args.expert_gib <= 29:
            parser.error("--expert-gib expects 3..29 for the 36G profile")
        args.reserve = (
            args.expert_gib
            + 12
            + 4 * (args.ane or bool(args.ds4))
            + int(args.context == 131072)
        )
    if not args.gguf:
        preflight(args.reserve)
        return
    args.gguf = args.gguf.absolute()
    if args.ds4 and (args.ane or args.context != 4096):
        parser.error("DS4 parity is GPU-only at 4096")
    if args.gguf.stat().st_size != 49023321472:
        raise SystemExit("wrong Balanced size")
    preflight(args.reserve)
    for path, digest in [
        (args.gguf.with_name("tekken.json"), TEKKEN),
        (args.gguf, SHA),
    ]:
        with path.open("rb") as stream:
            if args.expert_gib:
                fcntl.fcntl(stream, fcntl.F_NOCACHE, 1)
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise SystemExit(f"checksum mismatch for {path.name}")
    rows = []
    for _ in range(1 if args.serve or args.ds4 else 3):
        with tempfile.TemporaryDirectory() as tmp:
            env = {
                k: v
                for k, v in os.environ.items()
                if not k.startswith(("SPLASH_", "DS4_"))
            }
            env.update(
                HOME=tmp,
                HF_HOME=tmp + "/hf",
                HF_HUB_OFFLINE="1",
                SPLASH_DATA_DIR=tmp + "/data",
                SPLASH_NANO_MEMORY="1",
            )
            if args.ds4:
                parity(args, env, Path(tmp))
                return
            rows.append(replay(args, env))
    record(
        "median", runs=len(rows), **{k: median(row[k] for row in rows) for k in rows[0]}
    )


if __name__ == "__main__":
    main()
