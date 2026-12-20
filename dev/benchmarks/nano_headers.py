"""Check Nano headers and corrupt fixtures without opening any tensor data."""

import argparse
import collections
import math
import os
import struct
import subprocess
import tempfile
from pathlib import Path
from unittest.mock import patch

from dev.benchmarks import nano_run
from dev.tests import server_fixtures as fixtures
from install import local, models
from install.gguf import Metadata
from server.chat_format import TEKKEN
from server.tekken import Tekken


def original_fixture(first, second):
    """Join the two tensor tables in memory with single-file offsets. No payload."""
    with first.open("rb") as stream:
        a = Metadata(stream, tensors=True)
    with second.open("rb") as stream:
        b = Metadata(stream, tensors=True)
    assert a.values["split.count"] == 2 and b.values["split.no"] == 1
    data = a.raw.copy()
    struct.pack_into("<Q", data, 8, len(a.tensors) + len(b.tensors))
    start = data.index(b"split.count") + len(b"split.count")
    assert struct.unpack_from("<I", data, start)[0] == 2
    struct.pack_into("<H", data, start + 4, 0)
    base = max(
        a.offsets[name]
        + math.prod(a.extents[name]) * {0: 128, 8: 34, 39: 17}[kind] // 32
        for name, kind in a.tensors.items()
    )
    for name, kind in b.tensors.items():
        dims = b.extents[name]
        data.extend(struct.pack("<Q", len(name)) + name.encode())
        data.extend(
            struct.pack(
                f"<I{len(dims)}QIQ",
                len(dims),
                *dims,
                kind,
                ((base + 31) & ~31) + b.offsets[name],
            )
        )
    return data


def http_fixture(tekken):
    tokenizer = Tekken(tekken)
    assert tokenizer.encode(nano_run.PROMPT, add_special_tokens=False) == nano_run.IDS

    def plan(text):
        tokens = tokenizer.encode(text, add_special_tokens=False)
        return fixtures.Plan([[i] for i in tokens], matched_tokens=0)

    for context in (4096, 32768, 65536, 131072):
        runtime = fixtures.FakeRuntime(
            plan('[TOOL_CALLS]read_file[ARGS]{"path":"tests.txt"}'), plan("78 K7N42")
        )
        harness = fixtures.Harness(
            runtime,
            tokenizer=tokenizer,
            queue_size=1,
            timeout=60,
            max_context=context,
            model="nano",
            vision=False,
            chat_format=TEKKEN,
            chat_templates=tokenizer,
        )
        try:
            url = f"http://127.0.0.1:{harness.server.server_port}"
            messages = nano_run.task(context)
            with patch.object(
                nano_run, "record"
            ):  # Never report timings from the scripted engine.
                first = nano_run.completion(url, messages, "call")["prompt"]
                second = nano_run.completion(url, messages, "answer")["prompt"]
            assert (
                context - 1024 < first
                and second + 128 < context
                and second - first == 128
            )
            print(
                f"Scripted HTTP SSE, capacity {context}, prompts {first} + {second - first} = {second}"
            )
        finally:
            harness.close()


def guard_and_parity_fixture():
    sample = dict(
        pressure=1, free_file=55 * nano_run.GIB, swap_mib=0, swapout=0, pageout=0
    )
    for samples in (
        [dict(sample, pressure=4)],
        [dict(sample, swap_mib=i) for i in (1, 2, 3)],
    ):
        with (
            patch.object(nano_run, "snapshot", side_effect=[sample, *samples, sample]),
            patch.object(nano_run, "record"),
        ):
            try:
                with nano_run.guarded(["/bin/sleep", "5"], os.environ, 46) as proc:
                    assert proc.wait(timeout=4) == -9
            except RuntimeError as error:
                assert "memory guard triggered" in str(error)
            else:
                raise AssertionError("guard did not stop its own process")
    steps = [
        dict(
            selected=dict(id=i),
            top_logprobs=[
                dict(token=dict(id=i + j), logprob=-j - 0.1) for j in range(5)
            ],
        )
        for i in range(8)
    ]
    try:
        nano_run.references(dict(prompt_tokens=len(nano_run.IDS), steps=steps[:-1]))
    except ValueError as error:
        assert "generation mismatch" in str(error)
    else:
        raise AssertionError("accepted incomplete DS4 generation")
    refs = nano_run.references(dict(prompt_tokens=len(nano_run.IDS), steps=steps))
    for i in (0, 1, 3, 7):
        ref = refs[f"step-{i}"]
        assert ref["prefill_tokens"] == len(nano_run.IDS)
        assert ref["prompt_tokens"] == nano_run.IDS + list(range(i))
        assert ref["all_steps_top1"] == list(range(i, 8))
        assert ref["first_step"]["id"] == i


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("balanced", type=Path)
    parser.add_argument("tekken", type=Path)
    parser.add_argument("--engine", default="build/splash")
    parser.add_argument("--original", nargs=2, type=Path)
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--metal", action="store_true")
    args = parser.parse_args()
    with args.balanced.open("rb") as stream:
        header = Metadata(stream, tensors=True)
    total = collections.Counter()
    for name, kind in header.tensors.items():
        block, size = {0: (1, 4), 8: (32, 34), 10: (256, 84), 39: (32, 17)}[kind]
        category = "shared"
        if name.startswith("mtp."):
            category = "mtp"
        elif "_exps." in name:
            category = "up" if "_up_" in name else "down"
        total[category] += math.prod(header.extents[name]) // block * size
    print(dict(total))
    assert total["down"] == 14797504512 and total["up"] == 23957864448
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "fixture.gguf"

        def check(data, error=None):
            path.write_bytes(data)
            result = subprocess.run(
                [args.engine, "model-check", "mistral", "none", args.tekken, tmp],
                text=True,
                capture_output=True,
                check=False,
            )
            if error is None:
                assert result.returncode == 0, result.stderr
                print(result.stdout.strip())
            else:
                assert result.returncode and error in result.stderr, result.stderr
                print(result.stderr.strip())

        def plan():
            if args.plan:
                for size in (4096, 32768, 65536, 131072):
                    subprocess.run(
                        [
                            "build/engine-tests/nemochonk-benchmark",
                            "build/splash.metallib",
                            path,
                            "--plan",
                            "--max-seq",
                            str(size),
                        ],
                        check=True,
                    )

        if args.original:
            original = original_fixture(*args.original)
            check(original)
            plan()
            bad = original.copy()
            name = b"blk.3.ffn_down_exps.weight"
            struct.pack_into("<I", bad, bad.index(name) + len(name) + 4 + 8 * 4, 10)
            check(bad, "type")

        raw = header.raw
        check(raw)
        plan()
        (Path(tmp) / "tekken.json").symlink_to(args.tekken.resolve())
        with tempfile.TemporaryDirectory() as scratch:
            _, target = local._inspect(path, None, True, Path(scratch))
            assert target.family.name == "NemoChonk-Nano-95B-A7B"
        path.write_bytes(raw.replace(b"[INST]", b"[TEST]", 1))
        with tempfile.TemporaryDirectory() as scratch:
            try:
                local._inspect(Path(tmp), None, True, Path(scratch))
            except models.ModelError as error:
                assert "vocabulary differs" in str(error), error
            else:
                raise AssertionError("mismatched vocabulary accepted")
        check(raw.replace(b"mistral5.variant", b"mistral5.unknown", 1), "Nano")
        check(raw[:-1], "truncated")
        name = b"blk.5.ffn_down_exps.weight"
        first = raw.index(name) + len(name) + 4
        for offset, fmt, value, error in [
            (0, "Q", 4095, "block aligned"),
            (0, "Q", 3840, "shape"),
            (8, "Q", 1 << 60, "overflow"),
            (24, "I", 39, "type"),
            (24, "I", 9999, "unknown ggml type"),
            (28, "Q", 0, "overlap"),
            (28, "Q", 1, "misaligned"),
            (28, "Q", 2**64 - 32, "overflow"),
        ]:
            changed = raw.copy()
            struct.pack_into("<" + fmt, changed, first + offset, value)
            check(changed, error)

        http_fixture(args.tekken)
        guard_and_parity_fixture()
        if args.metal:
            path.write_bytes(raw + bytes(32))
            result = subprocess.run(
                [
                    "build/engine-tests/nemochonk-benchmark",
                    "build/splash.metallib",
                    path,
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            assert result.returncode and "runs past the end" in result.stderr, (
                result.stderr
            )
            with tempfile.TemporaryDirectory() as empty:
                subprocess.run(
                    ["build/engine-tests/nano-moe", "build/splash.metallib", empty],
                    env=dict(os.environ, MTL_SHADER_VALIDATION="1"),
                    check=True,
                )


if __name__ == "__main__":
    main()
