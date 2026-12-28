#!/usr/bin/env python3
"""Damages the model files in fixtures/ at random and loads them. Loading may fail, but it must not trap
or hang, and what does load must answer.

    python3 tools/fuzz.py [FILES] [SEED]

FILES is 20000 if left out. Needs nothing but Python. A file that traps is kept.
"""
import collections
import pathlib
import random
import re
import resource
import shutil
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
BATCH = 200
SECONDS = 10  # for one batch, which normally takes a fraction of a second
MEMORY = 4 << 30  # bytes, so that a runaway load does not take the whole machine
ENOUGH = 5  # bad files before it stops
NUMBER = re.compile(rb"-?\d[\d.eE+-]*")
ODD = [b"-1", b"0", b"1", b"7", b"3.5", b"2147483647", b"4294967295", b"4294967296", b"18446744073709551615",
       b"-9223372036854775808", b"1e400", b"1e-400", b"nan", b"inf", b"", b"null", b"[]"]


def damage(rng, raw):
    for _ in range(rng.choice([1, 1, 1, 2, 4])):
        kind = rng.randrange(6)
        i = rng.randrange(len(raw) or 1)
        j = i + rng.randrange(200)
        if kind == 0:
            raw = raw[:i]
        elif kind == 1:
            raw = raw[:i] + bytes([rng.randrange(256)]) + raw[i + 1:]
        elif kind == 2:
            raw = raw[:i] + raw[j:]
        elif kind == 3:
            raw = raw[:j] + raw[i:j] + raw[j:]
        else:  # Another number still gives a file that can be read, so this gets furthest.
            found = list(NUMBER.finditer(raw, i, i + 400))
            if found:
                at = rng.choice(found)
                raw = raw[:at.start()] + rng.choice(ODD) + raw[at.end():]
    return raw


def limit():
    resource.setrlimit(resource.RLIMIT_AS, (MEMORY, MEMORY))


def run(program, paths):
    """The output, and what went wrong or None."""
    try:
        p = subprocess.run([program, *paths], capture_output=True, text=True, errors="replace",
                           timeout=SECONDS, preexec_fn=limit)
    except subprocess.TimeoutExpired:
        return "", "hangs"
    if p.returncode == 0:
        return p.stdout, None
    return p.stdout, (p.stderr.strip() or f"exit {p.returncode}").splitlines()[0]


def main():
    files = int(sys.argv[1]) if len(sys.argv) > 1 else 20_000
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    rng = random.Random(seed)
    whole = [(p.suffix, p.read_bytes()) for p in sorted((ROOT / "fixtures").iterdir()) if not p.name.endswith(".cases.json")]
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="transilvania-fuzz-"))
    program = tmp / "answers"
    subprocess.run(["blood", "build", "--release", "transilvania_examples.answers.main", "-o", program],
                   cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
    ends = collections.Counter()
    wrong = 0
    for start in range(0, files, BATCH):
        paths = []
        for i in range(min(BATCH, files - start)):
            suffix, raw = rng.choice(whole)
            paths.append(tmp / f"{start + i}{suffix}")
            paths[-1].write_bytes(damage(rng, raw))
        out, problem = run(program, paths)
        bad = set()
        if problem:  # Which one was it?
            for p in paths:
                one, problem = run(program, [p])
                if problem:
                    bad.add(p)
                    print(f"WRONG {p}: {problem}", flush=True)
                    if wrong + len(bad) >= ENOUGH:
                        break
                else:
                    out += one
            if not bad:
                sys.exit(f"A run of {len(paths)} files failed, but none of them does so alone. They are in {tmp}")
        said = dict(line.split(" ", 1) for line in out.splitlines() if line.startswith(str(tmp)))
        for p in paths:
            if p in bad or bad and str(p) not in said:  # after enough bad files the rest is not run
                continue
            ends[re.match(r"(?:refused )?([\w.]+)", said[str(p)])[1]] += 1
            p.unlink()
            p.with_suffix(".answers").unlink(missing_ok=True)
        wrong += len(bad)
        if wrong >= ENOUGH:
            files = start + len(paths)
            break
    for what, count in ends.most_common():
        print(f"{count:7}  {what}")
    print(f"{files} damaged files, seed {seed}: {wrong or 'none'} trapped or hung")
    if wrong:
        sys.exit(f"The files are in {tmp}")
    shutil.rmtree(tmp)


main()
