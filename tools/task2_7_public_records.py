"""Keep exact local manifests and substitute path anchors in public Task 2.7 text logs."""
import argparse
import json
import locale
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT/"results"
LOCAL = RUNS/"task2_7/local_records"


def portable(paths, value):
    for path, label in paths:
        texts = {str(path),path.as_posix(),json.dumps(str(path))[1:-1],
                 json.dumps(str(path),ensure_ascii=False)[1:-1]}
        for old in sorted(texts,key=len,reverse=True):
            value = re.sub(re.escape(old),lambda _: label,value,flags=re.IGNORECASE)
    return value


def decode_log(raw):
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode(locale.getpreferredencoding(False))


def publish(arena):
    arena_env = arena.parent.parent
    paths = [(ROOT,"${PROJECT_ROOT}"), (arena,"${ARENA_CHECKOUT}"),
             (arena_env,"${ARENA_WORKSPACE}"), (Path.home(),"${USER_HOME}")]
    dirs = (RUNS/"arena_baseline/crius_2000_cpu", RUNS/"task2_7/crius_2000_ref",
            RUNS/"task2_7/crius_2000_instrumented")
    for d in dirs:
        if d.exists() and json.loads((d/"run.json").read_text(encoding="utf-8")).get("exit_code") is None:
            raise ValueError(f"Refusing to change active run records: {d.name}")
    for d in (*dirs, RUNS/"task2_7/original_process", RUNS/"task2_7/observer_process"):
        for file in sorted(d.glob("*")):
            if not file.is_file() or file.suffix not in {".json", ".jsonl", ".log"}:
                continue
            original=file.read_bytes()
            value = decode_log(original) if file.suffix==".log" else original.decode("utf-8-sig")
            clean = portable(paths,value)
            if value == clean:
                continue
            backup = LOCAL/file.relative_to(RUNS)
            backup.parent.mkdir(parents=True,exist_ok=True)
            if not backup.exists():
                with backup.open("xb") as f:
                    f.write(original)
            if file.suffix == ".json":
                json.loads(clean)
            elif file.suffix == ".jsonl":
                for line in clean.splitlines():
                    json.loads(line)
            file.write_bytes(clean.encode("utf-8"))
            print(file.relative_to(ROOT))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arena",required=True,type=Path)
    publish(parser.parse_args().arena.resolve())
