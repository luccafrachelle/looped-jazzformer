"""Run a queue of configs sequentially: ``run_queue.py queues/<x>.txt [--root .] [--cmd TEMPLATE]``.

Meant for tmux, without active monitoring, under
``systemd-inhibit --what=sleep:idle:handle-lid-switch .venv/bin/python scripts/run_queue.py queues/<x>.txt``.
Each non-empty line (``#`` comments skipped) is a config path relative to the root; the queue file is re-read
after every run, so lines appended meanwhile are picked up. For each config (name = its ``name`` or stem):
- runs/<name>/ marked DONE, DIVERGED or SPIKE: skipped;
- otherwise ``python scripts/check_env.py && python scripts/train.py <cfg>`` runs in a subprocess (cwd = root);
- exit 3 (DIVERGED/SPIKE): with ``on_diverge: halve_lr``, writes runs/<name>/ALERT, writes
  configs/<name>_lr2.yaml with half the LR and appends it to the queue (once per run: a ``_lr2`` run that
  diverges only gets its ALERT); with ``drop``, only logged (select_lr / select_ft count it as bpn = inf);
- exit 4 (DISKFULL): writes queues/<x>.ALERT_DISK and stops the queue (exit 4);
- any other non-zero exit: retried once (train resumes from last.pt); if it fails again, ALERT and go on.
Everything is logged with timestamps in queues/<x>.log; the training output goes to this terminal.
"""
import argparse
import shlex
import subprocess
import sys
import time
from pathlib import Path

import yaml

from jazzloop import ROOT

MARKS = ("DONE", "DIVERGED", "SPIKE")
DEFAULT_CMD = (f"{shlex.quote(sys.executable)} scripts/check_env.py && "
               f"{shlex.quote(sys.executable)} scripts/train.py {{cfg}}")
BASE_ON_DIVERGE = "drop"


class Queue:
    def __init__(self, path: Path, root: Path, cmd: str):
        self.path, self.root, self.cmd = path, root, cmd
        self.log_path = path.with_suffix(".log")
        self.alert_disk = path.with_suffix(".ALERT_DISK")
        self.runs = root / "runs"

    def log(self, msg: str) -> None:
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
        print(f"run_queue: {line}", flush=True)
        with open(self.log_path, "a") as f:
            f.write(line + "\n")

    def lines(self) -> list[str]:
        return [ln.strip() for ln in self.path.read_text().splitlines()
                if ln.strip() and not ln.lstrip().startswith("#")]

    def cfg_path(self, line: str) -> Path:
        p = Path(line)
        return p if p.is_absolute() else self.root / p

    def run(self, cfg: Path) -> int:
        cmd = self.cmd.format(cfg=shlex.quote(str(cfg)))
        return subprocess.run(cmd, shell=True, cwd=self.root).returncode

    def alert(self, name: str, msg: str) -> None:
        d = self.runs / name
        d.mkdir(parents=True, exist_ok=True)
        with open(d / "ALERT", "a") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}\n")

    def restart(self, line: str, cfg: dict, name: str) -> str:
        """Write configs/<name>_lr2.yaml (half the LR) and append it to the queue if not there yet."""
        new_name = f"{name}_lr2"
        new_line = Path(line).with_name(f"{new_name}.yaml").as_posix()
        p = self.cfg_path(new_line)
        p.write_text(yaml.safe_dump({**cfg, "name": new_name, "lr": float(cfg["lr"]) / 2}, sort_keys=False))
        if new_line not in self.lines():
            text = self.path.read_text()
            with open(self.path, "a") as f:
                f.write(("" if text.endswith("\n") or not text else "\n") + new_line + "\n")
        return new_line

    def handle(self, line: str) -> int | None:
        """Run one queue line; returns 4 to stop the queue."""
        cfg_path = self.cfg_path(line)
        try:
            cfg = yaml.safe_load(cfg_path.read_text()) or {}
        except (OSError, yaml.YAMLError) as e:
            self.log(f"{line}: cannot read the config ({e}); skipped")
            return None
        name = cfg.get("name", cfg_path.stem)
        marks = [m for m in MARKS if (self.runs / name / m).exists()]
        if marks:
            self.log(f"{name}: skipped ({marks[0]})")
            return None
        self.log(f"{name}: start ({line})")
        code = self.run(cfg_path)
        if code not in (0, 3, 4):
            self.log(f"{name}: exit {code}; retrying once (resume)")
            code = self.run(cfg_path)
        if code == 0:
            self.log(f"{name}: DONE")
        elif code == 3:
            status = next((m for m in ("DIVERGED", "SPIKE") if (self.runs / name / m).exists()), "DIVERGED/SPIKE")
            on_div = cfg.get("on_diverge", BASE_ON_DIVERGE)
            if on_div == "halve_lr" and not name.endswith("_lr2"):
                new = self.restart(line, cfg, name)
                self.alert(name, f"{status}: restarted with half the LR as {new}")
                self.log(f"{name}: {status}; ALERT; restart with half the LR queued: {new}")
            elif on_div == "halve_lr":
                self.alert(name, f"{status}: the half-LR restart diverged too; not restarted again")
                self.log(f"{name}: {status}; ALERT; restart already used, not requeued")
            else:
                self.log(f"{name}: {status} (on_diverge drop: failed grid point, not restarted)")
        elif code == 4:
            self.alert_disk.write_text(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {name}: DISKFULL (< 10 GB free); "
                                       f"queue stopped. Free space (scripts/cleanup.py) and restart the queue.\n")
            self.log(f"{name}: DISKFULL; wrote {self.alert_disk.name}; queue stopped")
            return 4
        else:
            self.alert(name, f"exit {code} twice")
            self.log(f"{name}: exit {code} again; ALERT; going on")
        return None

    def run_all(self) -> int:
        if self.alert_disk.exists():
            self.alert_disk.unlink()
            self.log(f"previous {self.alert_disk.name} cleared")
        self.log(f"queue {self.path.name}: start")
        i = 0
        while True:
            lines = self.lines()
            if i >= len(lines):
                break
            if self.handle(lines[i]) == 4:
                return 4
            i += 1
        self.log(f"queue {self.path.name}: end")
        return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("queue")
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--cmd", default=DEFAULT_CMD, help="shell command template with {cfg} (default: check_env + train)")
    a = ap.parse_args(argv)
    root = Path(a.root).resolve()
    q = Path(a.queue)
    q = q if q.is_absolute() else (Path.cwd() / q if (Path.cwd() / q).exists() else root / q)
    return Queue(q.resolve(), root, a.cmd).run_all()


if __name__ == "__main__":
    sys.exit(main())
