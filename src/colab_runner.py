# Helper CLI to sync this repo, run fast_sim training on a Colab GPU, and download src/outputs.
# Run from repo root:
#   python -m src.colab_runner up --gpu T4
#   python -m src.colab_runner run --module src.models.dqn.train
#   python -m src.colab_runner stop

import argparse
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import time

REPO_ROOT = Path(__file__).resolve().parent.parent
REMOTE_DIR = "/content/cs175"
REMOTE_CODE_TAR = "/content/cs175.tar.gz"
REMOTE_OUT_TAR = "/content/outputs.tar.gz"
GPU_CHOICES = ("T4", "L4", "G4", "A100", "H100")
SKIP_DIRS = {"__pycache__", "outputs", ".ipynb_checkpoints"}
CONN_LOST_MARKER = "RuntimeError: Connection was lost."

# template python script executed inside the remote colab kernel during `run`
REMOTE_RUN = """\
import os
from pathlib import Path
import shutil, subprocess, sys, tarfile

# clear any old archive first so a failed run never downloads stale outputs
archive = Path({out_tar!r})
if archive.exists():
    archive.unlink()

# pipe child output through sys.stdout so colab exec prints it live
proc = subprocess.Popen(
    {cmd_expr},
    cwd={remote_dir!r},
    shell={shell!r},
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
    bufsize=1,
    env=dict(os.environ, PYTHONUNBUFFERED="1"),
)
for line in proc.stdout:
    sys.stdout.write(line)
    sys.stdout.flush()
proc.stdout.close()
if proc.wait() != 0:
    raise RuntimeError(f"remote command failed ({{proc.returncode}})")

out_dir = Path({remote_dir!r}) / "src" / "outputs"
if {out_subdir!r}:
    out_dir = out_dir / {out_subdir!r}
out_dir.mkdir(parents=True, exist_ok=True)

# optional google drive backup for longer runs in case colab disconnects
if {drive_dir!r}:
    my_drive = Path("/content/drive/MyDrive")
    if not my_drive.is_dir():
        raise RuntimeError("Google Drive is not mounted; run up with --drive-dir first")
    dest = my_drive / {drive_dir!r}
    shutil.copytree(out_dir, dest, dirs_exist_ok=True)

# bundle all saved checkpoints, nested run dirs, and csv logs into one tar.gz for download
with tarfile.open(archive, "w:gz") as tf:
    for p in sorted(out_dir.rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts and not p.name.endswith(".pyc"):
            tf.add(p, arcname=p.relative_to(out_dir).as_posix())
"""


def _colab(*args, stdin_text=None):
    """ Run a google-colab-cli subcommand and raise on failure. """
    subprocess.run(["colab", *args], input=stdin_text, text=True, check=True)


def _exec_python(session, code, retries=2):
    """ Pipe a Python script to `colab exec`, killing and retrying if the websocket hangs. """
    # pass --timeout 0 because colab exec defaults to a 30s idle timeout
    # also stream stdout so we can catch a dropped websocket and avoid hanging forever
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    for attempt in range(retries + 1):
        proc = subprocess.Popen(
            ["colab", "exec", "-s", session, "--timeout", "0"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=env,
        )
        hung = False
        try:
            proc.stdin.write(code)
            proc.stdin.close()
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                # colab exec sometimes prints this and stalls instead of exiting
                if CONN_LOST_MARKER in line:
                    hung = True
                    proc.terminate()
                    break
            proc.stdout.close()
            try:
                rc = proc.wait(timeout=3 if hung else None)
            except subprocess.TimeoutExpired:
                proc.kill()
                rc = proc.wait()
        except BaseException:
            # clean up child process on Ctrl+C or unexpected errors
            proc.kill()
            proc.wait()
            raise

        if hung:
            if attempt < retries:
                time.sleep(2)
                continue
            raise RuntimeError("colab exec lost websocket connection")
        if rc != 0:
            raise subprocess.CalledProcessError(rc, proc.args)
        return


def _tar_filter(info):
    """ Skip local caches, checkpoints, and bytecode when bundling src/. """
    if any(p in SKIP_DIRS for p in Path(info.name).parts) or info.name.endswith(".pyc"):
        return None
    return info


def pack_bundle(tar_path, include_requirements=True):
    """ Pack src/ (excluding caches and outputs) and optional requirements-colab.txt into a tar.gz. """
    tar_path = Path(tar_path)
    with tarfile.open(tar_path, "w:gz") as tf:
        tf.add(REPO_ROOT / "src", arcname="src", filter=_tar_filter)
        if include_requirements:
            tf.add(REPO_ROOT / "requirements-colab.txt", arcname="requirements-colab.txt")
    return tar_path


def _upload_bundle(session, include_requirements=False):
    """ Pack and upload local code tarball to /content/cs175.tar.gz. """
    with tempfile.TemporaryDirectory() as tmp:
        local_tar = pack_bundle(Path(tmp) / "cs175.tar.gz", include_requirements=include_requirements)
        # remote paths in colab upload are rooted at /, so always prefix /content/
        _colab("upload", "-s", session, str(local_tar), REMOTE_CODE_TAR)


def _unpack_code(install_deps=False):
    """ Return remote Python snippet to unpack /content/cs175.tar.gz and optionally install deps. """
    script = (
        "import os, subprocess, sys, tarfile\n"
        f"os.makedirs({REMOTE_DIR!r}, exist_ok=True)\n"
        f"with tarfile.open({REMOTE_CODE_TAR!r}, 'r:gz') as tf:\n"
        f"    tf.extractall({REMOTE_DIR!r}, filter='data')\n"
    )
    if install_deps:
        req = f"{REMOTE_DIR}/requirements-colab.txt"
        script += (
            "print('installing colab requirements...', flush=True)\n"
            f"subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-r', {req!r}], check=True)\n"
            "print('colab requirements ready', flush=True)\n"
        )
    return script


def sync_code(session, include_requirements=False, install_deps=False):
    """ Upload local code tarball to /content/cs175 and optionally install Colab deps. """
    _upload_bundle(session, include_requirements=include_requirements)
    _exec_python(session, _unpack_code(install_deps=install_deps))


def _start_vm(args):
    """ Provision a named Colab GPU runtime session. """
    cmd = ["new", "-s", args.session, "--gpu", args.gpu]
    if args.high_mem:
        cmd.append("--high-mem")
    _colab(*cmd)


def cmd_up(args):
    """ Start a reusable Colab session, sync code, install deps, and optionally mount Drive. """
    _start_vm(args)
    sync_code(args.session, include_requirements=True, install_deps=True)
    if args.drive_dir:
        # colab drivemount prompts interactively in the terminal once per session
        _colab("drivemount", "-s", args.session)


def cmd_run(args):
    """ Run a Python module or shell command on Colab and download src/outputs/ back locally. """
    created = False
    try:
        setup = ""
        if args.ephemeral:
            # fresh vm for one job, with dependencies installed before running
            _start_vm(args)
            created = True
            _upload_bundle(args.session, include_requirements=True)
            if args.drive_dir:
                _colab("drivemount", "-s", args.session)
            setup = _unpack_code(install_deps=True)
        elif not args.no_sync:
            # reuse active session and push only latest local src/ edits
            _upload_bundle(args.session, include_requirements=False)
            setup = _unpack_code(install_deps=False)

        cmd_expr = f"[sys.executable, '-m', {args.module!r}]" if args.module else repr(args.cmd)
        # combine unpack, optional pip install, training, and output packing into one colab exec
        remote_script = setup + REMOTE_RUN.format(
            out_tar=REMOTE_OUT_TAR,
            remote_dir=REMOTE_DIR,
            cmd_expr=cmd_expr,
            shell=args.module is None,
            drive_dir=args.drive_dir,
            out_subdir=args.out_subdir,
        )
        _exec_python(args.session, remote_script)

        # pull the packed outputs tarball back and extract into local src/outputs/ (or requested subdir)
        local_out = REPO_ROOT / "src" / "outputs"
        if args.out_subdir:
            local_out = local_out / args.out_subdir
        local_out.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as tmp:
            local_tar = Path(tmp) / "outputs.tar.gz"
            _colab("download", "-s", args.session, REMOTE_OUT_TAR, str(local_tar))
            with tarfile.open(local_tar, "r:gz") as tf:
                names = tf.getnames()
                tf.extractall(local_out, filter="data")
        rel_out = f"src/outputs/{args.out_subdir}" if args.out_subdir else "src/outputs"
        print(f"downloaded {len(names)} file(s) to {rel_out}/")
    finally:
        # always tear down ephemeral VMs even on errors or Ctrl+C so credits don't idle
        if created:
            _colab("stop", "-s", args.session)


def build_parser():
    """ Build the CLI argument parser for up, sync, run, and stop subcommands. """
    parser = argparse.ArgumentParser(description="Run CS175 fast_sim training on Google Colab via colab CLI")
    sub = parser.add_subparsers(dest="subcommand", required=True)
    p_up = sub.add_parser("up", help="Start a Colab session, upload code, and install deps")
    p_sync = sub.add_parser("sync", help="Re-upload local src/ to an active Colab session")
    p_run = sub.add_parser("run", help="Run a module or command on Colab and download src/outputs/")
    p_stop = sub.add_parser("stop", help="Stop a named Colab session")

    # shared session and hardware flags
    for p in (p_up, p_sync, p_run, p_stop):
        p.add_argument("-s", "--session", default="cs175")
    for p in (p_up, p_run):
        p.add_argument("--gpu", default="T4", choices=GPU_CHOICES)
        p.add_argument("--high-mem", action="store_true")
        p.add_argument("--drive-dir", default=None, help="Optional MyDrive folder for backup")

    # target command and lifecycle options for `run`
    target = p_run.add_mutually_exclusive_group(required=True)
    target.add_argument("--module", help="Python module to run via python -m (e.g. src.models.dqn.train)")
    target.add_argument("--cmd", help="Shell command to run inside /content/cs175")
    p_run.add_argument("--ephemeral", action="store_true", help="Create VM, run job, download outputs, and stop VM")
    p_run.add_argument("--no-sync", action="store_true", help="Skip syncing src/ before running")
    p_run.add_argument("--out-subdir", default="", help="Optional subfolder under src/outputs to sync back")

    p_up.set_defaults(func=cmd_up)
    p_sync.set_defaults(func=lambda a: sync_code(a.session))
    p_run.set_defaults(func=cmd_run)
    p_stop.set_defaults(func=lambda a: _colab("stop", "-s", a.session))
    return parser


if __name__ == "__main__":
    args = build_parser().parse_args()
    args.func(args)