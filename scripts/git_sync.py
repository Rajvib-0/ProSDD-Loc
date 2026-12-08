import argparse
import subprocess
import time
from typing import List


def run_cmd(cmd: List[str], check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, check=check, text=True, capture_output=True)


def sync_files_to_git(
    paths: List[str],
    commit_msg: str,
    branch: str = "runs",
    max_retries: int = 4,
) -> bool:
    """
    Safe multi-account push helper: stages deterministic shard files, commits,
    and loops pull --rebase + push so concurrent Colab accounts never collide.
    """
    try:
        run_cmd(["git", "add"] + paths, check=True)
        diff = run_cmd(["git", "diff", "--cached", "--quiet"], check=False)
        if diff.returncode == 0:
            print("[git_sync] Nothing new to commit.")
            return True
        run_cmd(["git", "commit", "-m", commit_msg], check=True)
    except subprocess.CalledProcessError as e:
        print(f"[git_sync] Commit failed: {e.stderr}")
        return False

    for attempt in range(1, max_retries + 1):
        try:
            run_cmd(["git", "pull", "--rebase", "origin", branch], check=False)
            run_cmd(["git", "push", "origin", f"HEAD:{branch}"], check=True)
            print(f"[git_sync] Pushed {paths} to origin/{branch} (attempt {attempt}).")
            return True
        except subprocess.CalledProcessError as e:
            print(f"[git_sync] Push attempt {attempt} failed: {e.stderr.strip()}")
            time.sleep(3 * attempt)
    return False


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--paths", nargs="+", required=True)
    p.add_argument("--msg", default="chore: sync experiment shard")
    p.add_argument("--branch", default="runs")
    args = p.parse_args()
    ok = sync_files_to_git(args.paths, args.msg, branch=args.branch)
    raise SystemExit(0 if ok else 1)
