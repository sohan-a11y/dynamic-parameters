"""Copies the public memories and the settings of the model list to your own storage. Visitors' private memories and keys are never copied.
   BACKUP_HF=1            a private dataset on your Hugging Face account (needs HF_TOKEN with write access)
   BACKUP_RCLONE=drive:x  any storage that rclone knows, such as Google Drive"""
import json, os, shutil, subprocess, sys, tempfile
from pathlib import Path
ROOT = Path(__file__).resolve().parent; DATA = Path(os.environ.get("DATA_DIR") or ROOT / "data")
def collect(to):
    lib = {i: d for i, d in json.load(open(DATA / "library.json")).items() if d.get("public")}
    (to / "adapters").mkdir(); (to / "library.json").write_text(json.dumps(lib, ensure_ascii=False, indent=1))
    for i in lib: os.link(DATA / "adapters" / f"{i}.gguf", to / "adapters" / f"{i}.gguf")
    for f in ("models.json", "totals.json"):
        if (DATA / f).exists(): shutil.copy(DATA / f, to / f)
    return len(lib)
def repo(api): return os.environ.get("BACKUP_HF_REPO") or api.whoami()["name"] + "/dynamic-parameters-backup"
def save():
    ok = True
    with tempfile.TemporaryDirectory(dir=DATA) as t:
        n = collect(Path(t))
        if os.environ.get("BACKUP_HF"):
            try:
                from huggingface_hub import HfApi
                api = HfApi(token=os.environ.get("HF_TOKEN")); r = repo(api); api.create_repo(r, repo_type="dataset", private=True, exist_ok=True)
                if not api.repo_info(r, repo_type="dataset").private: raise RuntimeError(f"{r} is public. Make it private first.")
                api.upload_folder(folder_path=t, repo_id=r, repo_type="dataset", commit_message=f"{n} memories"); print(f"Saved {n} memories to your private Hugging Face dataset {r}")
            except Exception as e: ok = False; print("Hugging Face backup failed:", str(e)[:300], file=sys.stderr)
        if os.environ.get("BACKUP_RCLONE"):
            p = subprocess.run(["rclone", "copy", t, os.environ["BACKUP_RCLONE"]], capture_output=True, text=True)
            if p.returncode: ok = False; print("rclone backup failed:", p.stderr[-300:], file=sys.stderr)
            else: print(f"Saved {n} memories to {os.environ['BACKUP_RCLONE']}")
    if not (os.environ.get("BACKUP_HF") or os.environ.get("BACKUP_RCLONE")): ok = False; print("No backup place is set. Set BACKUP_HF=1 or BACKUP_RCLONE in .env.", file=sys.stderr)
    return ok
def restore():
    with tempfile.TemporaryDirectory(dir=DATA) as t:
        if os.environ.get("BACKUP_HF"):
            from huggingface_hub import HfApi
            api = HfApi(token=os.environ.get("HF_TOKEN")); api.snapshot_download(repo(api), repo_type="dataset", local_dir=t)
        elif os.environ.get("BACKUP_RCLONE"): subprocess.run(["rclone", "copy", os.environ["BACKUP_RCLONE"], t], check=True)
        else: sys.exit("No backup place is set.")
        f = DATA / "library.json"; lib = json.load(open(f)) if f.exists() else {}; new = json.load(open(Path(t) / "library.json")); (DATA / "adapters").mkdir(parents=True, exist_ok=True); n = 0
        for i, d in new.items():
            a = Path(t) / "adapters" / f"{i}.gguf"
            if i not in lib and a.exists() and i.isalnum(): shutil.copy(a, DATA / "adapters" / a.name); lib[i] = d; n += 1
        f.write_text(json.dumps(lib, ensure_ascii=False, indent=1)); print(f"Restored {n} memories. Restart the demo to load them.")
if __name__ == "__main__":
    if sys.argv[1:] == ["restore"]: restore()
    else: sys.exit(0 if save() else 1)
