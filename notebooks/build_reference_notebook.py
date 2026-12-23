from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
MODULES = ["data", "transformer", "lora", "evaluate"]

SETUP = '''!nvidia-smi -L
!pip -q install -U peft bitsandbytes accelerate
!test -d /content/nlp_final_project || git clone -q https://github.com/Zhaksylyk376/nlp_final_project /content/nlp_final_project
%cd /content/nlp_final_project'''

STORAGE = '''import os
from pathlib import Path

from google.colab import drive

drive.mount("/content/drive")
saved = Path("/content/drive/MyDrive/rureviews_reference")
(saved / "proba").mkdir(parents=True, exist_ok=True)
local = Path("results/rureviews_reference")
if local.exists() and not local.is_symlink():
    import shutil
    shutil.copytree(local, saved, dirs_exist_ok=True)
    shutil.rmtree(local)
if not local.is_symlink():
    local.symlink_to(saved)
os.environ["RUREVIEWS_SPLIT"] = "reference"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"'''

RUNS = '''import subprocess, sys

FULL = ["rureviews.transformer", "--epochs", "3", "--batch", "32", "--max-len", "256"]
RUNS = [
    ("ruroberta_large_s0", [*FULL, "--model", "ai-forever/ruRoberta-large", "--lr", "1e-5"]),
    ("xlmr_large_s0", [*FULL, "--model", "FacebookAI/xlm-roberta-large", "--lr", "1e-5"]),
    ("qwen3_4b_lora", ["rureviews.lora", "--model", "Qwen/Qwen3-4B", "--family", "decoder", "--four-bit"]),
    ("frida_lora", ["rureviews.lora", "--model", "ai-forever/FRIDA", "--family", "frida"]),
    ("rubert_large_s0", [*FULL, "--model", "ai-forever/ruBert-large", "--lr", "1e-5"]),
    ("rumodernbert_base_s0", [*FULL, "--model", "deepvk/RuModernBERT-base", "--lr", "3e-5"]),
    ("xlmr_large_s1", [*FULL, "--model", "FacebookAI/xlm-roberta-large", "--lr", "1e-5", "--seed", "1"]),
    ("ruroberta_large_s1", [*FULL, "--model", "ai-forever/ruRoberta-large", "--lr", "1e-5", "--seed", "1"]),
    ("rubert_tiny2", ["rureviews.transformer", "--model", "cointegrated/rubert-tiny2", "--batch", "64", "--lr", "1e-4", "--max-len", "128"]),
]


def run(command):
    process = subprocess.Popen([sys.executable, "-u", "-m", *command], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in process.stdout:
        print(line, end="")
    return process.wait()


for kind in ("word", "char"):
    if not (saved / f"proba/tfidf_{kind}_test.npy").exists():
        run(["rureviews.linear", kind])

failed = []
for name, command in RUNS:
    if (saved / f"train_{name}.json").exists():
        print("done earlier:", name)
        continue
    if run([*command, "--name", name]):
        failed.append(name)
        for path in (saved / "proba").glob(f"{name}_*.npy"):
            path.unlink()
print("failed:", failed)'''

FINISH = '''unfinished = {p.name.rsplit("_", 1)[0] for p in (saved / "proba").glob("*.npy")} - {n for n, _ in RUNS if (saved / f"train_{n}.json").exists()} - {"tfidf_word", "tfidf_char"}
assert not unfinished, unfinished
run(["rureviews.evaluate"])
import shutil
from google.colab import files
files.download(shutil.make_archive("/content/rureviews_reference", "zip", saved))'''

nb = nbf.v4.new_notebook()
cells = [SETUP]
cells += [f"%%writefile rureviews/{m}.py\n" + (ROOT / "rureviews" / f"{m}.py").read_text() for m in MODULES]
cells += [STORAGE, RUNS, FINISH]
nb.cells = [nbf.v4.new_code_cell(c) for c in cells]
nb.metadata = {"accelerator": "GPU", "kernelspec": {"name": "python3", "display_name": "Python 3"}, "colab": {"gpuType": "T4"}}
nbf.write(nb, ROOT / "notebooks" / "06_rureviews_reference_split.ipynb")
