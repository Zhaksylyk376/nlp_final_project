from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
MODULES = ["data", "linear", "transformer", "evaluate"]

RUNS = '''import os, subprocess, sys, shutil, torch
from pathlib import Path

print(torch.cuda.get_device_name(0))
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
Path("results/rureviews/proba").mkdir(parents=True, exist_ok=True)
RUNS = [
    ("ruroberta_large_s0", "ai-forever/ruRoberta-large", 1e-5, 0),
    ("xlmr_large_s0", "FacebookAI/xlm-roberta-large", 1e-5, 0),
    ("rubert_large_s0", "ai-forever/ruBert-large", 1e-5, 0),
    ("rumodernbert_base_s0", "deepvk/RuModernBERT-base", 3e-5, 0),
    ("ruroberta_large_s1", "ai-forever/ruRoberta-large", 1e-5, 1),
]
for name, model, lr, seed in RUNS:
    if Path(f"results/rureviews/train_{name}.json").exists():
        continue
    command = [sys.executable, "-u", "-m", "rureviews.transformer", "--model", model, "--name", name,
               "--lr", str(lr), "--seed", str(seed), "--epochs", "3", "--batch", "32", "--max-len", "256"]
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in process.stdout:
        print(line, end="")
    if process.wait():
        raise RuntimeError(f"{name} failed, see the log above")
    shutil.make_archive("rureviews_results", "zip", "results/rureviews")'''

nb = nbf.v4.new_notebook()
cells = ["!pip -q install mlflow\n!mkdir -p rureviews && touch rureviews/__init__.py"]
cells += [f"%%writefile rureviews/{m}.py\n" + (ROOT / "rureviews" / f"{m}.py").read_text() for m in MODULES]
cells += [
    RUNS,
    "!python -m rureviews.linear word\n!python -m rureviews.linear char\n!python -m rureviews.evaluate",
    'shutil.make_archive("rureviews_results", "zip", "results/rureviews")\ntry:\n    from google.colab import files\n    files.download("rureviews_results.zip")\nexcept ImportError:\n    print(Path("rureviews_results.zip").resolve())',
]
nb.cells = [nbf.v4.new_code_cell(c) for c in cells]
nb.metadata = {"accelerator": "GPU", "kernelspec": {"name": "python3", "display_name": "Python 3"}, "colab": {"gpuType": "T4"}}
nbf.write(nb, ROOT / "notebooks" / "05_rureviews_gpu.ipynb")
