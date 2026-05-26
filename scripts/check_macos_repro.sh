#!/bin/bash
set -e

DATA=${DATA:-./path_data}
PROTOCOL=${PROTOCOL:-CASIA_FASD-MSU_MFSD-ReplayAttack@OULU_NPU}

python - <<'PY'
import importlib.util
import sys

print("Python:", sys.version)
for name in ["torch", "torchvision", "dassl", "yacs", "scipy", "sklearn", "tqdm", "ftfy", "regex"]:
    spec = importlib.util.find_spec(name)
    print(f"{name}:", "OK" if spec else "MISSING")

try:
    import torch
    print("torch version:", torch.__version__)
    print("MPS available:", hasattr(torch.backends, "mps") and torch.backends.mps.is_available())
    print("CUDA available:", torch.cuda.is_available())
except Exception as exc:
    print("torch check failed:", exc)
PY

python - <<PY
import os
data = os.path.abspath("${DATA}")
protocol = "${PROTOCOL}"
print("DATA:", data)
print("PROTOCOL:", protocol)
if not os.path.isdir(data):
    raise SystemExit(f"Missing data directory: {data}")
proto_dir = os.path.join(data, "dg_protocol")
if not os.path.isdir(proto_dir):
    raise SystemExit(f"Missing dg_protocol directory: {proto_dir}")

if "@" not in protocol:
    raise SystemExit("Protocol should look like trainA-trainB@testC")
train, test = protocol.split("@", 1)
domains = train.split("-") + test.split("-")
missing = []
for domain in domains:
    for split in ["train", "dev"]:
        path = os.path.join(proto_dir, f"{domain}_video_{split}.txt")
        if not os.path.isfile(path):
            missing.append(path)
if missing:
    raise SystemExit("Missing protocol files:\\n" + "\\n".join(missing))
print("Protocol files: OK")
PY
