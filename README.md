<h1 align="center">DGPDL: Domain-Guided Prompt Distribution Learning for Generalizable Face Anti-spoofing</h1>

<div align='center'>
    <a href='https://github.com/liuajian' target='_blank'><strong>Ajian Liu</strong></a>&emsp;
    <a href='https://scholar.google.com/citations?user=isWtY64AAAAJ&hl=zh-CN' target='_blank'><strong>GoogleScholar</strong>&emsp;
</div>
<div align='center'>
    </sup>CBSR, MAIS, CASIA&emsp;
</div>

<p align="center">
  <img src="./asset/DGPDL.png" alt="showcase">
  <br>
</p>

## 🔥 Updates
- **`2025/07/21`**: We have built an initial version of the DGPDL-FAS. Continuous updates!
- **`2024/12/05`**: We have restructured the management format of the face anti-spoofing datasets, [CASIA-FAS-Dataset](https://github.com/liuajian/CASIA-FAS-Dataset). Continuous updates!

## Introduction 📖
This repo, named **DGPDL-FAS**, contains the official PyTorch implementation for our paper).
We are actively updating and improving this repository. If you find any bugs or have suggestions, welcome to raise issues or submit pull requests (PR) 💖.

## Getting Started 🏁
### 1. Clone the code and prepare the environment 🛠️

```bash
git clone https://github.com/liuajian/DGPDL-FAS
cd DGPDL-FAS

# create env using conda
conda create -n dgpdl python=3.10
conda activate dgpdl
```

### 2. Install dependency packages 📦
> This code is built on top of the awesome toolbox [Dassl.pytorch](https://github.com/KaiyangZhou/Dassl.pytorch) so you need to install the `dassl` environment first. Simply follow the instructions described [here](https://github.com/KaiyangZhou/Dassl.pytorch#installation) to install `dassl` as well as PyTorch. After that, run `pip install -r requirements.txt` under `CASIA-FAS-Benchmark/` to install a few more packages required by [CLIP](https://github.com/openai/CLIP) (this should be done when `dassl` is activated). Then, you are ready to go.

> Follow [DATASETS.md](DATASETS.md) to install the datasets. Place the dataset folder `CASIA-FAS-Dataset` outside this repo to avoid consuming the processing efficiency of the code editor.

### 3. Parameter Introduction 🎨, Training 💪 and Inference 🚀
> All training and testing scripts in `./scripts` folder, which are executed using the `bash` method. General parameter settings:
```bash
GPU_IDS='0'                          # Specify the GPU card, usually one is sufficient
DATA=CASIA_FasData                   # The path of CASIA-FAS-Dataset
OUTPUT=xxx                           # The path of results
CFG=vit_b1_l8_n2                     # the type of backbone
```

> We provide benchmark models including: [CLIP-V](https://github.com/openai/CLIP), [CLIP](https://github.com/openai/CLIP), [CoOp](https://github.com/KaiyangZhou/CoOp), where CLIP-V means removing the text branch from the CLIP and replacing it with a fully connected layer based classifier. 🔥 Continuous updates!
```bash
TRAINER=CLIP/CoOp    
VERSION=V/VL                         
```

> We provide train/test scripts for cross-dataset experiments corresponding to the consensus protocols, including (1) ICMO benchmark: ReplayAttack(I), CASIA_FASD(C), MSU_MFSD(M), OULU_NPU(O); (2) SCW benchmark: CASIA_SURF(S), CASIA_CeFA(C), IDIAP_WMCA(W). [!Note] Only use RGB samples; (3) 3DHISUK2 benchmark: 3DMask(3D), CASIA_HiFiMask(HI), CASIA_SuHiFiMask(SU), HKBUv2. 🔥 Continuous updates!
```bash
bash scripts/start_dg_dgpdl.sh
```

## Citation 💖
If you find the repo useful for your research, welcome to 🌟 this repo and cite our work using the following BibTeX:
```bash
Our paper is currently under review and has not been made public yet
```
## Contact 📧
Name: [**Ajian Liu**](https://liuajian.github.io/); Email: **ajian.liu@ia.ac.cn**

