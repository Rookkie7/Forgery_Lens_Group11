# Forgery Lens - Group 11

Forgery Lens is an image forgery detection and localization system developed for the ISY5004 group project. The system integrates four complementary methods behind one web interface:

- DINO-CNN for supervised forgery classification and mask localization.
- FakeShield for multimodal explanation and localization.
- RIGID as a training-free classification baseline.
- WaRPAD as a wavelet/patch perturbation based classification baseline.

The repository contains the full web system, model wrappers, and method-specific research code used by Group 11.

## Team

| Member | Student ID | Main Contribution |
| --- | --- | --- |
| Huo Yiming | A0328696J | Overall system integration, model implementation and training, inference pipeline design, deployment coordination, and final demo preparation. |
| Li Jiajun | A0326795M | Backend service implementation, API integration, data processing support, model literature research, and system testing. |
| Su Yuxuan | A0329926N | Technical research, dataset organization, preprocessing support, experimental documentation, and report material preparation. |
| Wang Yixi | A0328469M | Frontend interface development, interaction design, result visualization, batch result page, and presentation-ready UI polishing. |
| Fang Zhimou | A0285965H | Benchmark evaluation, metric collection, method comparison, experiment analysis, and evaluation table preparation. |

## Repository Layout

```text
Forgery_Lens_Group11/
├── DCIC/                 # Main web system: frontend, backend, inference service
│   ├── frontend/          # React + Vite UI
│   ├── backend/           # Local FastAPI backend and async queues
│   └── inference/         # GPU inference API and model wrappers
├── Dino-CNN/              # DINO-CNN training, evaluation, and v3 pipeline code
├── Fakeshield/            # FakeShield DTE-FDM and MFLM source code
├── Detection/             # RIGID/WaRPAD baseline notes
├── testimage/             # Small demo images for quick UI/API testing
└── README.md
```

Large model weights, datasets, generated masks, result folders, and local environments are intentionally excluded from this repository. Put them on the target machine and configure paths with environment variables.

## Main Features

- Single-image forgery detection.
- Batch folder inference with optional recursive scanning.
- Optional output directory for batch JSON, explanations, masks, and overlays.
- Four model choices in one frontend: `dino_cnn`, `fakeshield`, `rigid`, `warpad`.
- DINO-CNN template explanation and optional Qwen2-VL report mode.
- Mask and overlay visualization for localization-capable models.
- Unified result schema across heterogeneous model environments.

## Demo Images

The `testimage/` folder contains three small images that can be used for quick smoke tests, frontend demonstrations, and API checks. These files are intentionally small and are safe to keep in Git.

Example single-image request using one demo image:

```bash
curl -X POST \
  -F "model=dino_cnn" \
  -F "explain_mode=template" \
  -F "file=@testimage/0d620e6cf2b0417fbf4edd0dee0ec549.jpg" \
  http://127.0.0.1:8000/api/submit
```

Example batch request using the whole demo folder:

```bash
curl -X POST \
  -F "model=dino_cnn" \
  -F "folder_path=/path/to/Forgery_Lens_Group11/testimage" \
  -F "save_dir=/path/to/Forgery_Lens_Group11/batch_results" \
  -F "recursive=false" \
  -F "explain_mode=template" \
  http://127.0.0.1:8000/api/batch/submit
```

## System Architecture

```text
React frontend
    ↓
Local FastAPI backend
    ↓
Remote/local GPU inference services
    ├── DINO-CNN / RIGID / WaRPAD service
    └── FakeShield service
```

The backend hides the model environment differences. The frontend only talks to the backend API.

## Environment Setup

### 1. DINO-CNN / RIGID / WaRPAD Inference Service

Run this on the GPU machine with the environment that can run DINO-CNN, RIGID, and WaRPAD.

```bash
conda activate warpad
cd /root/autodl-tmp/DCIC/inference

export DINO_HF_MODEL=/root/autodl-tmp/hf_models/models--facebook--dinov2-large/snapshots/<snapshot-id>
export TIMM_DINOV2_WEIGHTS=/root/autodl-tmp/hf_models/timm-vit-large-dinov2/model.safetensors
export DINO_CNN_WEIGHTS=/root/autodl-tmp/DINO_CNN/v3/model_seg_fpn_v1.pt
export QWEN_VL_MODEL_DIR=/root/autodl-tmp/hf_models/Qwen2-VL-7B-Instruct

uvicorn main:app --host 0.0.0.0 --port 8081
```

Quick health check:

```bash
curl http://127.0.0.1:8081/health
```

### 2. FakeShield Inference Service

Run this on the GPU machine with the FakeShield environment.

```bash
conda activate fakeshield
cd /root/autodl-tmp/DCIC/inference

export FAKESHIELD_SCRIPT_DIR=/root/autodl-tmp/FakeShield
export FAKESHIELD_WEIGHT_DIR=/root/autodl-tmp/FakeShield/weight/fakeshield-v1-22b
export DTE_PYTHON=/root/autodl-tmp/envs/fakeshield_dte/bin/python
export MFLM_PYTHON=/root/autodl-tmp/envs/fakeshield_mflm/bin/python

uvicorn main:app --host 0.0.0.0 --port 8082
```

Quick health check:

```bash
curl http://127.0.0.1:8082/health
```

### 3. Optional SSH Tunnels for Local Frontend/Backend

If the inference services run on AutoDL or another remote GPU server, map them to local ports:

```bash
ssh -N -L 18081:localhost:8081 -L 18082:localhost:8082 -p <ssh-port> root@<server-host>
```

Then use `http://localhost:18081` and `http://localhost:18082` in the local backend configuration.

### 4. Local Backend

```powershell
conda activate dcic-backend
cd DCIC/backend

$env:INFERENCE_URL="http://localhost:18081"
$env:FAKESHIELD_INFERENCE_URL="http://localhost:18082"
$env:TASK_TIMEOUT="300"

pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

If all inference services are running locally without SSH tunnels, use:

```powershell
$env:INFERENCE_URL="http://localhost:8081"
$env:FAKESHIELD_INFERENCE_URL="http://localhost:8082"
```

### 5. Frontend

```bash
cd DCIC/frontend
npm install
npm run dev
```

Open:

```text
http://localhost:5173
```

## API Examples

### Single Image

```bash
curl -X POST \
  -F "model=dino_cnn" \
  -F "explain_mode=template" \
  -F "file=@/path/to/image.jpg" \
  http://127.0.0.1:8000/api/submit
```

Poll the returned task:

```bash
curl http://127.0.0.1:8000/api/status/<task_id>
```

For DINO-CNN with the Qwen2-VL explanation mode:

```bash
curl -X POST \
  -F "model=dino_cnn" \
  -F "explain_mode=llm" \
  -F "file=@/path/to/image.jpg" \
  http://127.0.0.1:8000/api/submit
```

### Batch Folder

```bash
curl -X POST \
  -F "model=dino_cnn" \
  -F "folder_path=/path/to/images" \
  -F "save_dir=/path/to/save/results" \
  -F "recursive=false" \
  -F "explain_mode=template" \
  http://127.0.0.1:8000/api/batch/submit
```

Poll the returned batch:

```bash
curl http://127.0.0.1:8000/api/batch/status/<batch_id>
```

## Notes on Weights

This GitHub repository does not include model weights because they are too large for normal Git tracking. Required weights should be placed on the deployment machine and referenced with environment variables:

- `DINO_CNN_WEIGHTS`
- `DINO_HF_MODEL`
- `TIMM_DINOV2_WEIGHTS`
- `QWEN_VL_MODEL_DIR`
- `FAKESHIELD_SCRIPT_DIR`
- `FAKESHIELD_WEIGHT_DIR`
- `DTE_PYTHON`
- `MFLM_PYTHON`

## License

This repository is prepared for the ISY5004 Group 11 course project. Third-party method folders may contain their own original licenses and citation requirements.
