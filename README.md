# Multi-Modal Generative AI Studio (CPU-only, Streamlit)

## Quick Start (Ubuntu 20.04, Python 3.8)

```bash
sudo apt update
sudo apt install -y python3-venv ffmpeg espeak-ng

cd multimodal_studio
python3 -m venv .multimodal_venv
source .multimodal_venv/bin/activate

pip install --upgrade pip setuptools wheel
pip install --no-cache-dir -r requirements.txt

# (optional) redirect HF/Torch caches into project to save home disk
echo 'export HF_HOME=$PWD/models/hf_cache' >> ~/.bashrc
echo 'export TORCH_HOME=$PWD/models/torch_cache' >> ~/.bashrc
source ~/.bashrc

cp .env.example .env
