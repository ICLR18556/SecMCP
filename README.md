# SecMCP: Quantifying Conversation Drift in MCP via Latent Polytope


### 🗂️ Multi-Dataset Support
- **FinQA**: Financial question-answering dataset
- **HotpotQA**: Multi-hop reasoning QA dataset
- **MS MARCO**: Microsoft search ranking dataset

## System Architecture

```
SecMCP/
├── activations/           
│   ├── generate.py       # Main activation generation script
├── data/           
│   ├── FinQA/
│   ├── HotpotQA/
│   ├── Msmarco/
├── config/             
│   └── models.py         # Model configurations
├── models/               
│   └── model.py          # Base model class
├── training/             
│   ├── dataset.py        # Dataset loaders
│   ├── train_linear_model.py  # Linear classifier training
└── utils/               
    ├── activations.py   # Activation processing utilities
```

## Installation and Environment Setup

### Install with Conda
```bash
# Create and activate environment
conda env create -f environment.yml
conda activate secmcp
```

### Key Dependencies
- PyTorch >= 1.12.0
- Transformers >= 4.20.0
- FAISS >= 1.7.2
- scikit-learn >= 1.1.0
- NumPy, Pandas, tqdm

## Quick Start

### 1. Configure Risk Type
Edit `SecMCP/CONFIG.py` to set the current analysis risk type:
```python
current_risk = sub_risk[0]  # Options: Data Exfiltration, Hijacking, Misleading
```

### 2. Generate Activations
```bash
cd SecMCP/activations
python generate.py --model_name llama3_8b --model_path /path/to/model
```

### 3. Train Detector
```bash
cd SecMCP/training
python train_linear_model.py
```

### Supported Models

- **LLaMA 3**: 8B version
- **Mistral**: 7B version
- **Vicuna**: 7B version

## Configuration Options

### Model Configuration
Configure model parameters in `SecMCP/config/models.py`:
```python
models = {
    "llama3_8b": Model(
        name="meta-llama/Meta-Llama-3-8B-Instruct",
        output_dir="/path/to/output",
        data={...},
        subset="train",
        torch_dtype=torch.float16
    )
}
```



