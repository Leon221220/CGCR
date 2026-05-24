# Context-Guided Context Reranking for Logical Reasoning

Official code release for our EMNLP submission on context reranking for logical reasoning benchmarks.

## Repository Structure

```
.
├── inference.py          # vLLM batch inference with chat template
├── script/
│   ├── run_infer_1.sh  # Ablation experiments (Qwen2.5 family)
│   └── run_infer_2.sh  # Main experiments (e.g., Gemma)
└── rerank_data/        # Preprocessed prompts for evaluation
    ├── FOLIO/
    ├── ProofWriter/
    └── LogicalDeduction/
```

Each JSON file under `rerank_data/<dataset>/` contains dev samples with an `echo_prompt` field ready for model inference.

## Setup

```bash
pip install -r requirements.txt
```

Requires a CUDA-capable machine with vLLM installed. Adjust `MODEL_BASE_DIR`, `DATA_BASE_DIR`, and `CUDA_VISIBLE_DEVICES` in the shell scripts before running.

## Inference

Single run:

```bash
python inference.py \
  --model_path /path/to/model \
  --input_json rerank_data/FOLIO/prompt_query.json \
  --tp_size 4 \
  --output_file results.json
```

Batch runs:

```bash
cd script
bash run_infer_1.sh   # ablations
bash run_infer_2.sh   # main comparison
```

## Data Formats

Input JSON is a list of objects with at least:

- `id`: sample identifier
- `echo_prompt`: full prompt text sent to the model
- `answer`: ground-truth option letter

The script extracts the predicted option from model output and reports accuracy.

## Citation

If you use this code, please cite our EMNLP paper (bibtex to be added upon acceptance).
