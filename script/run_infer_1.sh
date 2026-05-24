#!/bin/bash

# ==============================================================================
# vLLM Batch Inference Startup Script (48 Combinations)
# ==============================================================================

# 1. 基础路径配置 (请根据实际情况确认)
MODEL_BASE_DIR="/userhome/huggingface"
DATA_BASE_DIR="/code/rerank_data"
OUTPUT_DIR="../evaluation_results"

# 创建一个专门的输出目录来存放 48 个结果文件，避免当前目录太乱
mkdir -p "$OUTPUT_DIR"

# 2. 定义遍历的参数组
MODELS=("Qwen2.5-3B-Instruct" "Qwen2.5-7B-Instruct" "Qwen2.5-14B-Instruct" "Qwen2.5-32B-Instruct")
DATASETS=("LogicalDeduction" "FOLIO" "ProofWriter")
PROMPT_TYPES=("prompt_ablation_mixed_irrelevant" "prompt_ablation_reverse_topo" "prompt_ablation_wo_topo")

# 3. 硬件环境配置
TP_SIZE=4
export CUDA_VISIBLE_DEVICES=4,5,6,7

# export VLLM_WORKER_MULTIPROCESS_METHOD=spawn
# export NCCL_TIMEOUT=1200

echo "=================================================="
echo "Starting vLLM batch inference pipeline..."
echo "Results will be saved in: $OUTPUT_DIR"
echo "=================================================="

# 4. 三层嵌套循环依次执行
for MODEL in "${MODELS[@]}"; do
    MODEL_PATH="${MODEL_BASE_DIR}/${MODEL}"
    
    # 检查模型路径是否存在，不存在则跳过当前模型
    if [ ! -d "$MODEL_PATH" ]; then
        echo "⚠️ Warning: Model path $MODEL_PATH does not exist. Skipping..."
        continue
    fi

    for DATASET in "${DATASETS[@]}"; do
        for PROMPT_TYPE in "${PROMPT_TYPES[@]}"; do
            
            INPUT_JSON="${DATA_BASE_DIR}/${DATASET}/${PROMPT_TYPE}.json"
            # 动态生成输出文件名，例如：Qwen2.5-14B-Instruct_FOLIO_prompt_query_query.json
            OUTPUT_FILE="${OUTPUT_DIR}/${MODEL}_${DATASET}_${PROMPT_TYPE}.json"

            # 检查输入数据文件是否存在
            if [ ! -f "$INPUT_JSON" ]; then
                echo "⚠️ Warning: Input file $INPUT_JSON does not exist. Skipping..."
                continue
            fi

            # 如果输出文件已经存在，可以直接跳过（断点续传功能）。如果你每次都要重跑，把这几行注释掉即可。
#             if [ -f "$OUTPUT_FILE" ]; then
#                 echo "⏭️ Skipping existing run: $OUTPUT_FILE"
#                 continue
#             fi

            echo "--------------------------------------------------"
            echo "🚀 Running -> Model: $MODEL | Dataset: $DATASET | Prompt: $PROMPT_TYPE"
            echo "Input:  $INPUT_JSON"
            echo "Output: $OUTPUT_FILE"
            echo "--------------------------------------------------"

            # 执行 Python 脚本
            python ../inference.py \
                --model_path "$MODEL_PATH" \
                --input_json "$INPUT_JSON" \
                --tp_size "$TP_SIZE" \
                --output_file "$OUTPUT_FILE"

            # 检查本次运行状态
            if [ $? -eq 0 ]; then
                echo "✅ Run successful!"
            else
                echo "❌ Error: Inference script failed for $MODEL - $DATASET - $PROMPT_TYPE"
                # 如果希望遇到一个错误就全面停止脚本，取消下面这一行的注释：
                # exit 1
            fi
            
        done
    done
done

echo "=================================================="
echo "🎉 All batch inferences completed!"
echo "=================================================="