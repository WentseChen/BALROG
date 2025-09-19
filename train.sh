#!/bin/bash

model_name=$1

# Define arrays for max_cot_history and max_text_history values
max_cot_history_values=(1 2 4 8)

# Outer loop for max_cot_history
for m_len in "${max_cot_history_values[@]}"
do
    for tasks_name in "BabyAI-MixedTrainLocal-v0/goto" "BabyAI-MixedTrainLocal-v0/pickup" "BabyAI-MixedTrainLocal-v0/open" "BabyAI-MixedTrainLocal-v0/pick_up_seq_go_to"
    do
        max_text_history=$m_len
        max_cot_history=$m_len
        # Run the Python script with the current configuration
        python eval.py \
            agent.type=cot \
            agent.max_image_history=0 \
            agent.max_cot_history=$max_cot_history \
            agent.max_text_history=$max_text_history \
            eval.num_workers=32 \
            client.client_name=vllm \
            client.model_id=$model_name \
            client.base_url=http://0.0.0.0:8080/v1 \
            tasks.babyai_tasks=["$tasks_name"] 
    done
done
