export CUDA_VISIBLE_DEVICES="4,5,6,7" 

python -m flashrag.retriever.index_builder \
    --retrieval_method e5 \
    --model_path intfloat/e5-base-v2 \
    --corpus_path /root/.cache/modelscope/hub/datasets/yatzteng/AutoCOA_wikicorpus21_256w/wiki21_256w.jsonl \
    --save_dir ../retrieval_corpus \
    --use_fp16 \
    --max_length 512 \
    --batch_size 1024 \
    --pooling_method mean \
    --faiss_type Flat \
    --faiss_gpu \
    --save_embedding
