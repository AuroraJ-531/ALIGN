step teacher_jobs "$base" -Bu "$d/features.py" jobs
step teacher bash "$d/gpu.sh" 18000 "$qwen" -Bu "$d/gpu_qwen.py" teacher
step vectors_test bash "$d/gpu.sh" 17000 "$qwen" -Bu "$d/features.py" test
step legacy_tfidf "$base" -Bu "$d/legacy.py" TFIDF
step legacy_codebert bash "$d/gpu.sh" 6144 "$base" -Bu "$d/legacy.py" CodeBERT
step legacy_codet5 bash "$d/gpu.sh" 6144 "$base" -Bu "$d/legacy.py" CodeT5plus
step align_t1 bash "$d/gpu.sh" 6144 "$base" -Bu "$d/legacy.py" ALIGN
step qwen_lr "$base" -Bu "$d/heads.py" linear
if [[ ! -f "$d/graph_fit.done" ]]; then
    bash "$d/train_queue.sh"
fi
step graph_predict bash "$d/gpu.sh" 6144 "$base" -Bu "$d/heads.py" predict
step test_lock "$base" -Bu "$d/finalize.py" lock
step test_scoring "$base" -Bu "$d/finalize.py" score
