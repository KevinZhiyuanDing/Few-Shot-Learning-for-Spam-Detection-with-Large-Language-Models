uv run -m examples.bayes_inverse \
  --method full_finetune \
  --max_seq_len 256 \
  --batch_size 4 \
  --num_iterations 300 \
  --learning_rate 5e-6 \
  --weight_decay 0.001 \
  --checkpoint_dir examples/ckpts