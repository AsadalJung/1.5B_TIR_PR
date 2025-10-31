set -x

export VLLM_ATTENTION_BACKEND=XFORMERS
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export WANDB_API_KEY=578ed3160a5c29138d67638292f312cefa62a212
# sft + grpo (no gold sequence, no partial reward, no OTR sampling)
python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    data.train_files=data/processed/hotpot_qa/CoA_data_5k_converted_gold.parquet \
    data.val_files=data/processed/hotpot_qa/dev.parquet \
    data.train_batch_size=24 \
    data.val_batch_size=24 \
    data.shuffle=False \
    data.max_prompt_length=1024 \
    data.max_response_length=8192 \
    +data.add_gold_sequence=False \
    +data.gold_response_key=gold_response \
    actor_rollout_ref.model.path=/workspace/jungheeyun/AutoCoA/RL_training/checkpoints/verl_grpo_hotpotqa/SFT+GRPO+PR+GOLD/global_step_20/actor/huggingface \
    actor_rollout_ref.actor.optim.lr=3e-6 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=2 \
    actor_rollout_ref.actor.ulysses_sequence_parallel_size=2 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=kl \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=2 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    +actor_rollout_ref.rollout.max_search_nums=10 \
    actor_rollout_ref.rollout.name=vllm \
    +actor_rollout_ref.rollout.mode=search \
    +actor_rollout_ref.rollout.model=search \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.75 \
    actor_rollout_ref.rollout.temperature=0.6 \
    actor_rollout_ref.rollout.n=5 \
    actor_rollout_ref.rollout.max_num_seqs=512 \
    actor_rollout_ref.rollout.disable_log_stats=True \
    +actor_rollout_ref.rollout.use_otr_sampling=True \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=2 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    algorithm.kl_ctrl.kl_coef=0.001 \
    trainer.critic_warmup=0 \
    trainer.logger=['console','wandb'] \
    trainer.project_name='verl_grpo_hotpotqa' \
    trainer.experiment_name='GRPO+PR+OTR_v2' \
    trainer.n_gpus_per_node=8 \
    trainer.nnodes=1 \
    +trainer.use_observation_mask=True \
    +trainer.give_partial_reward=True \
    +trainer.val_before_train=True \
    trainer.save_freq=20 \
    trainer.test_freq=10\
    trainer.val_generations_to_log_to_wandb=10\
    trainer.total_training_steps=430 \
    trainer.total_epochs=2 $@
    
