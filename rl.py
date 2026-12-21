from datasets import Dataset
from trl import GRPOConfig, GRPOTrainer
import random
import numpy as np
import torch
from data import D3Dataset, SidDataset, RLTitle2SidDataset, RLSeqTitle2SidDataset, RLSid2TitleDataset, RLSidhis2TitleDataset
from torch.utils.data import ConcatDataset
from transformers import AutoModelForCausalLM, AutoTokenizer
import os
from minionerec_trainer import ReReTrainer
from sasrec import SASRec
from fire import Fire
import pickle
import math
import json
from sklearn.metrics import ndcg_score

os.environ['WANDB_MODE'] = 'disabled'

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)  # if you are using multi-GPU.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def ranking_rewards(num_generations, prompt2history=None, history2target=None):
    discounts = [1. / math.log2(i + 2) for i in range(num_generations)]
    normalizer = sum(discounts)
    penalties = [-value / normalizer for value in discounts]

    def targets(prompts, gold_sid):
        # Repeated histories need not have the same next item. Prefer the row's label.
        if gold_sid is not None:
            return gold_sid
        return [history2target[prompt2history[prompt]] for prompt in prompts]

    def rule_reward(prompts, completions, gold_sid=None):
        labels = targets(prompts, gold_sid)
        return [float(text.strip('\n" ') == labels[i].strip('\n" ')) for i, text in enumerate(completions)]

    def ndcg_rule_reward(prompts, completions, gold_sid=None):
        labels = targets(prompts, gold_sid)
        if len(completions) % num_generations:
            raise ValueError("Incomplete GRPO group")
        rewards = []
        for start in range(0, len(completions), num_generations):
            hits = [completions[i].strip('\n"') == labels[i].strip('\n"')
                    for i in range(start, start + num_generations)]
            if any(hits):
                rewards.extend(0. if hit else penalties[i] for i, hit in enumerate(hits))
            else:
                rewards.extend([0.] * num_generations)
        return rewards

    return rule_reward, ndcg_rule_reward


def train(
    # model/data params
    model_path: str = "",
    seed: int = 42,
    train_file: str = "",
    eval_file: str = "",
    info_file: str = "",
    category: str = "",
    
    # wandb params
    wandb_project: str = "",
    wandb_run_name: str = "",
    
    # training hyperparams
    output_dir: str = "",
    train_batch_size: int = 32,
    eval_batch_size: int = 32,
    gradient_accumulation_steps: int = 1,
    temperature: float = 1.0,
    add_gt: bool = False,
    eval_step: float = 0.199,
    num_generations: int = 16,
    num_train_epochs: int = 1,
    learning_rate: float = 1e-6,
    beta: float = 0.04,
    beam_search: bool = False,
    test_during_training: bool = True,
    dynamic_sampling: bool = False,
    mask_all_zero: bool = False,
    sync_ref_model: bool = False,
    test_beam: int = 20,
    reward_type: str = "rule",
    sample_train: bool = False,
    ada_path: str = "",
    cf_path: str = "",
    sid_index_path: str = "",
    item_meta_path: str = "",
    dapo: bool = False,
    gspo: bool = False,
    sample: int = -1,
    eval_sample: int = -1,
    max_steps: int = -1,
    gradient_checkpointing: bool = False,
    max_completion_length: int = 128,
    optim: str = "paged_adamw_32bit",
    use_cpu: bool = False,
    resume_from_checkpoint: str = None,
    save_total_limit: int = 20,
    save_step: float = 0.1,
    dense_reward_mode: str = "",
    dense_embedding_path: str = "",
    dense_item_order_path: str = "",
    dense_reward_weight: float = 0.2,
    dense_prefix_weight: float = 0.5,
    save_reference_model: bool = False,
    save_strategy: str = "steps",
    sid_anchor_weight: float = 0.0,
    sid_anchor_tail_balance: bool = False,
    title_only_alignment: bool = False,
    save_final_only: bool = False,
    report_to: str = "wandb",
):
    torch.backends.cuda.enable_flash_sdp(False)  
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    set_seed(seed)
    
    category_dict = {"Industrial_and_Scientific": "industrial and scientific items", "Office_Products": "office products", "Toys_and_Games": "toys and games", "Sports": "sports and outdoors", "Books": "books"}
    print(category)
    
    
    with open(info_file, 'r') as f:
        info = f.readlines()
        # Extract semantic_id (first column) from the format: semantic_id \t item_title \t item_id
        item_name = [_.split('\t')[0].strip() for _ in info]
        item2id = {name: i for i, name in enumerate(item_name)}

    train_datasets = []
    # train_data = D3Dataset(train_file, category=category_dict[category], sample=sample)
    # train_datasets.append(train_data)
    train_data1 = SidDataset(train_file, category=category_dict[category], sample=sample)
    train_datasets.append(train_data1)
    train_data2 = RLTitle2SidDataset(item_file=item_meta_path, index_file=sid_index_path, category=category_dict[category],
                                    sample=sample, include_description=not title_only_alignment)
    train_datasets.append(train_data2)
    if not title_only_alignment:
        train_data3 = RLSeqTitle2SidDataset(train_file, category=category_dict[category], sample=sample if sample > 0 else 10000)
        train_datasets.append(train_data3)
    # train_data4 = RLSid2TitleDataset(item_file=item_meta_path, index_file=sid_index_path, category=category_dict[category], sample=sample)
    # train_datasets.append(train_data4)
    # train_data5 = RLSidhis2TitleDataset(train_file, item_file=item_meta_path, index_file=sid_index_path, category=category_dict[category], sample=sample)
    # train_datasets.append(train_data5)
    # train_data6 = RLTitle2Sid_1LayerDataset(item_file=item_meta_path, index_file=sid_index_path, category=category_dict[category], sample=sample)
    # train_datasets.append(train_data6)
    # train_data7 = RLTitle2Sid_2LayerDataset(item_file=item_meta_path, index_file=sid_index_path, category=category_dict[category], sample=sample)
    # train_datasets.append(train_data7)
    train_data = ConcatDataset(train_datasets)
    # eval_data = D3Dataset(eval_file, category=category_dict[category], sample=sample)
    eval_data = SidDataset(eval_file, category=category_dict[category], sample=eval_sample)

    train_dataset = Dataset.from_dict({k : [elm[k] for elm in train_data] for k in train_data[0].keys()})
    train_dataset = train_dataset.shuffle(seed=seed) 
    if sample_train and "sft" in model_path:
        train_dataset = train_dataset.select(range(int(0.2 * len(train_dataset)), len(train_dataset)))
    eval_dataset = Dataset.from_dict({k : [elm[k] for elm in eval_data] for k in eval_data[0].keys()})
    eval_dataset = eval_dataset.shuffle(seed=seed)
    if title_only_alignment:
        if reward_type not in ("rule", "ranking") or dense_reward_mode or sid_anchor_weight:
            raise ValueError("Title-only alignment supports rule or ranking rewards")
        train_dataset = train_dataset.add_column("gold_sid", list(train_dataset["completion"]))
        eval_dataset = eval_dataset.add_column("gold_sid", list(eval_dataset["completion"]))
    

    # prompt2history = {**train_data.prompt2history, **eval_data.prompt2history}
    # history2target = {**train_data.history2target, **eval_data.history2target}

    prompt2history = {}
    history2target = {}
    
    # Collect prompt2history and history2target from all train datasets
    for dataset in train_datasets:
        if hasattr(dataset, 'prompt2history'):
            prompt2history.update(dataset.prompt2history)
        if hasattr(dataset, 'history2target'):
            history2target.update(dataset.history2target)
    
    # Add eval_data mappings
    if hasattr(eval_data, 'prompt2history'):
        prompt2history.update(eval_data.prompt2history)
    if hasattr(eval_data, 'history2target'):
        history2target.update(eval_data.history2target)

    print("train_dataset: ", train_dataset)
    print("eval_dataset: ", eval_dataset)

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    
    len_seq = 10
    item_num = len(item_name)
    print(f"item_num: {item_num}")

    if reward_type == "sasrec":
        device = "cuda" if torch.cuda.is_available() and not use_cpu else "cpu"
        model = SASRec(32, item_num, len_seq, 0.3, device)
        model.to(device)
        model.load_state_dict(torch.load(cf_path))
        model.eval()
    if reward_type == "semantic":
        with open(ada_path, "rb") as f:
            item_ada_embd = pickle.load(f)
        device = "cuda" if torch.cuda.is_available() and not use_cpu else "cpu"
        item_ada_embd = torch.tensor(item_ada_embd).to(device)

    print("Load item_ada_embd successfully.")

    rule_reward, ndcg_rule_reward = ranking_rewards(num_generations, prompt2history, history2target)

    def semantic_reward(prompts, completions):
        history = [prompt2history[prompt] for prompt in prompts]
        targets = [history2target[elm] for elm in history]
        target_ids = [item2id[elm.strip("\"\n")] for elm in targets]
        completions = [elm.strip("\"\n") for elm in completions]
        for i, completion in enumerate(completions):
            if completion not in item2id:
                print("==============================")
                print(prompts[i])
                print(f"Invalid item: {completion}")
                print("==============================")
        completion_ids = [item2id[elm] for elm in completions]
        rewards =  torch.cosine_similarity(item_ada_embd[target_ids], item_ada_embd[completion_ids], dim=-1)
        print(rewards)
        return rewards

    def cf_reward(prompts, completions):
        history = [prompt2history[prompt] for prompt in prompts]
        history_list = [elm.split("::") for elm in history]
        pred_ids = []
        for i, elm in enumerate(completions):
            elm = elm.strip("\n\"")
            if elm not in item_name:
                # print("========Invalid Item========")
                # print(f"Invalid item: {elm}")
                # print(f"Prompt: {prompts[i]}")
                # print("============================")
                pred_ids.append(random.randint(0, item_num-1))
            else:
                pred_ids.append(item2id[elm])
        
        len_lis = []
        history_ids = []
        for his in history_list:
            his = [item2id[elm] for elm in his]
            len_lis.append(len(his))
            if len(his) < len_seq: 
                his = his + [item_num] * (len_seq - len(his))
            history_ids.append(his)
        
        seq = torch.LongTensor(history_ids).to(device)
        pred = torch.LongTensor(pred_ids).to(device)    
        
        with torch.no_grad():
            predictions = model.forward_eval(seq, torch.tensor(np.array(len_lis)).to(device))
            scores = torch.gather(predictions, 1,  pred.view(-1, 1)).view(-1)
        return scores
    


    if reward_type == "rule":
        reward_fun = rule_reward
    elif reward_type == "ranking":
        reward_fun = [rule_reward, ndcg_rule_reward]
    elif reward_type == "ranking_only":
        reward_fun = ndcg_rule_reward
    elif reward_type == "semantic":
        reward_fun = semantic_reward
    elif reward_type == "sasrec":
        reward_fun = cf_reward
    else:
        raise ValueError(f"Unknown reward type: {reward_type}")

    dense_reward = None
    if dense_reward_mode:
        if reward_type != "ranking":
            raise ValueError("Hard-group shaping expects the original ranking reward")
        from reproduction.hard_group_reward import HardGroupReward
        dense_reward = HardGroupReward.from_files(
            sid_index_path, dense_embedding_path, dense_item_order_path,
            prompt2history=prompt2history, history2target=history2target,
            group_size=num_generations, mode=dense_reward_mode,
            weight=dense_reward_weight, prefix_weight=dense_prefix_weight)
        reward_fun.append(dense_reward)
    
    os.environ['WANDB_PROJECT'] = wandb_project
    os.environ["WANDB_MODE"] = "offline"

    training_args = GRPOConfig(output_dir=output_dir,
                                seed=seed,
                                data_seed=seed,
                                save_steps=save_step,
                                save_total_limit=save_total_limit,
                                eval_strategy="steps",
                                max_completion_length=max_completion_length,
                                model_init_kwargs={"torch_dtype": torch.bfloat16},
                                gradient_checkpointing=gradient_checkpointing,
                                gradient_checkpointing_kwargs={"use_reentrant": False} if gradient_checkpointing else None,
                                max_steps=max_steps,
                                use_cpu=use_cpu,
                                num_generations=num_generations,
                                temperature=temperature,
                                sync_ref_model=sync_ref_model,
                                per_device_eval_batch_size=eval_batch_size,
                                per_device_train_batch_size=train_batch_size,
                                gradient_accumulation_steps=gradient_accumulation_steps,  
                                eval_steps=eval_step, 
                                logging_steps=1, 
                                disable_tqdm=bool(os.environ.get("MINIONEREC_STAGE_DIR")),
                                learning_rate=learning_rate,
                                beta=beta,
                                warmup_ratio=0.03,
                                max_grad_norm= 0.3,
                                num_train_epochs=num_train_epochs,
                                bf16=True,
                                optim=optim,
                                lr_scheduler_type="cosine", 
                                save_strategy=save_strategy,
                                report_to=report_to,
                                run_name=wandb_run_name,
                            )
    if title_only_alignment:
        training_args.remove_unused_columns = False
    trainer_class = ReReTrainer
    trainer_extra = {}
    if sid_anchor_weight > 0:
        from reproduction.sid_anchor import AnchoredReReTrainer, balanced_weights, target_counts
        trainer_class = AnchoredReReTrainer
        weights = balanced_weights(target_counts(train_file), set(item_name)) if sid_anchor_tail_balance else None
        trainer_extra = dict(anchor_weight=sid_anchor_weight, anchor_sid_weights=weights)
    elif sid_anchor_tail_balance:
        raise ValueError("Long-tail balancing requires a positive SID anchor coefficient")
    trainer = trainer_class(
        model=model_path,
        base_model=model_path,
        dapo=dapo,
        gspo=gspo,
        add_gt=add_gt,
        dynamic_sampling=dynamic_sampling,
        beam_search=beam_search,
        test_during_training=test_during_training,
        test_beam=test_beam,
        info_file=info_file,
        prompt2history=prompt2history,
        history2target=history2target,
        reward_funcs=reward_fun,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        args=training_args,
        **trainer_extra,
    )

    if dense_reward is not None:
        from reproduction.hard_group_reward import DenseRewardCallback
        trainer.add_callback(DenseRewardCallback(dense_reward))
    if save_reference_model:
        from reproduction.hard_group_reward import ReferenceCheckpointCallback
        reference_callback = ReferenceCheckpointCallback(trainer)
        reference_callback.restore(resume_from_checkpoint)
        trainer.add_callback(reference_callback)

    from reproduction.hooks import attach
    attach(trainer)
    trainer.train(resume_from_checkpoint=resume_from_checkpoint)

    if not save_final_only:
        trainer.save_model(output_dir)

    output_dir = os.path.join(output_dir, "final_checkpoint")
    trainer.model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    
if __name__ == "__main__":
    Fire(train)
