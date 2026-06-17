import json
import torch
import time
from datasets import load_dataset
from datetime import datetime
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    BitsAndBytesConfig,
    EarlyStoppingCallback,  # <-- 新增
    TrainerCallback
)
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
)
from trl import SFTTrainer

# =====================================================
# 1. 基础配置
# =====================================================
MODEL_NAME = "./models/Qwen/Qwen3-8B"
DATA_PATH = "dataset/training_dataset/dataset.json"
OUTPUT_DIR = "output-Qwen3-8B"
ADAPTER_DIR = "Adapter_Qwen3-8B"
LOGS_DIR = "logs_Qwen3-8B"
MAX_LEN = 2048

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# =====================================================
# 2. 4bit 量化
# =====================================================
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,  # 开启4bit量化加载模型
    bnb_4bit_quant_type="nf4",  # 指定量化算法：NF4
    bnb_4bit_compute_dtype=torch.bfloat16,  # 计算时使用 bfloat16
    bnb_4bit_use_double_quant=True,  # 开启双重量化:对量化参数再量化一遍
)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    quantization_config=bnb_config,
    device_map="auto",  # 自动分配设备
    trust_remote_code=True,  # 允许加载模型自定义代码:Qwen必须开这个，否则可能报错
    torch_dtype=torch.bfloat16  # 默认计算精度
)
# 新加两行
model.config.use_cache = False
model.config.pretraining_tp = 1
model.gradient_checkpointing_enable()  # 开启 梯度检查点:减少显存
model = prepare_model_for_kbit_training(model)

# =====================================================
# 3. Tokenizer
# =====================================================
# Qwen
tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    trust_remote_code=True
)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

# =====================================================
# 4. System Prompt
# =====================================================
SYSTEM_PROMPT = (
    "You are a robot control assistant with function calling ability.\n"

    "You must call a function.\n"

    "Do not output any extra content, punctuation, or explanations when using JSON.\n"

    "Output ONLY a valid JSON object in the format:\n"

    '{"function_call": {"name": "...", "arguments": {...}}}\n'

    "Functions:\n"

    "move_to_targetposition(battery_id: int, target_position: string)\n"

    "change_stiffness(action: string)\n"

    "disassembly()\n"

    "open_gripper()\n"

    "close_gripper()\n"

    "stop()\n"

    "switch_llm_mode()\n"

    "switch_external_mode()\n"

    "Correct Examples:\n"

    '{"function_call": {"name": "move_to_targetposition", "arguments": {"battery_id": , "target_position": }}}\n'

    '{"function_call": {"name": "change_stiffness", "arguments": {"action": ""}}}\n'

    '{"function_call": {"name": "disassembly", "arguments": {}}}\n'

    '{"function_call": {"name": "open_gripper", "arguments": {}}}\n'

    '{"function_call": {"name": "close_gripper", "arguments": {}}}\n'

    '{"function_call": {"name": "stop", "arguments": {}}}\n'

    '{"function_call": {"name": "switch_llm_mode", "arguments": {}}}\n'

    '{"function_call": {"name": "switch_external_mode", "arguments": {}}}\n'
)


# =====================================================
# 5. 数据格式化
# =====================================================
def normalize_to_str(x):
    if x is None:
        return ""
    if isinstance(x, str):
        return x
    if isinstance(x, (dict, list)):
        return json.dumps(x, ensure_ascii=False)
    return str(x)


def convert_alpaca_to_sft(example):
    instruction = normalize_to_str(example.get("instruction"))
    # output_text = normalize_to_str(example.get("output"))
    output = example.get("output")

    if isinstance(output, dict):
        # 🔥 保持结构 + 标准JSON格式
        output_text = json.dumps(output, ensure_ascii=False)
    else:
        output_text = str(output)

    # 1️ 构造对话
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": instruction},
    ]

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking = False
    )

    # 2 分开 tokenize
    prompt_ids = tokenizer(
        prompt,
        add_special_tokens=False
    ).input_ids

    output_ids = tokenizer(
        output_text + tokenizer.eos_token,  # 🔥必须加结束符
        add_special_tokens=False
    ).input_ids

    # 3️ 拼接
    input_ids = prompt_ids + output_ids
    labels = [-100] * len(prompt_ids) + output_ids

    # 4️ 截断（必须）
    input_ids = input_ids[:MAX_LEN]
    labels = labels[:MAX_LEN]

    # 5️ attention_mask
    attention_mask = [1] * len(input_ids)

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }


# =====================================================
# 6. 加载数据
# =====================================================
dataset = load_dataset("json", data_files=DATA_PATH, split="train")
dataset = dataset.map(convert_alpaca_to_sft, remove_columns=dataset.column_names, batched=False)

# 全量训练
spilit_dataset = dataset.train_test_split(test_size=0.1, seed=42)
train_dataset = dataset
eval_dataset = spilit_dataset["test"]

print(f"Train: {len(train_dataset)}, Eval: {len(eval_dataset)}")

# =====================================================
# 7. LoRA
# =====================================================
lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=[
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj"
    ],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# =====================================================
# 8. 训练参数 → 已加入早停配置
# =====================================================
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=5,
    per_device_train_batch_size=8, # 显存允许建议加大一点，再调整梯度累积
    gradient_accumulation_steps=1,
    warmup_ratio=0.1, # 改用比例
    learning_rate=4e-5, # 略微调低，提高稳定性
    weight_decay=0.01,
    logging_steps=10,
    eval_strategy="steps",
    eval_steps=20,
    save_strategy="steps",
    save_steps=20,
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    save_total_limit=2, # 限制保存数量
    bf16=True, # 统一精度
    gradient_checkpointing=True,
    group_by_length=True,
    report_to="none",
)

class EvalLossRecorder(TrainerCallback):
    def __init__(self):
        self.losses = []
        self.steps = []

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if metrics and "eval_loss" in metrics:
            self.losses.append(metrics["eval_loss"])
            self.steps.append(state.global_step)


# =====================================================
# 9. SFTTrainer
# =====================================================
eval_recorder = EvalLossRecorder()
trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    # ============ 早停：连续2轮验证集loss不下降就停 ============
    callbacks=[EarlyStoppingCallback(early_stopping_patience=2, early_stopping_threshold=0.005), eval_recorder]
)

# =====================================================
# 10. 启动训练
# =====================================================
print("🚀 开始模型微调...")

start_time = time.time()
start_datetime = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
print(f"✅ 训练开始时间：{start_datetime}")

trainer.train()

end_time = time.time()
end_datetime = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
elapsed_time = end_time - start_time

elapsed_h = int(elapsed_time // 3600)
elapsed_m = int((elapsed_time % 3600) // 60)
elapsed_s = int(elapsed_time % 60)

print(f"\n✅ 训练结束时间：{end_datetime}")
print(f"⏱️  训练总耗时：{elapsed_h} 小时 {elapsed_m} 分钟 {elapsed_s} 秒")

print("\n================ Eval Loss History ================\n")
for step, loss in zip(eval_recorder.steps, eval_recorder.losses):
    print(f"Step {step:5d} | eval_loss = {loss:.6f}")
# =====================================================
# 11. 保存
# =====================================================
trainer.save_model(ADAPTER_DIR)
tokenizer.save_pretrained(ADAPTER_DIR)
print("✅ 微调完成！")
