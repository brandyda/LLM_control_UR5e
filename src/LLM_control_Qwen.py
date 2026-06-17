import os
import re
import sys
import json
import time
import torch
import keyboard
import threading
import subprocess
import numpy as np
import pandas as pd
from peft import PeftModel
from A2T import audio2txt
from V2A import get_audio
from position import position_dict
from robotiq_gripper import RobotiqGripper
from modelscope import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from rtde_control import RTDEControlInterface as RTDEControl
from rtde_receive import RTDEReceiveInterface as RTDEReceive

# ==================================================
#  参数设置
# ==================================================
ROBOT_IP = "your UR5e ip"
ACC = 0.02
SPEED = 0.05
TOOL_RPY = [-np.pi, 0, 0]


def move_to_targetposition(battery_id: int, target_position: str):
    # 1. 检查电池 ID 是否存在于字典中
    if battery_id not in position_dict:
        print(f"❌ 错误: 未知电池 ID -> {battery_id}")
        return None

    # 2. 检查该电池对应的目标位置是否存在
    if target_position not in position_dict[battery_id]:
        print(f"❌ 错误: 电池 {battery_id} 没有名为 '{target_position}' 的位置")
        return None

    # 3. 获取具体的 xyz 坐标
    targetposition = position_dict[battery_id][target_position]
    print(f"✅ Moving to Battery {battery_id} -> '{target_position}' | position: {targetposition}")

    # 创建RTDE实例
    rtde_c = RTDEControl(ROBOT_IP)
    # 【新增】：创建接收实例，用于实时获取机械臂坐标
    rtde_r = RTDEReceive(ROBOT_IP)

    # 执行运动准备
    print("The UR5e is moving to target position...")
    target = [0, 0, 0, 0, 0, 0]
    target[0] = targetposition[0]
    target[1] = targetposition[1]
    target[2] = targetposition[2] + 0.235
    target[3] = TOOL_RPY[0]
    target[4] = TOOL_RPY[1]
    target[5] = TOOL_RPY[2]

    # ================= 【新增：数据采集线程部分】 =================
    is_recording = True
    trajectory_data = []

    def record_trajectory():
        start_time = time.time()
        while is_recording:
            # 获取当前实际 TCP 位姿 [x, y, z, rx, ry, rz]
            actual_pose = rtde_r.getActualTCPPose()
            trajectory_data.append({
                "Time_Offset(s)": round(time.time() - start_time, 2),
                "X": actual_pose[0],
                "Y": actual_pose[1],
                "Z": actual_pose[2]
            })
            time.sleep(0.2)  # 每 0.2 秒采集一次 (即 1秒 5次)

    # 启动后台采集线程
    record_thread = threading.Thread(target=record_trajectory)
    record_thread.start()
    # ==============================================================

    print(f"The target position: {target}")
    # 执行阻塞运动
    rtde_c.moveL(target, SPEED, ACC)

    # ================= 【新增：停止采集并保存数据】 =================
    is_recording = False  # 停止循环
    record_thread.join()  # 等待最后一次采集完成

    # 使用 pandas 保存为 Excel
    if trajectory_data:
        df = pd.DataFrame(trajectory_data)
        filename = f"trajectory_B{battery_id}_{target_position}.xlsx"
        df.to_excel(filename, index=False)
        # print(f"📊 轨迹数据已成功保存至: {filename}")
    # ==============================================================

    # 原有的急停检测逻辑
    if keyboard.is_pressed("s"):
        print("🚨 紧急停止")
        rtde_c.stopL(0.5)
    else:
        print("The UR5e has achieved the target position.。")

    # 释放资源
    rtde_c.stopScript()
    rtde_c.disconnect()
    rtde_r.disconnect()  # 断开接收接口
    return None


def open_gripper():
    # 初始化夹爪
    gripper = RobotiqGripper()
    gripper.connect(ROBOT_IP, 63352)
    gripper.activate()
    print("正在激活夹爪...")
    time.sleep(1.5)

    # 张开夹爪、
    gripper.move_and_wait_for_pos(170, 255, 255)  # 要在这里设置初始张开大小
    print("夹爪已张开")
    time.sleep(1)
    gripper.disconnect()


def close_gripper():
    # 初始化夹爪
    gripper = RobotiqGripper()
    gripper.connect(ROBOT_IP, 63352)
    gripper.activate()
    print("正在激活夹爪...")
    time.sleep(1.5)

    # 关闭夹爪
    gripper.move_and_wait_for_pos(255, 255, 255)  # 要在这里设置初始张开大小
    print("夹爪已闭合")
    time.sleep(1)
    gripper.disconnect()


def stop():
    # 创建RTDE实例
    rtde_c = RTDEControl(ROBOT_IP)
    rtde_r = RTDEReceive(ROBOT_IP)

    # 1. 停止一切当前运动（加速度急停）
    rtde_c.stopL(0.5)  # 0.5 m/s^2 的制动加速度（UR默认安全值）

    time.sleep(0.05)

    # 2. 锁定当前位姿
    pose = rtde_r.getActualTCPPose()

    # 3. 用速度=0保持当前位置
    #    注意：加速度不能为 0，否则控制器会拒绝命令
    rtde_c.moveL(pose, speed=0.0, acceleration=0.001, asynchronous=True)

    # 4. 持续维持姿态（持续保证速度/加速度≈0）
    #    若不需要持续保护可注释掉 loop
    for _ in range(20):  # 约 1 秒钟
        rtde_c.moveL(pose, speed=0.0, acceleration=0.001, asynchronous=True)
        time.sleep(0.05)

    print("UR5E机械臂已经进入保护状态！")


def switch_llm_mode():
    rtde_c = RTDEControl(ROBOT_IP)

    # 创建RTDE实2
    print("=== Ending Freedrive Mode ===")
    time.sleep(1)
    rtde_c.endFreedriveMode()


def switch_external_mode():
    rtde_c = RTDEControl(ROBOT_IP)

    # 创建RTDE实例
    print("=== Starting Freedrive Mode ===")
    time.sleep(1)
    rtde_c.endFreedriveMode()  # 防止之前的自由驱动模式没关
    rtde_c.freedriveMode()


def disassembly():
    try:
        script_dir = os.path.abspath("./tool/disassembly.py")
        subprocess.Popen([sys.executable, script_dir], creationflags=subprocess.CREATE_NEW_CONSOLE)
        print("Start Control!")
    except Exception as e:
        print("Failed to start Control!", e)


def change_stiffness(action):
    PARAM_FILE = "./tool/params.txt"
    DELTA_K = 100
    K_MIN = 0
    K_MAX = 600  # 根据实验设

    """
    action: "increase" 或 "decrease"
    """

    # 1️⃣ 读取当前K
    if not os.path.exists(PARAM_FILE):
        current_K = 0.0
    else:
        try:
            with open(PARAM_FILE, "r") as f:
                current_K = float(f.read().strip())
        except:
            current_K = 0.0

    # 2️⃣ 根据动作调整
    if action == "increase":
        new_K = current_K + DELTA_K
    elif action == "decrease":
        new_K = current_K - DELTA_K
    else:
        print("Unknown action!")
        return

    # 3️⃣ 限幅
    new_K = max(K_MIN, min(K_MAX, new_K))

    # 4️⃣ 原子写入文件（关键）
    tmp_file = "params_tmp.txt"
    with open(tmp_file, "w") as f:
        f.write(str(new_K))
    os.replace(tmp_file, PARAM_FILE)

    print(f"[Change the stiffness] {action} -> K: {current_K:.1f} → {new_K:.1f}")


# ================== 函数路由表 ==================
FUNCTION_ROUTER = {
    "move_to_targetposition": move_to_targetposition,
    "disassembly": disassembly,
    "change_stiffness": change_stiffness,
    "open_gripper": open_gripper,
    "close_gripper": close_gripper,
    "stop": stop,
    "switch_llm_mode": switch_llm_mode,
    "switch_external_mode": switch_external_mode
}


# ================== 统一函数调用处理器 ==================
def handle_function_call(response_text: str):
    """
    解析模型输出的 JSON，并在 FUNCTION_ROUTER 中自动调用对应函数。
    """
    try:
        # 提取 JSON 子串（去掉 "Output:" 等前缀）
        if "{" in response_text:
            json_str = response_text[response_text.index("{"):]
        else:
            raise ValueError("No JSON structure found")

        data = json.loads(json_str)
        fn_name = data["function_call"]["name"]
        args = data["function_call"].get("arguments", {})

        if fn_name not in FUNCTION_ROUTER:
            raise ValueError(f"未注册的函数: {fn_name}")

        func = FUNCTION_ROUTER[fn_name]

        # 执行函数（自动判断是否有参数）
        if args:
            result = func(**args)
        else:
            result = func()

        print(f"function executed: {fn_name}({args})")
        return result

    except Exception as e:
        print(f"函数解析或执行失败: {e}")
        print(f"原始输出: {response_text}")
        return None


# ==================================================
# JSON解析
# ==================================================
def extract_json(text):
    try:
        return json.loads(text)
    except:
        pass

    match = re.search(r"```json\s*(\{.*?\})\s*```", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1))
        except:
            pass

    match = re.search(r"(\{.*\})", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1))
        except:
            pass

    return None


# ==================================================
# Chatbot
# ==================================================
class QwenChatbot:
    def __init__(self, base_model_name, lora_path=None, device="cuda"):
        self.device = device
        self.history = []

        print("加载模型与 tokenizer 中...")
        self.tokenizer = AutoTokenizer.from_pretrained(base_model_name)

        # ==========================================
        # 🌟 照搬你微调时的 4-bit 黄金配置
        # ==========================================
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        base_model = AutoModelForCausalLM.from_pretrained(
            base_model_name,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
            torch_dtype=torch.bfloat16
        )

        # ✅ 融合 LoRA
        if lora_path is not None:
            print("加载 LoRA 适配器...")
            from peft import PeftModel
            # ⚠️ 修改 2：这里必须传入刚刚加载好的 base_model 对象，绝对不能传字符串
            self.model = PeftModel.from_pretrained(base_model, lora_path)
            print("✅ LoRA 挂载完成")
        else:
            print("⚠️ 使用基模型（未加载LoRA）")
            # ⚠️ 修改 3：这里也必须赋值 base_model 对象
            self.model = base_model

        self.model.eval()

        self.system_prompt = (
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

    def merge_lora(self, base_model, lora_path):
        if not os.path.exists(lora_path):
            raise ValueError(f"LoRA路径不存在: {lora_path}")

        print("加载 LoRA 适配器...")
        lora_model = PeftModel.from_pretrained(base_model, lora_path)

        print("正在 merge LoRA...")
        merged_model = lora_model.merge_and_unload()
        merged_model = merged_model.to(self.device)

        print("✅ LoRA 融合完成")
        return merged_model

    def clear_history(self):
        """核心方法：清空记忆，隔离不同的多轮测试文件"""
        self.history = []

    def generate_response(self, user_input, max_history=10):
        # 记录用户输入
        self.history.append({"role": "user", "content": user_input})

        # 限制最大轮数，防止超出 max_length
        max_messages = max_history * 2
        if len(self.history) > max_messages:
            self.history = self.history[-max_messages:]

        # 拼接 System Prompt 和历史记录
        messages = [{"role": "system", "content": self.system_prompt}] + self.history

        # 使用 Qwen 的专属 Template 拼接文本
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False
        )

        device = next(self.model.parameters()).device
        model_inputs = self.tokenizer([text], return_tensors="pt").to(device)

        with torch.no_grad():
            generated_ids = self.model.generate(
                **model_inputs,
                max_new_tokens=256,
                temperature=0.1,
                top_p=0.9
            )

        # 截断 Prompt，只保留生成的回复
        input_len = model_inputs.input_ids.shape[1]
        output_ids = generated_ids[0][input_len:]

        response = self.tokenizer.decode(
            output_ids,
            skip_special_tokens=True
        ).strip()

        try:
            resp_dict = json.loads(response)
            if "function_call" in resp_dict and isinstance(resp_dict["function_call"], dict):
                args = resp_dict["function_call"].get("arguments")
                if isinstance(args, dict):
                    cleaned_args = {k: v for k, v in args.items() if v is not None}
                    resp_dict["function_call"]["arguments"] = cleaned_args

            clean_response = json.dumps(resp_dict, ensure_ascii=False, separators=(',', ': '))
            response = clean_response
        except Exception:
            pass

        # 将当前回复记入历史，供下一轮使用
        self.history.append({"role": "assistant", "content": response})

        return response


if __name__ == "__main__":
    # 1. 初始化模型
    chatbot = QwenChatbot(
        base_model_name="./models/Qwen/Qwen3-8B",
        lora_path="your lora adaptor"
    )
    audio_file = "test.wav"  # 留着你后续接入语音识别用

    print("\n机器人控制系统已就绪，等待指令...")

    while True:
        # 2. 获取用户输入
        user_input = input("\nInput：").strip()
        # get_audio(audio_file)
        # user_input = audio2txt(audio_file)

        # 空输入保护
        if not user_input:
            continue

        # 退出机制
        if user_input.lower() in ["ok", "exit", "quit"]:
            print("对话结束，系统退出！")
            break

        print(f"\nUser: {user_input}")

        # ==========================================
        # 核心联动逻辑
        # ==========================================
        # 3. 让大模型推理，生成并捕获 JSON 文本
        response_text = chatbot.generate_response(user_input)
        print(f"Json Output: {response_text}")


        # 4. 触发对应的机械臂函数
        if response_text:
            handle_function_call(response_text)

        print("-" * 60)
