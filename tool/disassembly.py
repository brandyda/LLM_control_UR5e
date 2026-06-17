import time
import threading
import os
import pandas as pd
from datetime import datetime
from rtde_control import RTDEControlInterface as RTDEControl
from rtde_receive import RTDEReceiveInterface as RTDEReceive
import Filter
from robotiq_gripper import RobotiqGripper
import keyboard
import numpy as np
import matplotlib.pyplot as plt

# ==============================
# RTDE 初始化 (恢复 500Hz 最高平滑度)
# ==============================
# freq = 500.0  # UR e系列原生频率
rtde_c = RTDEControl("192.168.233.3", 500)
rtde_recv = RTDEReceive("192.168.233.3", 500)


dt = 0.02

# ==============================
# 夹爪初始化+闭合夹爪
# ==============================
gripper = RobotiqGripper()
gripper.connect("192.168.233.3", 63352)
gripper.activate()
time.sleep(1.5)

# ==============================
# 初始位姿
# ==============================
x_init = rtde_recv.getActualTCPPose()
x_d = x_init.copy()
x_d[2] += 0.05
print("期望位姿:", x_d)

# ==============================
# 力传感器初始化
# ==============================
rtde_c.zeroFtSensor()
time.sleep(1)

# 初始化零漂补偿
comp_filter = Filter.MoveMeanFilter(window_size=15)
F_ext_comp = np.zeros(6)
for i in range(100):
    F_ext_comp = comp_filter.update(rtde_recv.getActualTCPForce())
    time.sleep(0.002)

# 低通滤波器
# F_ext_filter = Filter.RCLowPassFilter(alpha=0.35, initial_value=np.zeros(6))

# ==============================
# 导纳参数
# ==============================
M = np.array([2.8, 2.8, 2.8, 0.01, 0.01, 0.01])
K = np.array([150.0, 150.0, 100.0, 1.1, 1.1, 2.0])
D = np.array([np.sqrt(M[i] * K[i]) * 100 for i in range(6)])

lock = threading.Lock()


# ==============================
# 刚度调节线程
# ==============================
def stiffness_thread():
    global K, D
    param_file = "params.txt"
    last_mtime = 0

    while True:
        try:
            if os.path.exists(param_file):
                mtime = os.path.getmtime(param_file)
                if mtime != last_mtime:
                    last_mtime = mtime
                    with open(param_file, "r") as f:
                        content = f.read().strip()
                    if not content:
                        continue
                    try:
                        new_K = float(content)
                    except:
                        print("参数解析失败！")
                        continue
                    if new_K < 0:
                        new_K = 0.0
                    with lock:
                        K[2] = new_K
                        D[2] = np.sqrt(M[2] * K[2]) * 100
                    print(f"文件更新: Kz={K[2]:.2f}, Dz={D[2]:.2f}")
            time.sleep(0.05)
        except Exception as e:
            pass


threading.Thread(target=stiffness_thread, daemon=True).start()

# ==============================
# 控制参数 & 导纳控制函数
# ==============================
Deadband = [0.5, 0.5, 0, 0.01, 0.02, 0.02]


def AdmittanceControl(M, D, K, dt, x_c, dx_c, F_ext):
    ddx_c = [0.0] * 6
    for i in range(6):
        if abs(F_ext[i]) < Deadband[i]:
            F_ext[i] = 0

    ddx_c[2] = (F_ext[2] - D[2] * dx_c[2] - K[2] * (x_c[2] - x_d[2])) / M[2]
    dx_c[2] = dx_c[2] + ddx_c[2] * dt
    x_c[2] = x_c[2] + dx_c[2] * dt

    x_c[0:2] = x_init[0:2]
    x_c[3:6] = x_init[3:6]
    return x_c, dx_c


# ==============================
# 外部力补偿
# ==============================
comp = [Filter.MoveMeanFilter(window_size=5) for _ in range(6)]


def ExternalForceComp(raw_force):
    global F_ext_comp
    for i in range(6):
        if abs(raw_force[i]) < Deadband[i]:
            F_ext_comp[i] = comp[i].update(raw_force[i])


# ==============================
# 核心循环记录准备
# ==============================
gripper.move_and_wait_for_pos(255, 255, 255)
print("夹爪已闭合")
time.sleep(1)

F_record = []
Z_record = []
T_record = []
loop_count = 0  # 核心计数器，用来分离频率

program_start_time = time.time()


# ==============================
# 1. 10s 静止数据采集阶段
# ==============================
# print("⏳ 开始采集 10s 静止基准数据 (此时柔顺未开启)...")
# static_duration = 10.0
#
# while True:
#     F_ext = rtde_recv.getActualTCPForce()
#     # ExternalForceComp(raw_force)
#
#     F_ext = np.clip(F_ext, -50, 50)
#     x = rtde_recv.getActualTCPPose()
#
#     loop_count += 1
#
#     time.sleep(0.1)
#     F_record.append(F_ext[2].copy())
#     Z_record.append(x[2])
#     T_record.append(time.time() - program_start_time)
#
#     if (time.time() - program_start_time) >= static_duration:
#         break
#
# print("✅ 10s 静止数据采集完成！")
print("🚀 正式开启导纳柔顺控制 (按 'q' 键退出)...")

# ==============================
# 2. 导纳柔顺控制阶段
# ==============================
while True:
    t_start = rtde_c.initPeriod()  # 启用底层最高精度节拍器

    F_ext = rtde_recv.getActualTCPForce()
    # ExternalForceComp(raw_force)
    # F_ext = raw_force - F_ext_comp
    F_ext = np.clip(F_ext, -50, 50)

    x = rtde_recv.getActualTCPPose()
    dx = rtde_recv.getActualTCPSpeed()

    with lock:
        K_local = K.copy()
        D_local = D.copy()

    x_c, dx_c = AdmittanceControl(M, D_local, K_local, dt, x, dx, F_ext)

    rtde_c.servoL(x_c, 0, 0, dt, 0.1, 100)
    rtde_c.waitPeriod(t_start)

    loop_count += 1
    # 降低50倍频率
    if loop_count % 50 == 0:
        F_record.append(F_ext[2].copy())
        Z_record.append(x[2])
        T_record.append(time.time() - program_start_time)

    if keyboard.is_pressed('q'):
        print("退出控制循环，开始处理数据...")
        break

# ==============================
# 数据处理与保存 (无需再降采样)
# ==============================
F_record = np.array(F_record)
Z_record = np.array(Z_record)
time_axis = np.array(T_record)

# 因为前面已经通过模50只记录了10Hz的数据，这里直接取出来用即可
# Fz = F_record[:, 2]
Fz = F_record
Z_pos = Z_record

Z_displacement = Z_pos - x_init[2]

df = pd.DataFrame({
    "Time (s)": time_axis,
    "Contact Force Fz (N)": Fz,
    "Z Position (m)": Z_pos,
    "Z Displacement (m)": Z_displacement
})

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
excel_filename = f"Fz_Zpos_data_{timestamp}.xlsx"
df.to_excel(excel_filename, index=False)
print(f"📊 数据已成功保存至表格: {excel_filename} (精确10Hz)")

# ==============================
# 绘图展示
# ==============================
plt.figure(figsize=(8, 5))
plt.plot(time_axis, Fz, linewidth=2, label="Force Fz (N)")
plt.xlabel("Time (s)", fontsize=12)
plt.ylabel("Contact Force Fz (N)", fontsize=12)
plt.title("Contact Force vs Time", fontsize=14)
plt.grid(True, linestyle="--", alpha=0.6)
plt.legend()
plt.tight_layout()
plt.show()

print("程序完全结束")

