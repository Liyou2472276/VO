import torch
import os
import numpy as np

# 尝试导入 VGGT 相关模块
try:
    from vggt.models.vggt import VGGT
    from vggt.utils.load_fn import load_and_preprocess_images
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri
except ImportError:
    print("❌ 错误：无法导入 VGGT 模块。")
    exit()

# ---------------------- 配置 ----------------------
device = "cuda" if torch.cuda.is_available() else "cpu"
frames_folder = "12"
output_txt_file = "VGGT原始数据_调试用.txt"

# 获取所有帧并排序
image_names = sorted([
    os.path.join(frames_folder, f) 
    for f in os.listdir(frames_folder) 
    if f.lower().endswith((".jpg", ".png", ".jpeg")) and f.startswith("step_")
])

if len(image_names) < 2:
    print("❌ 错误：帧数量不足")
    exit()

print(f"👉 共找到 {len(image_names)} 帧")

# ---------------------- 加载模型 ----------------------
print("\n⏳ 正在加载模型...")
try:
    model = VGGT.from_pretrained("facebook/VGGT-1B").to(device)
    model.eval()
    print("✅ 模型加载成功")
except Exception as e:
    print(f"❌ 模型加载失败: {e}")
    exit()

# ---------------------- 预测相机位姿 ----------------------
print("\n⏳ 正在预测相机位姿...")
try:
    images = load_and_preprocess_images(image_names).to(device)
    
    with torch.no_grad():
        with torch.cuda.amp.autocast(dtype=torch.bfloat16):
            images_batch = images[None]
            aggregated_tokens_list, ps_idx = model.aggregator(images_batch)
            pose_enc = model.camera_head(aggregated_tokens_list)[-1]
            extrinsic, intrinsic = pose_encoding_to_extri_intri(pose_enc, images_batch.shape[-2:])

    # 转换为 numpy
    extrinsic = extrinsic.squeeze(0).cpu().numpy()
    print("✅ 位姿预测完成")
except Exception as e:
    print(f"❌ 预测出错: {e}")
    exit()

# ---------------------- 核心：打印并保存所有原始数据 ----------------------
print("\n" + "="*80)
print("📊 VGGT 原始数据输出 (用于调试坐标系)")
print("="*80)

all_data_log = []

num_frames = extrinsic.shape[0]

for i in range(num_frames):
    # 获取第 i 帧的外参矩阵 [R | t]
    T = extrinsic[i]
    R = T[:, :3]
    t = T[:, 3]
    
    # 计算相机光心 C = -R.T @ t (这是相机在世界坐标系下的真实位置)
    C = -R.T @ t
    
    # 构建日志字符串
    log_str = f"[ 帧 {i} ]\n"
    log_str += f"  1. 平移向量 t (VGGT直接输出):    [{t[0]:.4f}, {t[1]:.4f}, {t[2]:.4f}]\n"
    log_str += f"  2. 光心坐标 C (相机真实位置):     [{C[0]:.4f}, {C[1]:.4f}, {C[2]:.4f}]\n"
    log_str += f"  3. 旋转矩阵 R:\n"
    log_str += f"     {R[0, 0]:.4f} {R[0, 1]:.4f} {R[0, 2]:.4f}\n"
    log_str += f"     {R[1, 0]:.4f} {R[1, 1]:.4f} {R[1, 2]:.4f}\n"
    log_str += f"     {R[2, 0]:.4f} {R[2, 1]:.4f} {R[2, 2]:.4f}\n"
    
    if i > 0:
        # 计算相对于上一帧的变化量 (只看光心)
        C_prev = -extrinsic[i-1][:, :3].T @ extrinsic[i-1][:, 3]
        delta_C = C - C_prev
        log_str += f"  4. 相对于帧 {i-1} 的光心变化:  [{delta_C[0]:.4f}, {delta_C[1]:.4f}, {delta_C[2]:.4f}]\n"
    
    log_str += "-" * 60 + "\n"
    print(log_str)
    all_data_log.append(log_str)

# --- 保存 TXT ---
with open(output_txt_file, "w", encoding="utf-8") as f:
    f.write("="*80 + "\n")
    f.write("VGGT 原始数据调试日志\n")
    f.write("="*80 + "\n\n")
    f.write("请根据你的视频实际运动，对比以下数据：\n")
    f.write(" - 如果视频是向前走，看 C[2] (Z轴) 是在变大还是变小？\n")
    f.write(" - 如果视频是向左转，看旋转矩阵 R 的元素是怎么变的？\n\n")
    f.write("="*80 + "\n\n")
    for r in all_data_log:
        f.write(r)

print("="*80)
print(f"✅ 原始数据已保存至: {output_txt_file}")
print("\n💡 下一步：")
print("1. 打开这个 TXT 文件。")
print("2. 告诉我你的视频前几帧实际是怎么走的（比如：帧0->帧1是前进，帧1->帧2是左转）。")
print("3. 同时把 TXT 里对应的 [帧0], [帧1], [帧2] 的数据复制给我。")
print("="*80)