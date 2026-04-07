import cv2
import os

def split_video_to_frames(video_path, frame_interval=27):
    """
    把视频拆分成图片帧
    :param video_path: 视频文件路径，比如 'my_video.mp4'
    :param frame_interval: 每隔几帧取一张，默认1（每一帧都取），如果视频太长可以设为2或3
    """
    # 打开视频文件
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"错误：无法打开视频文件 {video_path}")
        return

    # 获取视频总帧数，用于显示进度
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"视频总帧数: {total_frames}")

    frame_count = 0
    saved_count = 0

    print("开始拆分视频...")
    while True:
        ret, frame = cap.read()
        if not ret:
            break  # 视频读完了

        # 每隔 frame_interval 帧保存一张
        if frame_count % frame_interval == 0:
            saved_count += 1
            # 保存图片，命名为 step_1.jpg, step_2.jpg...
            save_name = f"step_{saved_count}.jpg"
            cv2.imwrite(save_name, frame)
            print(f"已保存: {save_name} ({frame_count+1}/{total_frames})")

        frame_count += 1

    cap.release()
    print(f"\n拆分完成！共保存 {saved_count} 张图片，放在当前目录下。")

# ---------------------- 在这里修改配置 ----------------------
if __name__ == "__main__":
    # 1. 把你的视频文件放到 vggt-main 目录下，然后把下面的文件名改成你的视频文件名
    VIDEO_FILE = "youzhuan.mp4"  # 比如改成 "video_1.mp4"
    
    # 2. 如果视频太长，不想每一帧都取，可以改下面的数字（比如 2 表示每隔1帧取1张，减少一半计算量）
    FRAME_INTERVAL = 10
    
    # 运行拆分
    split_video_to_frames(VIDEO_FILE, FRAME_INTERVAL)