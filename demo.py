# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from vggt.models.vggt import VGGT
from vggt.utils.io import load_image


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input_dir",
        type=str,
        required=True,
        help="Path to the input directory containing images.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Path to the output directory.",
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="facebook/vggt",
        help="Name of the model to use.",
    )
    parser.add_argument(
        "--max_resolution",
        type=int,
        default=1280,
        help="Maximum resolution of the input images.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to use for inference.",
    )
    return parser.parse_args()


def main(args):
    # 创建输出文件夹
    os.makedirs(args.output_dir, exist_ok=True)

    # 加载VGGT模型
    model = VGGT.from_pretrained(args.model_name).to(args.device)
    model.eval()

    # 加载输入图片
    image_paths = sorted(
        [
            os.path.join(args.input_dir, f)
            for f in os.listdir(args.input_dir)
            if f.lower().endswith((".png", ".jpg", ".jpeg"))
        ]
    )
    images = []
    image_names = []
    for path in image_paths:
        image = load_image(path, max_size=args.max_resolution)
        images.append(image)
        image_names.append(Path(path).name)

    H, W = images[0].shape[:2]

    # 模型推理
    predictions = []
    with torch.no_grad():
        for image in tqdm(images, desc="模型推理中"):
            # 转成tensor
            image_tensor = (
                torch.from_numpy(image).permute(2, 0, 1).float().to(args.device)
            )
            # 模型前向传播
            pred = model(image_tensor[None])
            # 转成numpy格式
            pred = {k: v[0].cpu().numpy() for k, v in pred.items()}
            predictions.append(pred)

    # 匹配所有帧对，生成全局轨迹
    from vggt.utils.matching import match_pair
    matches = []
    for i in tqdm(range(len(images)), desc="匹配帧对中"):
        for j in range(i + 1, len(images)):
            matches.append(
                match_pair(
                    predictions[i],
                    predictions[j],
                    i,
                    j,
                )
            )

    # 生成3D轨迹和相机参数
    from vggt.utils.geometry import generate_world_tracks
    K = predictions[0]["K"]
    tracks_3d, track_colors, track_cameras = generate_world_tracks(
        matches,
        K,
        H,
        W,
    )

    # 保存相机参数（核心！VO任务需要的文件）
    cameras = {}
    for i, cam in enumerate(track_cameras):
        cameras[image_names[i]] = {
            "R": cam.R.tolist(),
            "t": cam.t.tolist(),
            "K": K.tolist(),
            "height": H,
            "width": W,
        }
    with open(os.path.join(args.output_dir, "cameras.json"), "w") as f:
        json.dump(cameras, f, indent=2)
    print(f"✅ 相机参数已保存到: {os.path.join(args.output_dir, 'cameras.json')}")

    # 保存深度图
    for i, pred in enumerate(predictions):
        from vggt.utils.visualization import colorize_depth
        from vggt.utils.io import save_image
        depth = colorize_depth(pred["depth"])
        save_image(
            depth,
            os.path.join(args.output_dir, f"depth_{image_names[i]}"),
        )
    print(f"✅ 深度图已保存到: {args.output_dir}")


if __name__ == "__main__":
    args = get_args()
    main(args)