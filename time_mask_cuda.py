import os
import torch
import pyexr
import numpy as np
from tqdm import tqdm
import CUSTOM_WSKP_auto  # 编译好的CUDA扩展
import time
import torch.nn.functional as F

def load_exr_sequence(folder_path, pattern, num_frames=217 ,device='cuda'):
    """加载EXR序列到torch张量"""
    sequence = []
    for i in tqdm(range(num_frames), desc=f"Loading {pattern}"):
        file_path = os.path.join(folder_path, pattern.format(i))
        data = pyexr.read(file_path)
        tensor = torch.from_numpy(data).float().permute(2,0,1).contiguous()
        sequence.append(tensor.to(device))
    return torch.stack(sequence)  # 转为[N,C,H,W]


def compute_all_time_masks(scene_name, device='cuda'):
    # 创建输出目录
    os.makedirs(os.path.join("dataset", scene_name, "time_mask"), exist_ok=True)

    # 加载所有帧数据
    base_path = os.path.join("dataset", scene_name)
    normals = load_exr_sequence(os.path.join(base_path, "inputs"), "shading_normal{}.exr",device=device)
    refs = load_exr_sequence(os.path.join(base_path, "inputs"), "color{}.exr", device=device)
    # positions = load_exr_sequence(os.path.join(base_path, "inputs"), "world_position{}.exr",device=device)
    mvecs = load_exr_sequence(os.path.join(base_path, "mvec"), "mvec_{}.exr",device=device)
    albedos = load_exr_sequence(os.path.join(base_path, "inputs"), "albedo{}.exr", device=device)
    depths = load_exr_sequence(os.path.join(base_path, "depth"), "depth{}.exr", device=device)


    total_time = 0.0
    # time_masks = []
    for i in tqdm(range(60), desc="Computing time masks"):
        if i == 0:
            h, w = normals.shape[2], normals.shape[3]
            time_mask = torch.zeros(1, 3, h, w, device=device)
            time_mask_a = torch.zeros(1, 3, h, w, device=device)
            time_mask_n = torch.zeros(1, 3, h, w, device=device)
            time_mask_d = torch.zeros(1, 3, h, w, device=device)
            # warp_color = torch.zeros(1, 3, h, w, device=device)
        else:
            conv_start = torch.cuda.Event(enable_timing=True)
            conv_end = torch.cuda.Event(enable_timing=True)

            for _ in range(1000):
                _ = CUSTOM_WSKP_auto.compute_time_mask(
                    normals[i].unsqueeze(0),  # [1,C,H,W]
                    normals[i - 1].unsqueeze(0),  # [1,C,H,W]
                    # positions[i].unsqueeze(0),  # [1,C,H,W]
                    # positions[i - 1].unsqueeze(0),  # [1,C,H,W]
                    albedos[i].unsqueeze(0),  # [1,C,H,W]
                    albedos[i - 1].unsqueeze(0),  # [1,C,H,W]
                    depths[i].unsqueeze(0),  # [1,C,H,W]
                    depths[i - 1].unsqueeze(0),  # [1,C,H,W]
                    mvecs[i].unsqueeze(0),  # [1,2,H,W]
                    # refs[i-1].unsqueeze(0)
                )
            torch.cuda.synchronize()
            conv_start.record()
            for _ in range(200):
                combined_output = CUSTOM_WSKP_auto.compute_time_mask(
                    normals[i].unsqueeze(0),  # [1,C,H,W]
                    normals[i - 1].unsqueeze(0),  # [1,C,H,W]
                    # positions[i].unsqueeze(0),  # [1,C,H,W]
                    # positions[i - 1].unsqueeze(0),  # [1,C,H,W]
                    albedos[i].unsqueeze(0),  # [1,C,H,W]
                    albedos[i - 1].unsqueeze(0),  # [1,C,H,W]
                    depths[i].unsqueeze(0),  # [1,C,H,W]
                    depths[i - 1].unsqueeze(0),  # [1,C,H,W]
                    mvecs[i].unsqueeze(0),  # [1,2,H,W]
                    # refs[i - 1].unsqueeze(0)
                )
            conv_end.record()
            torch.cuda.synchronize()  # 等待事件完成
            conv_time_ms = conv_start.elapsed_time(conv_end) / 200
            total_time += conv_time_ms
            # 拆分合并的输出
            # time_mask = combined_output[:, 0:1]  # [1,1,H,W]
            time_mask_d = combined_output[:, 0:1]  # [1,1,H,W]
            time_mask_n = combined_output[:, 1:2]  # [1,1,H,W]
            time_mask_a = combined_output[:, 2:5]  # [1,3,H,W]
            # warp_color = combined_output[:, 5:8]


            print(f"Time: {conv_time_ms:.7f} ms\n")


        # 保存结果
        # mask_np = time_mask.squeeze(0).permute(1, 2, 0). cpu().numpy()  # 转回[H,W,C]
        mask_np_n = time_mask_n.squeeze(0).permute(1, 2, 0).cpu().numpy()
        mask_np_a = time_mask_a.squeeze(0).permute(1, 2, 0).cpu().numpy()
        mask_np_d = time_mask_d.squeeze(0).permute(1, 2, 0).cpu().numpy()
        # warp_np_color = warp_color.squeeze(0).permute(1, 2, 0).cpu().numpy()
        # pyexr.write(os.path.join(base_path, "time_mask", f"time_mask{i}.exr"), mask_np)
        pyexr.write(os.path.join(base_path, "time_mask", f"time_mask_n{i}.exr"), mask_np_n)
        pyexr.write(os.path.join(base_path, "time_mask", f"time_mask_a{i}.exr"), mask_np_a)
        pyexr.write(os.path.join(base_path, "time_mask", f"time_mask_d{i}.exr"), mask_np_d)
        # pyexr.write(os.path.join(base_path, "time_mask", f"warp_color{i}.exr"), warp_np_color)
        # time_masks.append(time_mask)

    # return torch.stack(time_masks)
    print(f"Total time: {total_time:.7f} seconds")


if __name__ == "__main__":
    scene_name = "classroom"  # 替换为你的场景名

    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    compute_all_time_masks(scene_name, device)
    # print(f"Generated {len(time_masks)} time masks with shape {time_masks.shape}")