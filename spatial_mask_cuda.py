import os
import torch
import pyexr
import numpy as np
from tqdm import tqdm
import CUSTOM_WSKP_auto  # 编译好的CUDA扩展
import time

def extract_edges_cuda( normal_t,albedo_t, depth_t, config=None):
    """
    CUDA加速的边缘检测
    """
    conv_start = torch.cuda.Event(enable_timing=True)
    conv_end = torch.cuda.Event(enable_timing=True)
    for _ in range(2000):
        _ = CUSTOM_WSKP_auto.compute_spatial_mask( normal_t,albedo_t, depth_t)

    conv_start.record()
    # 调用CUDA函数
    for _ in range(200):
        edge_map = CUSTOM_WSKP_auto.compute_spatial_mask(normal_t,albedo_t, depth_t)
    conv_end.record()
    torch.cuda.synchronize()  # 等待事件完成
    conv_time_ms = conv_start.elapsed_time(conv_end) / 200
    print(f"Time: {conv_time_ms:.7f} ms\n")

    return edge_map.cpu().numpy(), conv_time_ms
    # 返回numpy数组

if __name__ == '__main__':
    scene_name = "classroom"
    os.makedirs(os.path.join("dataset", scene_name, "spatial_mask"), exist_ok=True)

    normals = []
    depths = []
    albedos = []

    # 在主循环中使用
    for i in tqdm(range(60)):
        normals.append(pyexr.read(os.path.join("dataset", scene_name, "inputs", "shading_normal" + str(i) + ".exr")))
        depths.append(pyexr.read(os.path.join("dataset", scene_name, "depth", "depth" + str(i) + ".exr")))
        albedos.append(pyexr.read(os.path.join("dataset", scene_name, "inputs", "albedo" + str(i) + ".exr")))

    H, W = albedos[0].shape[:2]
    spatial_masks = np.zeros((60, H, W))
    total_time = 0.0

    for i in tqdm(range(60)):

        albedo = albedos[i]
        depth = depths[i]
        normal = normals[i]

        # 转换为torch张量并确保在GPU上
        albedo_t = torch.from_numpy(albedo).float().permute(2, 0, 1).contiguous().cuda()  # [C,H,W]
        depth_t = torch.from_numpy(depth).float().permute(2, 0, 1).contiguous().cuda()  # [C,H,W]
        normal_t = torch.from_numpy(normal).float().permute(2, 0, 1).contiguous().cuda()  # [C,H,W]
        spatial_masks[i],conv_time_ms = extract_edges_cuda( normal_t,albedo_t, depth_t)
        total_time += conv_time_ms

        # 保存结果
        pyexr.write(os.path.join("dataset", scene_name, "spatial_mask_full", f"spatial_mask_{i}.exr"),spatial_masks[i].astype(np.float32))

    print(f"Total time: {total_time:.7f} seconds")