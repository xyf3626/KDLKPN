import numpy as np
import os
from tqdm import tqdm
import pyexr
import re

#此代码用于生成depth通道
scene_names = ["sponza", "classroom", "living-room", "san-miguel", "sponza-glossy", "sponza-moving-light"]
scene_name = scene_names[0]
camera_matrices = np.zeros((60, 4, 4))
with open(os.path.join("dataset", "cameras", scene_name + ".h"), "r") as file:
    camera_idx = 0
    row_idx = 0
    for line in file.readlines():
        floats = re.findall(r'-?\d+.\d+', line)
        if len(floats) > 0:
            camera_matrices[camera_idx, row_idx] = np.array(floats, dtype=np.float32)
            row_idx += 1
        if row_idx == 4:
            camera_idx += 1
            row_idx = 0

world_positions = []
for i in tqdm(range(60)):
    world_positions.append(
        pyexr.read(os.path.join("dataset", scene_name, "inputs", "world_position" + str(i) + ".exr")))
H, W = world_positions[0].shape[:2]

depth_buffers = []
world_position = np.ones(4)
# for i in tqdm(range(60)):
for i in range(60):
    depth_buffer = np.zeros((H, W, 1))
    for h_i in range(H):
        for w_i in range(W):
            world_position[:3] = world_positions[i][h_i, w_i]
            depth_buffer[h_i, w_i] = np.dot(world_position, camera_matrices[i][:, 2]) / np.dot(world_position,
                                                                                               camera_matrices[i][:, 3])

    print(i, depth_buffer.max(), depth_buffer.min())
    depth_buffer = (depth_buffer - depth_buffer.min()) / (depth_buffer.max() - depth_buffer.min())
    depth_buffers.append(np.concatenate((depth_buffer, depth_buffer, depth_buffer), axis=2))
    pyexr.write(os.path.join("dataset", scene_name, "depth", "depth" + str(i) + ".exr"), depth_buffers[i])
