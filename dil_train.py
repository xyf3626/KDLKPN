import os
import numpy as np
import pyexr

import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter

from skimage.metrics import structural_similarity
from skimage.metrics import peak_signal_noise_ratio

from dataset5 import DataBase, BMFRFullResAlDataset
import dil_net
import time
import torch.nn.functional as F
import random

def set_seed(seed=18):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)


def BMFRGammaCorrection(img):
    if isinstance(img, np.ndarray):
        return np.clip(np.power(np.maximum(img, 0.0), 0.454545), 0.0, 1.0)
    elif isinstance(img, torch.Tensor):
        return torch.pow(torch.clamp(img, min=0.0, max=1.0), 0.454545)


def ComputeMetrics(truth_img, test_img):
    truth_img = BMFRGammaCorrection(truth_img)
    test_img = BMFRGammaCorrection(test_img)

    SSIM = structural_similarity(truth_img, test_img, channel_axis=-1, data_range=1.0)
    PSNR = peak_signal_noise_ratio(truth_img, test_img)
    return SSIM, PSNR

class SMAPELoss(nn.Module):
    def __init__(self, eps=0.01):
        super(SMAPELoss, self).__init__()
        self.eps = eps

    def forward(self, outputs, targets):

        # 首先检查输入
        if torch.isnan(outputs).any() or torch.isinf(outputs).any():
            print(f"警告: 模型输出包含异常值 - NaN: {torch.isnan(outputs).any()}, Inf: {torch.isinf(outputs).any()}")
            outputs = torch.nan_to_num(outputs, nan=0.0, posinf=1e6, neginf=-1e6)

        if torch.isnan(targets).any() or torch.isinf(targets).any():
            print(f"警告: 目标值包含异常值 - NaN: {torch.isnan(targets).any()}, Inf: {torch.isinf(targets).any()}")
            targets = torch.nan_to_num(targets, nan=0.0, posinf=1e6, neginf=-1e6)

        # 添加更严格的数值稳定性处理
        denominator = torch.abs(outputs) + torch.abs(targets) + self.eps

        # 检查分母是否包含异常值
        if torch.isnan(denominator).any() or torch.isinf(denominator).any():
            print("警告: 损失函数分母包含 NaN 或 Inf")
            denominator = torch.clamp(denominator, min=self.eps)

        loss = torch.mean(torch.abs(outputs - targets) / denominator)

        # denominator = outputs
        # loss = torch.mean(torch.abs(outputs - targets) / (denominator.abs() + targets.abs() + self.eps))
        # 检查损失值
        if torch.isnan(loss) or torch.isinf(loss):
            print(f"警告: 损失值为 NaN 或 Inf: {loss}")
            loss = torch.tensor(0.1, device=loss.device, requires_grad=True)
        return loss
#
# class SpaceToDepth(nn.Module):
#     def __init__(self, block_size=2):
#         super().__init__()
#         self.bs = block_size
#
#     def forward(self, x):
#         B, C, H, W = x.shape
#         bs = self.bs
#         assert H % bs == 0 and W % bs == 0
#         x = x.view(B, C, H//bs, bs, W//bs, bs)
#         x = x.permute(0, 1, 3, 5, 2, 4).contiguous()
#         return x.view(B, C*bs*bs, H//bs, W//bs)

class KnowledgeDistillationLoss(nn.Module):
    def __init__(self, initial_alpha=0.7, temperature=3.0, feature_weights=[0.3, 0.3, 0.4],warmup_epochs=150):
        super().__init__()
        self.initial_alpha = initial_alpha
        self.temperature = temperature
        self.feature_weights = feature_weights
        self.mse_loss = nn.MSELoss()
        self.smape_loss = SMAPELoss()
        self.kl_loss = nn.KLDivLoss(reduction='batchmean')
        self.warmup_epochs = warmup_epochs
        self.cos_sim = nn.CosineSimilarity(dim=1)  # 添加余弦相似度
        # self.s2d = SpaceToDepth(2)
        # self.kd_adapters = nn.ModuleList([
        #     nn.Conv2d(20 * 4, 10, kernel_size=1, bias=False),  # Student layer 1
        #     nn.Conv2d(20 * 4, 10, kernel_size=1, bias=False),  # Student layer 2
        #     nn.Conv2d(12 * 4, 12, kernel_size=1, bias=False),  # Student layer 3
        # ])

    def adjust_weights(self, epoch):
        """根据训练阶段调整权重"""
        # 初始阶段更依赖教师，后期更依赖真实标签
        # if epoch < self.warmup_epochs:
        #     alpha = self.initial_alpha
        # elif epoch % 100 == 0:
        #     # 线性衰减
        #     progress = (epoch - self.warmup_epochs) / (500 - self.warmup_epochs)
        #     alpha = self.initial_alpha * (1 - progress * 0.5)  # 衰减到一半
        """周期性调整 - 每50轮评估并调整"""
        # 基础alpha
        base_alpha = self.initial_alpha

        # 每50轮衰减一次，但根据训练状态动态调整
        decay_interval = 50
        decay_factor = 0.8  # 每次衰减到80%

        # 计算衰减次数
        decay_steps = max(0, (epoch - self.warmup_epochs) // decay_interval)

        alpha = base_alpha * (decay_factor ** decay_steps)

        # 设置最小alpha值
        min_alpha = 0.1
        return max(alpha, min_alpha)

        # if epoch > self.warmup_epochs:
        #     alpha = 0
        # else:
        #     alpha = self.initial_alpha
        # return alpha

    def calculate_feature_special_loss(self, student_features, teacher_features):
        """
        计算特征损失，教师有9层，学生有3层
        新的对应关系：
        - 学生第1层: 对应教师第4层
        - 学生第2层: 对应教师第8层
        - 学生第3层（输出层前）: 对应教师第9层（最终输出层前）
        """
        feature_loss = 0.0

        # 检查特征数量
        if len(student_features) < 3:
            print(f"警告: 学生特征数量不足 - 期望3，实际{len(student_features)}")
            return torch.tensor(0.0, device=student_features[0].device)

        if len(teacher_features) < 9:
            print(f"警告: 教师特征数量不足 - 期望9，实际{len(teacher_features)}")
            return torch.tensor(0.0, device=student_features[0].device)

        # ========== 学生第1层 <- 教师第4层（索引3） ==========
        # 获取教师第4层特征（索引3对应第4层）
        if 3 < len(teacher_features):
            teacher_layer_4 = teacher_features[3]
            # 尺寸适配
            if teacher_layer_4.shape[2:] != student_features[0].shape[2:]:
                # print(f"  尺寸适配: {teacher_layer_4.shape[2:]} -> {student_features[0].shape[2:]}")
                teacher_layer_4 = F.adaptive_avg_pool2d(teacher_layer_4, student_features[0].shape[2:])

            # 通道数适配
            if teacher_layer_4.shape[1] != student_features[0].shape[1]:
                # print(f"  通道适配: {teacher_layer_4.shape[1]} -> {student_features[0].shape[1]}")
                if teacher_layer_4.shape[1] > student_features[0].shape[1]:
                    teacher_layer_4 = teacher_layer_4[:, :student_features[0].shape[1], :, :]
                else:
                    padding = torch.zeros(
                        teacher_layer_4.shape[0],
                        student_features[0].shape[1] - teacher_layer_4.shape[1],
                        teacher_layer_4.shape[2],
                        teacher_layer_4.shape[3],
                        device=teacher_layer_4.device
                    )
                    teacher_layer_4 = torch.cat([teacher_layer_4, padding], dim=1)

            # 计算MSE损失
            loss_mse_1 = self.mse_loss(student_features[0], teacher_layer_4.detach())

            # 计算余弦相似度
            student_flat = student_features[0].flatten(start_dim=1)
            teacher_flat = teacher_layer_4.detach().flatten(start_dim=1)
            cos_sim_1 = self.cos_sim(student_flat, teacher_flat).mean()
            cos_loss_1 = 1 - cos_sim_1

            layer1_loss = 0.7 * loss_mse_1 + 0.3 * cos_loss_1
            feature_loss += self.feature_weights[0] * layer1_loss

        # ========== 学生第2层 <- 教师第8层（索引7） ==========
        if len(student_features) > 1 and 7 < len(teacher_features):
            # 获取教师第8层特征（索引7对应第8层）
            teacher_layer_8 = teacher_features[7]

            # 尺寸适配
            if teacher_layer_8.shape[2:] != student_features[1].shape[2:]:
                # print(f"  尺寸适配: {teacher_layer_8.shape[2:]} -> {student_features[1].shape[2:]}")
                teacher_layer_8 = F.adaptive_avg_pool2d(teacher_layer_8, student_features[1].shape[2:])

            # 通道数适配
            if teacher_layer_8.shape[1] != student_features[1].shape[1]:
                # print(f"  通道适配: {teacher_layer_8.shape[1]} -> {student_features[1].shape[1]}")
                if teacher_layer_8.shape[1] > student_features[1].shape[1]:
                    teacher_layer_8 = teacher_layer_8[:, :student_features[1].shape[1], :, :]
                else:
                    padding = torch.zeros(
                        teacher_layer_8.shape[0],
                        student_features[1].shape[1] - teacher_layer_8.shape[1],
                        teacher_layer_8.shape[2],
                        teacher_layer_8.shape[3],
                        device=teacher_layer_8.device
                    )
                    teacher_layer_8 = torch.cat([teacher_layer_8, padding], dim=1)

            # 计算损失
            loss_mse_2 = self.mse_loss(student_features[1], teacher_layer_8.detach())

            student_flat = student_features[1].flatten(start_dim=1)
            teacher_flat = teacher_layer_8.detach().flatten(start_dim=1)
            cos_sim_2 = self.cos_sim(student_flat, teacher_flat).mean()
            cos_loss_2 = 1 - cos_sim_2

            layer2_loss = 0.7 * loss_mse_2 + 0.3 * cos_loss_2
            feature_loss += self.feature_weights[1] * layer2_loss
        # ========== 学生第3层 <- 教师第9层（索引8，输出层前） ==========
        if len(student_features) > 2 and 8 < len(teacher_features):
            # 获取教师第9层特征（索引8对应第9层，最终输出层前）
            teacher_layer_9 = teacher_features[8]

            # 尺寸适配
            if teacher_layer_9.shape[2:] != student_features[2].shape[2:]:
                # print(f"  尺寸适配: {teacher_layer_9.shape[2:]} -> {student_features[2].shape[2:]}")
                teacher_layer_9 = F.adaptive_avg_pool2d(teacher_layer_9, student_features[2].shape[2:])

            # 通道数适配
            if teacher_layer_9.shape[1] != student_features[2].shape[1]:
                # print(f"  通道适配: {teacher_layer_9.shape[1]} -> {student_features[2].shape[1]}")
                if teacher_layer_9.shape[1] > student_features[2].shape[1]:
                    teacher_layer_9 = teacher_layer_9[:, :student_features[2].shape[1], :, :]
                else:
                    padding = torch.zeros(
                        teacher_layer_9.shape[0],
                        student_features[2].shape[1] - teacher_layer_9.shape[1],
                        teacher_layer_9.shape[2],
                        teacher_layer_9.shape[3],
                        device=teacher_layer_9.device
                    )
                    teacher_layer_9 = torch.cat([teacher_layer_9, padding], dim=1)

            # 计算损失
            loss_mse_3 = self.mse_loss(student_features[2], teacher_layer_9.detach())

            student_flat = student_features[2].flatten(start_dim=1)
            teacher_flat = teacher_layer_9.detach().flatten(start_dim=1)
            cos_sim_3 = self.cos_sim(student_flat, teacher_flat).mean()
            cos_loss_3 = 1 - cos_sim_3

            layer3_loss = 0.6 * loss_mse_3 + 0.4 * cos_loss_3
            feature_loss += self.feature_weights[2] * layer3_loss

        return feature_loss

    def calculate_feature_loss(self, student_features, teacher_features):
        """
        计算特征损失，教师有9层，学生有3层
        新的对应关系：
        - 学生第1层: 对应教师第1-4层（前4层）
        - 学生第2层: 对应教师第5-8层（后4层）
        - 学生第3层（输出）: 对应教师第9层（最终输出层）
        """
        feature_loss = 0.0

        # 检查特征数量
        if len(student_features) < 3 or len(teacher_features) < 9:
            print(f"警告: 特征数量不足 - 学生: {len(student_features)}, 教师: {len(teacher_features)}")
            return torch.tensor(0.0, device=student_features[0].device)
        # ========== 学生第1层 <- 教师第1-4层 ==========
        # 教师特征索引: 0-3（对应第1-4层）
        teacher_layers_1_4 = teacher_features[0:4]  # 第1-4层

        # 适配尺寸并取平均
        teacher_feat_avg = None
        for tf in teacher_layers_1_4:
            # 适配到学生特征尺寸
            if tf.shape[2:] != student_features[0].shape[2:]:
                tf = F.adaptive_avg_pool2d(tf, student_features[0].shape[2:])

            # 适配通道数
            if tf.shape[1] != student_features[0].shape[1]:
                if tf.shape[1] > student_features[0].shape[1]:
                    tf = tf[:, :student_features[0].shape[1], :, :]
                else:
                    padding = torch.zeros(
                        tf.shape[0],
                        student_features[0].shape[1] - tf.shape[1],
                        tf.shape[2],
                        tf.shape[3],
                        device=tf.device
                    )
                    tf = torch.cat([tf, padding], dim=1)

            if teacher_feat_avg is None:
                teacher_feat_avg = tf
            else:
                teacher_feat_avg = teacher_feat_avg + tf

        teacher_feat_avg = teacher_feat_avg / len(teacher_layers_1_4)

        # 计算损失
        loss_mse_1 = self.mse_loss(student_features[0], teacher_feat_avg.detach())

        # 计算余弦相似度（展平后）
        student_flat = student_features[0].flatten(start_dim=1)
        teacher_flat = teacher_feat_avg.detach().flatten(start_dim=1)
        cos_sim_1 = self.cos_sim(student_flat, teacher_flat).mean()
        cos_loss_1 = 1 - cos_sim_1

        layer1_loss = 0.7 * loss_mse_1 + 0.3 * cos_loss_1
        feature_loss += self.feature_weights[0] * layer1_loss

        # ========== 学生第2层 <- 教师第5-8层 ==========
        # 教师特征索引: 4-7（对应第5-8层）
        teacher_layers_5_8 = teacher_features[4:8]  # 第5-8层

        teacher_feat_avg = None
        for tf in teacher_layers_5_8:
            # 适配尺寸
            if tf.shape[2:] != student_features[1].shape[2:]:
                tf = F.adaptive_avg_pool2d(tf, student_features[1].shape[2:])

            # 适配通道数
            if tf.shape[1] != student_features[1].shape[1]:
                if tf.shape[1] > student_features[1].shape[1]:
                    tf = tf[:, :student_features[1].shape[1], :, :]
                else:
                    padding = torch.zeros(
                        tf.shape[0],
                        student_features[1].shape[1] - tf.shape[1],
                        tf.shape[2],
                        tf.shape[3],
                        device=tf.device
                    )
                    tf = torch.cat([tf, padding], dim=1)

            if teacher_feat_avg is None:
                teacher_feat_avg = tf
            else:
                teacher_feat_avg = teacher_feat_avg + tf

        teacher_feat_avg = teacher_feat_avg / len(teacher_layers_5_8)

        # 计算损失
        loss_mse_2 = self.mse_loss(student_features[1], teacher_feat_avg.detach())

        student_flat = student_features[1].flatten(start_dim=1)
        teacher_flat = teacher_feat_avg.detach().flatten(start_dim=1)
        cos_sim_2 = self.cos_sim(student_flat, teacher_flat).mean()
        cos_loss_2 = 1 - cos_sim_2

        layer2_loss = 0.7 * loss_mse_2 + 0.3 * cos_loss_2
        feature_loss += self.feature_weights[1] * layer2_loss
        # ========== 学生第3层 <- 教师第9层（输出层） ==========
        # 教师特征索引: 8（对应第9层 - 最终输出层前）
        if len(teacher_features) >= 9:
            teacher_final_layer = teacher_features[8]  # 第9层

            # 注意：教师第9层是输出层前的特征，不是最终输出
            # 可能需要适配通道数
            if teacher_final_layer.shape[1] != student_features[2].shape[1]:
                if teacher_final_layer.shape[1] > student_features[2].shape[1]:
                    teacher_final_layer = teacher_final_layer[:, :student_features[2].shape[1], :, :]
                else:
                    padding = torch.zeros(
                        teacher_final_layer.shape[0],
                        student_features[2].shape[1] - teacher_final_layer.shape[1],
                        teacher_final_layer.shape[2],
                        teacher_final_layer.shape[3],
                        device=teacher_final_layer.device
                    )
                    teacher_final_layer = torch.cat([teacher_final_layer, padding], dim=1)

            # 计算损失
            loss_mse_3 = self.mse_loss(student_features[2], teacher_final_layer.detach())

            student_flat = student_features[2].flatten(start_dim=1)
            teacher_flat = teacher_final_layer.detach().flatten(start_dim=1)
            cos_sim_3 = self.cos_sim(student_flat, teacher_flat).mean()
            cos_loss_3 = 1 - cos_sim_3

            layer3_loss = 0.6 * loss_mse_3 + 0.4 * cos_loss_3
            feature_loss += self.feature_weights[2] * layer3_loss
        return feature_loss

    # def calculate_feature_loss(self, student_features, teacher_features):
    #     feature_loss = 0.0
    #
    #     # ========== Student layer 1 <- Teacher 1-4 ==========
    #     t_feats = []
    #     for tf in teacher_features[0:4]:
    #         tf = self.s2d(tf.detach())
    #         tf = self.kd_adapters[0](tf)
    #         t_feats.append(tf)
    #     teacher_feat = torch.stack(t_feats, dim=0).mean(0)
    #
    #     feature_loss += self.feature_weights[0] * self.mse_loss(
    #         student_features[0], teacher_feat
    #     )
    #
    #     # ========== Student layer 2 <- Teacher 5-8 ==========
    #     t_feats = []
    #     for tf in teacher_features[4:8]:
    #         tf = self.s2d(tf.detach())
    #         tf = self.kd_adapters[1](tf)
    #         t_feats.append(tf)
    #     teacher_feat = torch.stack(t_feats, dim=0).mean(0)
    #
    #     feature_loss += self.feature_weights[1] * self.mse_loss(
    #         student_features[1], teacher_feat
    #     )
    #
    #     # ========== Student layer 3 <- Teacher 9 ==========
    #     tf = self.s2d(teacher_features[8].detach())
    #     tf = self.kd_adapters[2](tf)
    #
    #     feature_loss += self.feature_weights[2] * self.mse_loss(
    #         student_features[2], tf
    #     )
    #
    #     return feature_loss

    # def kernel_smooth_loss(self,guidemap):
    #     # guidemap: (B, K, H, W)
    #     dx = torch.abs(guidemap[:, :, :, 1:] - guidemap[:, :, :, :-1])
    #     dy = torch.abs(guidemap[:, :, 1:, :] - guidemap[:, :, :-1, :])
    #     return (dx.mean() + dy.mean())

    def forward(self, student_output, teacher_output,student_features, teacher_features, target,epoch):
        # 任务损失（原始监督）
        task_loss = self.smape_loss(student_output, target)
        alpha = self.adjust_weights(epoch)
        # alpha = 0.5

        # 输出蒸馏（KL散度）
        # soft_teacher = torch.softmax(teacher_output / self.temperature, dim=1)
        # soft_student = torch.log_softmax(student_output / self.temperature, dim=1)
        output_distill_loss = self.smape_loss(student_output, teacher_output)
        # output_distill_loss = self.kl_loss(soft_student, soft_teacher) * (self.temperature ** 2)

        # 特征蒸馏（选择对应的层）
        # feature_loss = 0
        # # 教师有8层，学生只有3层，选择对应的层进行比较
        # teacher_layer_indices = [2, 4]  # 选择教师的第1、5、8层与学生的3层对应
        # student_layer_indices = [0, 1]
        # student_features_selected = [student_features[i] for i in student_layer_indices]  # 学生的3层特征
        # teacher_features_selected = [teacher_features[i] for i in teacher_layer_indices]

        # for i, (s_feat, t_feat) in enumerate(zip(student_features_selected, teacher_features_selected)):
        #     # 适配层尺寸（如果需要）
        #     if s_feat.shape != t_feat.shape:
        #         t_feat = nn.functional.adaptive_avg_pool2d(t_feat, s_feat.shape[2:])
        #     feature_loss += self.feature_weights[i] * self.mse_loss(s_feat, t_feat.detach())

        # 特征蒸馏损失
        # feature_loss = self.calculate_feature_loss(student_features, teacher_features)
        feature_loss = self.calculate_feature_special_loss(student_features, teacher_features)
        # kernel_smooth_loss = self.kernel_smooth_loss(guidemap)

        # 总损失
        # total_loss = (1 - alpha) * task_loss + alpha * output_distill_loss + 0.3 * feature_loss
        total_loss = (1 - alpha) * task_loss + alpha * output_distill_loss + 0.1 * feature_loss
        # total_loss = (1 - alpha) * task_loss + alpha * output_distill_loss  + 0.1 * feature_loss + 1e-4 * kernel_smooth_loss
        # print(f"Task Loss: {task_loss.item():.4f}, "
        #       f"Distill Loss: {output_distill_loss.item():.4f}, "
        #       f"Feature Loss: {feature_loss.item():.4f}")

        return total_loss, task_loss, output_distill_loss, feature_loss
        # return total_loss, task_loss, output_distill_loss, feature_loss,kernel_smooth_loss


def initialize_student_from_teacher(teacher, student):
    """
    根据层次对应关系初始化学生网络
    教师8层 -> 学生2层，采用1:4的压缩比例
    """
    teacher_state = teacher.state_dict()
    student_state = student.state_dict()

    print("教师网络权重初始化学生网络...")

    # ========== 主网络层初始化 ==========
    # 映射关系：教师每4层对应学生1层
    layer_mapping = {
        # 学生层索引: [对应的教师层索引列表]
        0: [0, 1, 2, 3],  # 学生第0层 <- 教师前4层
        1: [4, 5, 6, 7]  # 学生第1层 <- 教师后4层
    }

    # 遍历学生的每一层
    for student_layer_idx in range(2):  # 学生只有2层
        teacher_layer_indices = layer_mapping[student_layer_idx]

        # 学生层的组件
        student_components = ['conv5', 'conv3', 'conv1']

        for component in student_components:
            student_weight_key = f'layers.{student_layer_idx}.{component}.weight'
            student_bias_key = f'layers.{student_layer_idx}.{component}.bias'

            if student_weight_key not in student_state:
                continue

            # 收集对应教师层的权重
            teacher_weights = []
            teacher_biases = []

            for teacher_layer_idx in teacher_layer_indices:
                # 对于conv5，从教师的多个组件中获取（conv7权重也适用）
                teacher_conv_keys = []

                if component == 'conv5':
                    # conv5可以从conv7或conv5获取（尺寸相近）
                    teacher_conv_keys = [
                        f'layers.{teacher_layer_idx}.conv5.weight'
                    ]
                elif component == 'conv3':
                    teacher_conv_keys = [f'layers.{teacher_layer_idx}.conv3.weight']
                elif component == 'conv1':
                    teacher_conv_keys = [f'layers.{teacher_layer_idx}.conv1.weight']

                # 尝试获取教师权重
                for teacher_key in teacher_conv_keys:
                    if teacher_key in teacher_state:
                        teacher_weight = teacher_state[teacher_key]
                        # 只填充教师第0层的16通道到20通道
                        if teacher_layer_idx == 0 and teacher_weight.shape[1] == 16:
                            print(f"    → 教师第0层: 16通道 -> 20通道（填充4个零通道）")
                            # 填充4个零通道（输入通道维度）
                            teacher_weight = F.pad(teacher_weight, (0, 0, 0, 0, 0, 4))
                        teacher_weights.append(teacher_weight)
                        # 尝试获取偏置
                        bias_key = teacher_key.replace('.weight', '.bias')
                        if bias_key in teacher_state:
                            teacher_biases.append(teacher_state[bias_key])
                        break

            # 初始化学生权重
            if teacher_weights:
                # 计算平均值
                avg_weight = torch.stack(teacher_weights).mean(dim=0)
                student_state[student_weight_key] = adapt_conv_weight(
                    avg_weight, student_state[student_weight_key].shape
                )

                # 初始化偏置
                if teacher_biases and student_bias_key in student_state:
                    avg_bias = torch.stack(teacher_biases).mean(dim=0)
                    student_state[student_bias_key] = adapt_bias(
                        avg_bias, student_state[student_bias_key].shape
                    )

                print(f"初始化 {student_weight_key} <- 教师层 {teacher_layer_indices}")

    # ========== 最终输出层初始化 ==========
    # 教师输出层组件更多，需要聚合
    final_component_mapping = {
        'conv_final_5.weight': 'conv_final_5.weight',
        'conv_final_3.weight': 'conv_final_3.weight',
        'conv_final_1.weight': 'conv_final_1.weight',
    }

    for student_key, teacher_key in final_component_mapping.items():
        if student_key in student_state and teacher_key in teacher_state:
            teacher_weight = teacher_state[teacher_key]
            target_shape = student_state[student_key].shape

            # 适配形状
            adapted_weight = adapt_conv_weight(teacher_weight, target_shape)
            student_state[student_key] = adapted_weight

            # 偏置
            student_bias_key = student_key.replace('.weight', '.bias')
            teacher_bias_key = teacher_key.replace('.weight', '.bias')

            if (student_bias_key in student_state and
                    teacher_bias_key in teacher_state):
                teacher_bias = teacher_state[teacher_bias_key]
                target_bias_shape = student_state[student_bias_key].shape
                adapted_bias = adapt_bias(teacher_bias, target_bias_shape)
                student_state[student_bias_key] = adapted_bias

            print(f"初始化 {student_key} <- {teacher_key}")

    # ========== 应用初始化 ==========
    student.load_state_dict(student_state)

    # 验证初始化
    print("\n初始化完成，统计学生网络参数:")
    total_params = 0
    for name, param in student.named_parameters():
        if param.requires_grad:
            param_mean = param.data.mean().item()
            param_std = param.data.std().item()
            print(f"  {name}: mean={param_mean:.6f}, std={param_std:.6f}")
            total_params += param.numel()

    print(f"\n学生网络总参数: {total_params:,}")

    return student


def adapt_conv_weight(teacher_weight, student_shape):
    """
    适配卷积权重维度
    teacher_weight: [out_c, in_c, kH, kW]
    student_shape: 目标形状
    """
    t_out, t_in, t_kh, t_kw = teacher_weight.shape
    s_out, s_in, s_kh, s_kw = student_shape

    # 1. 适配卷积核大小（如果不同）
    if (t_kh, t_kw) != (s_kh, s_kw):
        if t_kh > s_kh or t_kw > s_kw:
            # 裁剪：取中心部分
            pad_h = (t_kh - s_kh) // 2
            pad_w = (t_kw - s_kw) // 2
            teacher_weight = teacher_weight[
                :, :,
                pad_h:pad_h + s_kh,
                pad_w:pad_w + s_kw
            ]
        else:
            # 填充：用零填充
            pad_h = (s_kh - t_kh) // 2
            pad_w = (s_kw - t_kw) // 2
            teacher_weight = F.pad(
                teacher_weight,
                (pad_w, s_kw - t_kw - pad_w, pad_h, s_kh - t_kh - pad_h)
            )

    # 2. 适配输出通道数
    if s_out > t_out:
        # 重复教师权重
        repeat_times = (s_out + t_out - 1) // t_out
        teacher_weight = teacher_weight.repeat(repeat_times, 1, 1, 1)[:s_out]
    elif s_out < t_out:
        # 截取前s_out个通道
        teacher_weight = teacher_weight[:s_out]

    # 3. 适配输入通道数
    if s_in > t_in:
        # 用零填充
        pad_in = s_in - t_in
        teacher_weight = F.pad(teacher_weight, (0, 0, 0, 0, 0, pad_in))
    elif s_in < t_in:
        # 截取前s_in个通道
        teacher_weight = teacher_weight[:, :s_in]

    return teacher_weight


def adapt_bias(teacher_bias, student_shape):
    """
    适配偏置维度
    """
    t_size = teacher_bias.shape[0]
    s_size = student_shape[0]

    if s_size > t_size:
        # 重复
        repeat_times = (s_size + t_size - 1) // t_size
        teacher_bias = teacher_bias.repeat(repeat_times)[:s_size]
    elif s_size < t_size:
        # 截取
        teacher_bias = teacher_bias[:s_size]

    return teacher_bias

def Inference(model, device, dataloader, saving_root=""):
    model.eval()
    SSIMs = []
    PSNRs = []
    total_time = 0.0
    with torch.no_grad():
        for img_idx, (inputs_crops, targets_crops) in enumerate(dataloader):
            inputs = inputs_crops.to(device, non_blocking=True)
            targets = targets_crops.to(device, non_blocking=True)

            start_time = time.time()
            outputs = model(inputs).detach()
            end_time = time.time()
            elapsed = end_time - start_time
            total_time += elapsed

            output = outputs.cpu().numpy()[0].transpose((1, 2, 0))  # BMFR
            target = targets.cpu().numpy()[0].transpose((1, 2, 0))
            SSIM, PSNR = ComputeMetrics(target, output)
            SSIMs.append(SSIM)
            PSNRs.append(PSNR)

            pyexr.write(os.path.join(saving_root, str(img_idx) + ".exr"), output)
            # print(f"Image {img_idx}: {elapsed:.4f} seconds")

    print("Test:")
    SSIM_mean = np.mean(SSIMs)
    PSNR_mean = np.mean(PSNRs)
    print("mean SSIM:", SSIM_mean)
    print("mean PSNR:", PSNR_mean)
    SSIMs.append("mean: " + str(SSIM_mean))
    PSNRs.append("mean: " + str(PSNR_mean))
    np.savetxt(os.path.join(saving_root, "ssim.txt"), SSIMs, fmt="%s")
    np.savetxt(os.path.join(saving_root, "psnr.txt"), PSNRs, fmt="%s")

    avg_time = total_time / len(dataloader)
    print(f"\nAverage reconstruction time per image: {avg_time:.4f} seconds")
    print(f"Total reconstruction time: {total_time:.4f} seconds")

    return SSIM_mean, PSNR_mean

def train_knowledge_distillation(teacher, student, train_loader, val_loader,test_loader,writer,model_saving_path, test_saving_root, epochs=250):
    # device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # 初始化模型
    torch.cuda.set_device(1)
    torch.backends.cudnn.deterministic = True  # same result for cpu and gpu
    torch.backends.cudnn.benchmark = False  # key in here: Should be False. Ture will make the training process unstable
    device = torch.device("cuda:1")

    teacher.to(device).eval()  # 教师模型固定
    student.to(device)

    optimizer = torch.optim.Adam(student.parameters(), lr=1e-4, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.5)
    criterion = KnowledgeDistillationLoss(initial_alpha=0.7, temperature=3.0).to(device)

    start_epoch = 0
    best_ssim = 0.0
    best_pnsr = 0.0

    # checkpoint_path = os.path.join(model_saving_path, "distilled_student.pt")
    # if os.path.exists(checkpoint_path):
    #     print("恢复训练")
    #     checkpoint = torch.load(checkpoint_path)
    #     student.load_state_dict(checkpoint['model_state_dict'])
    #     optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    #     start_epoch = checkpoint['epoch']
    #     # start_epoch = 399
    #     print(f"从第{start_epoch}轮继续训练")

    for epoch in range(start_epoch,epochs):
        # 训练阶段
        student.train()
        train_losses = []
        task_losses = []
        distill_losses = []
        feature_losses = []
        # kernel_smooth_losses = []

        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)

            # 教师模型推理
            with torch.no_grad():
                teacher_output, teacher_features = teacher(inputs, return_features=True)
                # teacher_output = teacher(inputs, return_features=False)

            # 学生模型推理
            # student_output, student_features,x_guidemap = student(inputs, return_features=True)
            student_output, student_features = student(inputs, return_features=True)

            # 计算蒸馏损失
            loss, task_loss, distill_loss, feature_loss = criterion(
                student_output, teacher_output, student_features, teacher_features, targets,epoch
            )
            # loss, task_loss, distill_loss,feature_loss,kernel_smooth_loss = criterion(
            #     student_output, teacher_output, student_features, teacher_features,x_guidemap,targets,epoch
            # )
            # print(f"Task Loss: {task_loss.item():.4f}, "
            #       f"Distill Loss: {distill_loss.item():.4f}")

            # 反向传播
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_losses.append(loss.item())
            task_losses.append(task_loss.item())
            distill_losses.append(distill_loss.item())
            feature_losses.append(feature_loss.item())
            # kernel_smooth_losses.append(kernel_smooth_loss.item())

        # 验证阶段
        if (epoch + 1) % 25 == 0:
            student.eval()
            val_losses = []
            SSIMs = []
            PSNRs = []
            with torch.no_grad():
                for inputs, targets in val_loader:
                    inputs, targets = inputs.to(device), targets.to(device)
                    student_output = student(inputs)
                    # loss = nn.MSELoss()(student_output, targets)
                    # loss = SMAPELoss()(student_output, targets)
                    # val_losses.append(loss.item())
                    output = student_output.cpu().numpy()
                    target = targets.cpu().numpy()
                    for i in range(output.shape[0]):
                        if np.sum(target[i]) == 0.0:
                            continue
                        SSIM, PSNR = ComputeMetrics(target[i].transpose((1, 2, 0)), output[i].transpose((1, 2, 0)))
                        SSIMs.append(SSIM)
                        PSNRs.append(PSNR)

            print("Validation:")
            SSIM_mean = np.mean(SSIMs)
            PSNR_mean = np.mean(PSNRs)
            print("mean SSIM:", SSIM_mean)
            print("mean PSNR:", PSNR_mean)
            writer.add_scalar("SSIM-val", SSIM_mean, epoch)
            writer.add_scalar("PSNR-val", PSNR_mean, epoch)
            print(f'Epoch {epoch + 1}/{epochs},  Val Loss: {np.mean(val_losses):.4f}')

            if epoch > epochs * 0.6:
                _SSIM_test, _PSNR_test = Inference(student, device,  test_loader, test_saving_root)
                writer.add_scalar("SSIM-test", _SSIM_test, epoch)
                writer.add_scalar("PSNR-test", _PSNR_test, epoch)
                torch.save({'model_state_dict': student.state_dict(), 'optimizer_state_dict': optimizer.state_dict(),'epoch': epoch},
                           os.path.join(model_saving_path, f'distilled_student_{epoch}.pt'))

        scheduler.step()

        print(f'Epoch {epoch + 1}/{epochs}, Train Loss: {np.mean(train_losses):.4f},Task Loss: {np.mean(task_losses):.4f},Distill Loss: {np.mean(distill_losses):.4f},'
              f'Feature Loss: {np.mean(feature_losses):.4f}' )
        writer.add_scalar("Loss", np.mean(train_losses), epoch)
        # writer.add_scalar("Val Loss", np.mean(val_losses), epoch)
        writer.add_scalar("Task Loss", np.mean(task_losses), epoch)
        writer.add_scalar("Distill Loss", np.mean(distill_losses), epoch)
        writer.add_scalar("Feature Loss", np.mean(feature_losses), epoch)
        # writer.add_scalar("Kernel smooth loss", np.mean(kernel_smooth_losses), epoch)
        # 保存学生模型
        torch.save({'model_state_dict': student.state_dict(),'optimizer_state_dict': optimizer.state_dict(),'epoch': epoch}, os.path.join(model_saving_path, "distilled_student.pt"))

    return student


if __name__ == "__main__":
    # 初始化模型
    torch.cuda.set_device(1)
    torch.backends.cudnn.deterministic = True  # same result for cpu and gpu
    torch.backends.cudnn.benchmark = False  # key in here: Should be False. Ture will make the training process unstable
    device = torch.device("cuda:1")

    set_seed(42)
    generator = torch.Generator()
    generator.manual_seed(42)

    batch_size = 8

    teacher_model = dil_net.TeacherNet(device, is_deployment=False).to(device)
    # 加载预训练的教师模型权重
    teacher_checkpoint_path = "checkpoints/train-teacher/classroom/model_best_474.pt"  # 根据你的实际路径修改
    if os.path.exists(teacher_checkpoint_path):
        checkpoint = torch.load(teacher_checkpoint_path, map_location=device)
        teacher_model.load_state_dict(checkpoint['model_state_dict'])
        print("成功加载预训练的教师模型")
        teacher_model.eval()  # 设置为评估模式
    else:
        print(f"警告：找不到教师模型文件 {teacher_checkpoint_path}")
        # 如果没有预训练模型，可以选择从头训练或者退出
        exit(1)

    student_model = dil_net.StudentNet720(device, is_deployment=False).to(device)


    # 加载数据
    database = DataBase(crop_size=128)
    train_dataset = BMFRFullResAlDataset(database, use_train=True)
    val_dataset = BMFRFullResAlDataset(database, use_val=True)

    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True,generator=generator)
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True,generator=generator)

    test_dataset = BMFRFullResAlDataset(database, use_test=True)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=0,
                                                  pin_memory=True,generator=generator)

    timestamp = "train-student"
    episode_name = "classroom"

    tensorboard_saving_path = os.path.join("runs", timestamp, episode_name,"3.3.f")
    model_saving_path = os.path.join("checkpoints", timestamp, episode_name,"3.3.f")
    test_saving_root = os.path.join("results", timestamp, episode_name,"3.3.f")
    for folder in [tensorboard_saving_path, model_saving_path, test_saving_root]:
        if not os.path.exists(folder):
            os.makedirs(folder)
    writer = SummaryWriter(tensorboard_saving_path)

    # 知识蒸馏训练
    distilled_student = train_knowledge_distillation(
        teacher_model, student_model,train_loader, val_loader,test_loader,writer,model_saving_path, test_saving_root, epochs=250
    )

    # 保存学生模型
    torch.save(distilled_student.state_dict(), os.path.join(model_saving_path, 'distilled_student.pth'))

    # 转换为部署模式
    # student_deploy = dil_net.StudentNet(device, is_deployment=True, model_pretrain=distilled_student)
    # torch.save({'model_state_dict': student_deploy.state_dict(),'optimizer_state_dict': optimizer.state_dict()}, os.path.join(model_saving_path, 'student_deploy.pth'))


    writer.flush()
    writer.close()