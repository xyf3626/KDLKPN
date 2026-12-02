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

#此代码专门针对420p的basedepth=8的模型进行微调：在已经训练好的basedepth=14的模型权重的基础上进行微调训练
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

    def adjust_weights(self, epoch):
        """根据训练阶段调整权重"""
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

    def forward(self, student_output, teacher_output,student_features, teacher_features,  target,epoch):
        # 任务损失（原始监督）
        task_loss = self.smape_loss(student_output, target)

        output_distill_loss = self.smape_loss(student_output, teacher_output)

        total_loss = 0.6 * task_loss + 0.3 * output_distill_loss

        return total_loss, task_loss, output_distill_loss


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
    # 初始化模型
    torch.cuda.set_device(1)
    torch.backends.cudnn.deterministic = True  # same result for cpu and gpu
    torch.backends.cudnn.benchmark = False  # key in here: Should be False. Ture will make the training process unstable
    device = torch.device("cuda:1")

    teacher.to(device).eval()  # 教师模型固定
    student.to(device)

    optimizer = torch.optim.Adam(student.parameters(), lr=2e-5, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.5)
    criterion = KnowledgeDistillationLoss(initial_alpha=0.7, temperature=3.0).to(device)

    start_epoch = 0

    checkpoint_path = os.path.join(model_saving_path, "distilled_student.pt")
    if os.path.exists(checkpoint_path):
        print("恢复训练")
        checkpoint = torch.load(checkpoint_path)
        student.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch']
        # start_epoch = 399
        print(f"从第{start_epoch}轮继续训练")

    for epoch in range(start_epoch,epochs):

        # 训练阶段
        student.train()
        train_losses = []
        task_losses = []
        distill_losses = []
        # feature_losses = []

        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            # 教师模型推理
            with torch.no_grad():
                teacher_output, teacher_features = teacher(inputs, return_features=True)

            # 学生模型推理
            student_output, student_features = student(inputs, return_features=True)

            # 计算蒸馏损失
            loss, task_loss, distill_loss = criterion(
                student_output, teacher_output, student_features, teacher_features, targets, epoch
            )

            # 反向传播
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_losses.append(loss.item())
            task_losses.append(task_loss.item())
            distill_losses.append(distill_loss.item())

        # 验证阶段
        if (epoch + 1) % 5 == 0:
            student.eval()
            val_losses = []
            SSIMs = []
            PSNRs = []
            with torch.no_grad():
                for inputs, targets in val_loader:
                    inputs, targets = inputs.to(device), targets.to(device)
                    student_output = student(inputs)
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

            if epoch > epochs * 0.2:
                _SSIM_test, _PSNR_test = Inference(student, device,  test_loader, test_saving_root)
                writer.add_scalar("SSIM-test", _SSIM_test, epoch)
                writer.add_scalar("PSNR-test", _PSNR_test, epoch)
                torch.save({'model_state_dict': student.state_dict(), 'optimizer_state_dict': optimizer.state_dict(),'epoch': epoch},
                           os.path.join(model_saving_path, f'distilled_student_{epoch}.pt'))

        scheduler.step()

        print(
            f'Epoch {epoch + 1}/{epochs}, Train Loss: {np.mean(train_losses):.4f},Task Loss: {np.mean(task_losses):.4f},Distill Loss: {np.mean(distill_losses):.4f}')
        writer.add_scalar("Loss", np.mean(train_losses), epoch)
        writer.add_scalar("Task Loss", np.mean(task_losses), epoch)
        writer.add_scalar("Distill Loss", np.mean(distill_losses), epoch)
        # 保存学生模型
        torch.save({'model_state_dict': student.state_dict(),'optimizer_state_dict': optimizer.state_dict(),'epoch': epoch}, os.path.join(model_saving_path, "distilled_student.pt"))

    return student

def load_depth_shrink_state_dict(student_model, teacher_state_dict, new_depth):
    student_state = student_model.state_dict()
    new_state = {}

    for k, v in student_state.items():
        if k not in teacher_state_dict:
            # 新结构中有，旧模型没有（极少）
            new_state[k] = v
            continue

        old_v = teacher_state_dict[k]

        if old_v.shape == v.shape:
            new_state[k] = old_v
        else:
            # 只处理 conv weight / bias
            if old_v.ndim == 4:  # Conv weight
                # out_channels 裁剪
                oc = min(v.shape[0], old_v.shape[0])
                ic = min(v.shape[1], old_v.shape[1])
                new_state[k] = old_v[:oc, :ic, :, :]
            elif old_v.ndim == 1:  # bias
                c = min(v.shape[0], old_v.shape[0])
                new_state[k] = old_v[:c]
            else:
                new_state[k] = v  # fallback

    student_model.load_state_dict(new_state, strict=False)


if __name__ == "__main__":
    # 初始化模型
    torch.cuda.set_device(2)
    torch.backends.cudnn.deterministic = True  # same result for cpu and gpu
    torch.backends.cudnn.benchmark = False  # key in here: Should be False. Ture will make the training process unstable
    device = torch.device("cuda:2")

    batch_size = 8

    teacher_model = dil_net.TeacherNet(device, is_deployment=False).to(device)
    # 加载预训练的教师模型权重
    teacher_checkpoint_path = "checkpoints/train-teacher2/classroom/5.9.m10ccc/model_best_474.pt"  # 根据你的实际路径修改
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
    ckpt = torch.load("checkpoints/train-dil/classroom/3.3.f/distilled_student.pt")

    load_depth_shrink_state_dict(student_model,ckpt["model_state_dict"],new_depth=8)

    # 加载数据
    database = DataBase(crop_size=128)
    train_dataset = BMFRFullResAlDataset(database, use_train=True)
    val_dataset = BMFRFullResAlDataset(database, use_val=True)

    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)

    test_dataset = BMFRFullResAlDataset(database, use_test=True)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=0,
                                                  pin_memory=True)

    # 先训练教师模型（如果还没有预训练）
    timestamp = "train-student"
    episode_name = "classroom"
    tensorboard_saving_path = os.path.join("runs", timestamp, episode_name,"3.3.f.420p")
    model_saving_path = os.path.join("checkpoints", timestamp, episode_name,"3.3.f.420p")
    test_saving_root = os.path.join("results", timestamp, episode_name,"3.3.f.420p")
    for folder in [tensorboard_saving_path, model_saving_path, test_saving_root]:
        if not os.path.exists(folder):
            os.makedirs(folder)
    writer = SummaryWriter(tensorboard_saving_path)

    # 知识蒸馏训练
    distilled_student = train_knowledge_distillation(
        teacher_model, student_model,train_loader, val_loader,test_loader,writer,model_saving_path, test_saving_root, epochs=80
    )

    # 保存学生模型
    torch.save(distilled_student.state_dict(), os.path.join(model_saving_path, 'distilled_student.pth'))


    writer.flush()
    writer.close()