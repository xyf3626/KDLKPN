import os
import numpy as np
import pyexr

import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
import matplotlib.pyplot as plt

from skimage.metrics import structural_similarity
from skimage.metrics import peak_signal_noise_ratio

import dataset
import dil_net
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


#lr
# from torch.optim.lr_scheduler import MultiStepLR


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


class StableL1Loss(nn.Module):
    def __init__(self, eps=1e-8):
        super(StableL1Loss, self).__init__()
        self.eps = eps

    def forward(self, outputs, targets):
        # 添加数值稳定性
        diff = outputs - targets
        # 防止梯度爆炸
        diff = torch.clamp(diff, -1e6, 1e6)
        return torch.mean(torch.abs(diff) + self.eps)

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

        # 检查损失值
        if torch.isnan(loss) or torch.isinf(loss):
            print(f"警告: 损失值为 NaN 或 Inf: {loss}")
            loss = torch.tensor(0.1, device=loss.device, requires_grad=True)
        return loss


def tea_train(model, device, dataloader, optimizer, epoch, writer):
    model.train()
    losses = []
    criterion = SMAPELoss().to(device)

    for (inputs, targets) in dataloader:
        # 添加数据检查
        if torch.isnan(inputs).any() or torch.isinf(inputs).any():
            print("警告: 输入数据包含 NaN 或 Inf，跳过该批次")
            continue
        if torch.isnan(targets).any() or torch.isinf(targets).any():
            print("警告: 目标数据包含 NaN 或 Inf，跳过该批次")
            continue

        optimizer.zero_grad(set_to_none=True)
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        # 数据范围检查
        if inputs.max() > 1e5 or targets.max() > 1e5:
            print(f"警告: 数据值过大 - inputs max: {inputs.max()}, targets max: {targets.max()}")

        outputs = model(inputs)

        loss = criterion(outputs, targets)
        loss.backward()
        # 温和的梯度裁剪（关键修改）
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # 从1.0增加到5.0
        # 检查梯度
        for name, param in model.named_parameters():
            if param.grad is not None and (torch.isnan(param.grad).any()):
                print(f"警告: 参数 {name} 的梯度包含 NaN")
                param.grad[torch.isnan(param.grad)] = 0
            elif param.grad is not None and (torch.isinf(param.grad).any()) :
                print(f"警告: 参数 {name} 的梯度包含 Inf")
                param.grad[torch.isinf(param.grad)] = 0
        # 梯度裁剪
        # torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        losses.append(loss.item())

    writer.add_scalar("Loss/total_train", np.mean(losses), epoch)
    print("Epoch:",epoch," Loss:",np.mean(losses))
    return np.mean(losses)

def compute_validation_loss(model, device, dataloader):
    """计算验证集损失"""
    model.eval()
    criterion = SMAPELoss().to(device)
    losses = []

    with torch.no_grad():
        for (inputs, targets) in dataloader:
            # 数据检查
            if torch.isnan(inputs).any() or torch.isinf(inputs).any():
                print("验证集警告: 输入数据包含 NaN 或 Inf，跳过该批次")
                continue
            if torch.isnan(targets).any() or torch.isinf(targets).any():
                print("验证集警告: 目标数据包含 NaN 或 Inf，跳过该批次")
                continue

            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            outputs = model(inputs)

            # 检查输出
            if torch.isnan(outputs).any() or torch.isinf(outputs).any():
                print("验证集警告: 模型输出包含 NaN 或 Inf，跳过该批次")
                continue

            loss = criterion(outputs, targets)
            losses.append(loss.item())

    val_loss = np.mean(losses) if losses else float('inf')
    return val_loss

def Inference(model, device, dataset, dataloader, saving_root=""):
    model.eval()
    SSIMs = []
    PSNRs = []
    with torch.no_grad():
        for img_idx, (inputs_crops, targets_crops) in enumerate(dataloader):
            inputs = inputs_crops.to(device, non_blocking=True)
            targets = targets_crops.to(device, non_blocking=True)
            outputs = model(inputs).detach()

            # 检查输入数据
            if torch.isnan(inputs).any() or torch.isinf(inputs).any():
                print(f"警告: 输入数据包含 NaN 或 Inf")
                continue

            if torch.isnan(targets).any() or torch.isinf(targets).any():
                print(f"警告: 目标数据包含 NaN 或 Inf")
                continue

            if torch.isnan(outputs).any() or torch.isinf(outputs).any():
                print(f"警告: 模型输出包含 NaN 或 Inf")
                continue

            if dataset.use_val:
                output = outputs.cpu().numpy()
                target = targets.cpu().numpy()
                for i in range(output.shape[0]):
                    if np.sum(target[i]) == 0.0:
                        continue

                    SSIM, PSNR = ComputeMetrics(target[i].transpose((1, 2, 0)), output[i].transpose((1, 2, 0)))
                    SSIMs.append(SSIM)
                    PSNRs.append(PSNR)

            elif dataset.use_test:
                # batch size in test is 1
                output = outputs.cpu().numpy()[0].transpose((1, 2, 0))  # BMFR
                target = targets.cpu().numpy()[0].transpose((1, 2, 0))
                SSIM, PSNR = ComputeMetrics(target, output)
                SSIMs.append(SSIM)
                PSNRs.append(PSNR)

            if dataset.use_test:
                pyexr.write(os.path.join(saving_root, str(img_idx) + ".exr"), output)

    if dataset.use_val:
        print("Validation:")
    elif dataset.use_test:
        print("Test:")


    SSIM_mean = np.mean(SSIMs)
    PSNR_mean = np.mean(PSNRs)
    print("mean SSIM:", SSIM_mean)
    print("mean PSNR:", PSNR_mean)
    SSIMs.append("mean: " + str(SSIM_mean))
    PSNRs.append("mean: " + str(PSNR_mean))
    if dataset.use_test:
        np.savetxt(os.path.join(saving_root, "ssim.txt"), SSIMs, fmt="%s")
        np.savetxt(os.path.join(saving_root, "psnr.txt"), PSNRs, fmt="%s")

    return SSIM_mean, PSNR_mean



if __name__ == "__main__":
    # print(f"Available GPUs: {torch.cuda.device_count()}")  # 输出 GPU 数量
    # print(f"Current device: {torch.cuda.current_device()}")  # 输出当前设备索引
    torch.cuda.set_device(1)
    torch.backends.cudnn.deterministic = True  # same result for cpu and gpu
    torch.backends.cudnn.benchmark = False  # key in here: Should be False. Ture will make the training process unstable
    device = torch.device("cuda:1")
    set_seed(42)

    learning_rate = 1e-4 #BMFR
    epochs = 500
    epoch_test = 25
    batch_size = 8

    generator = torch.Generator()
    generator.manual_seed(42)

    database = dataset.DataBase()
    dataset_train = dataset.BMFRFullResAlDataset(database, use_train=True)
    dataloader_train = torch.utils.data.DataLoader(dataset_train, batch_size=batch_size, shuffle=True, num_workers=0,
                                                   pin_memory=True, generator=generator)
    dataset_val = dataset.BMFRFullResAlDataset(database, use_val=True)
    dataloader_val = torch.utils.data.DataLoader(dataset_val, batch_size=batch_size, shuffle=True, num_workers=0,
                                                 pin_memory=True, generator=generator)
    dataset_test = dataset.BMFRFullResAlDataset(database, use_test=True)
    dataloader_test = torch.utils.data.DataLoader(dataset_test, batch_size=1, shuffle=False, num_workers=0,
                                                  pin_memory=True, generator=generator)

    timestamp = "train-teacher"
    episode_name = "classroom"
    tensorboard_saving_path = os.path.join("runs", timestamp, episode_name)
    test_saving_root = os.path.join("results", timestamp, episode_name)
    model_saving_path = os.path.join("checkpoints", timestamp, episode_name)
    for folder in [tensorboard_saving_path, model_saving_path, test_saving_root]:
        if not os.path.exists(folder):
            os.makedirs(folder)

    model = dil_net.TeacherNet(device).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)

    # writer = SummaryWriter(tensorboard_saving_path)

    start_epoch = 0
    best_ssim = 0.0
    best_pnsr = 0.0
    best_loss = float('inf')
    loss_history = []

    #从断点开始训练
    # checkpoint_path = os.path.join(model_saving_path,"model.pt")
    # if os.path.exists(checkpoint_path):
    #     print("恢复训练")
    #     checkpoint = torch.load(checkpoint_path)
    #     model.load_state_dict(checkpoint['model_state_dict'])
    #     optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    #     start_epoch = checkpoint['epoch']
    #     print(f"从第{start_epoch}轮继续训练")

    writer = SummaryWriter(tensorboard_saving_path)
    for epoch in range(start_epoch, epochs):
        # Train
        loss = tea_train(model, device, dataloader_train, optimizer, epoch, writer)
        loss_history.append(loss)

        # Evaluation
        if (epoch + 1) % epoch_test == 0:

            _SSIM_val, _PSNR_val = Inference(model, device, dataset_val, dataloader_val)
            writer.add_scalar("SSIM-val", _SSIM_val, epoch)
            writer.add_scalar("PSNR-val", _PSNR_val, epoch)
            if _SSIM_val > best_ssim and _PSNR_val > best_pnsr:
                torch.save({'model_state_dict': model.state_dict(), 'optimizer_state_dict': optimizer.state_dict(),
                            'epoch': epoch},
                           os.path.join(model_saving_path, "model_best.pt"))
                best_ssim = _SSIM_val
                best_pnsr = _PSNR_val
                best_loss = loss
            if epoch > epochs * 0.8:
                _SSIM_test, _PSNR_test = Inference(model, device, dataset_test, dataloader_test, test_saving_root)
                writer.add_scalar("SSIM-test", _SSIM_test, epoch)
                writer.add_scalar("PSNR-test", _PSNR_test, epoch)
                torch.save({'model_state_dict': model.state_dict(), 'optimizer_state_dict': optimizer.state_dict(),
                            'epoch': epoch},
                           os.path.join(model_saving_path, f"model_best_{epoch}.pt"))

        torch.save(
            {'model_state_dict': model.state_dict(), 'optimizer_state_dict': optimizer.state_dict(), 'epoch': epoch},
            os.path.join(model_saving_path, "model.pt"))


    writer.flush()
    writer.close()