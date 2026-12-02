import os
# os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
import numpy as np
import pyexr
import torch
import torch.nn as nn
import torch.onnx
import onnx
import time

from skimage.metrics import structural_similarity, peak_signal_noise_ratio

import dataset
import dataset3
import dil_net
import CUSTOM_WSKP_auto
import torch
import sys
import tensorrt as trt
import common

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

#Step 1: export to onnx
def export_to_onnx(model,device, input_shape=(1, 16, 720, 1280),onnx_path=""):
    """导出PyTorch模型到ONNX格式"""
    print(f"Exporting model to ONNX: {onnx_path}")

    # 创建示例输入
    dummy_input = torch.randn(input_shape).to(device)

    # 导出模型（只导出卷积部分）
    model.eval()
    with torch.no_grad():
        # 定义只包含卷积部分的前向函数
        class ConvOnlyModel(nn.Module):
            def __init__(self, original_model):
                super().__init__()
                self.original_model = original_model

            def forward(self, x):
                # 前处理
                x_irradiance = x[:, 0:3]
                x_albedo = x[:, 3:6]
                x_inputs = torch.cat((BMFRGammaCorrection(x_irradiance * x_albedo),
                                      x[:, 3:]), axis=1)

                # 卷积部分
                x1_out = self.original_model.lrelu1(self.original_model.conv1(x_inputs))
                x2_out = self.original_model.lrelu2(self.original_model.conv2(x1_out))
                x_final_out = self.original_model.conv_final(x2_out)

                return x_final_out

        # 创建只包含卷积的模型
        conv_model = ConvOnlyModel(model)
        conv_model.eval()

        # 导出到ONNX
        torch.onnx.export(
            conv_model,
            dummy_input,
            onnx_path,
            export_params=True,
            opset_version=12,
            do_constant_folding=True,
            input_names=['input'],
            output_names=['output'],
            # dynamic_axes={
            #     'input': {0: 'batch_size', 2: 'height', 3: 'width'},
            #     'output': {0: 'batch_size', 2: 'height', 3: 'width'}
            # },
            verbose=False
        )

    print(f"ONNX model exported successfully")

def force_fp16_layers(network):
    """
    强制指定对数值敏感层使用 FP16
    """
    for i in range(network.num_layers):
        layer = network.get_layer(i)
        name = layer.name.lower()

        # ===== 强烈建议 FP16 的层 =====
        if (
            "conv_final" in name or
            "softmax" in name or
            "exp" in name or
            "pow" in name or
            "sigmoid" in name or
            "guidemap" in name or
            "alpha" in name
        ):
            layer.precision = trt.DataType.HALF
            for j in range(layer.num_outputs):
                layer.set_output_type(j, trt.DataType.HALF)

        # ===== 可选：WSKP 前的 reshape / elementwise =====
        if layer.type in (
            trt.LayerType.ELEMENTWISE,
            trt.LayerType.UNARY,
            trt.LayerType.SHUFFLE,
        ):
            layer.precision = trt.DataType.HALF
            for j in range(layer.num_outputs):
                layer.set_output_type(j, trt.DataType.HALF)

#Step 2: create Tensor RT engine
def build_int8_engine(calibration_data,device,onnx_model_path = "",engine_path = ""):
    # 创建 TensorRT logger
    logger = trt.Logger(trt.Logger.WARNING)

    # 创建 TensorRT 推理构建器
    builder = trt.Builder(logger)
    network = builder.create_network(flags=1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))

    # 解析 ONNX 模型
    onnx_parser = trt.OnnxParser(network, logger)
    with open(onnx_model_path, 'rb') as f:
        onnx_model = f.read()
        if not onnx_parser.parse(onnx_model):
            for error in range(onnx_parser.num_errors):
                print(onnx_parser.get_error(error))
            exit(1)

    force_fp16_layers(network)

    # 正确写法：创建builder_config，所有配置都在config里设置！
    config = builder.create_builder_config()
    # 1. 是否开启INT8量化模式，不开启直接注释
    config.set_flag(trt.BuilderFlag.INT8)
    # 2. 绑定校准器（核心）
    config.int8_calibrator = MyCalibrator(calibration_data,device, batch_size=1)
    # 3. 推荐开启FP16混合精度（对你的StudentNet极致友好，精度损失＜0.5%）
    config.set_flag(trt.BuilderFlag.FP16)
    # 4. 设置显存上限：防止显存溢出，1<<30=1GB，你的模型足够用；2080Ti/4060可以设1<<32=4GB
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)

    # 创建并序列化 TensorRT 引擎
    serialized_engine = builder.build_serialized_network(network, config)
    if serialized_engine is None:
        print("Failed to build engine")
        return None

    # 保存引擎
    with open(engine_path, "wb") as f:
        f.write(serialized_engine)

    # 创建可执行的runtime引擎
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(serialized_engine)
    return engine

# 自定义校准器
class MyCalibrator(trt.IInt8Calibrator):
    def __init__(self, calibration_data,device, batch_size):
        super().__init__()
        self.calibration_data = []
        # 转换校准数据为GPU上的torch张量（核心修复：统一数据类型）
        for data in calibration_data:
            tensor = torch.from_numpy(data).to(device).contiguous()
            self.calibration_data.append(tensor)
        self.batch_size = batch_size
        self.current_index = 0
        self.device = device
        # self.calib_cache_path = 'tensor_rt_export/classroom/calibration_cache_720p.bin'
        self.calib_cache_path = 'tensor_rt_export/sponza-glossy/calibration_cache.bin'
        # 修复BUG1: 必须创建GPU显存缓冲区，TensorRT校准器要求传入GPU指针，不能传CPU数据
        self.input_shape = self.calibration_data[0].shape  # [1,16,720,1080] 你的模型输入维度
        self.n_bytes = self.calibration_data[0].nbytes  # 单张输入的字节数
        # 创建连续的GPU张量缓冲区，避免显存碎片
        self.device_input = torch.empty(size=self.input_shape, dtype=torch.float32, device=self.device).contiguous()
        # 获取GPU显存地址指针，给TensorRT读取
        self.d_input_ptr = self.device_input.data_ptr()

    def get_batch_size(self):
        return self.batch_size

    def get_batch(self, names):
        if self.current_index + self.batch_size > len(self.calibration_data):
            return None  # 数据读完，返回None终止校准

            # 取当前batch的校准数据
        batch_data = self.calibration_data[self.current_index: self.current_index + self.batch_size]
        # 拼接成[batch,16,H,W] 并拷贝到GPU缓冲区
        batch_tensor = torch.cat(batch_data, dim=0).to(self.device)
        self.device_input.copy_(batch_tensor)

        # 指针后移
        self.current_index += self.batch_size
        # 返回：GPU指针的列表，必须是int类型
        return [int(self.d_input_ptr)]

    def read_calibration_cache(self):
        # 如果你之前保存了校准缓存文件，可以在此读取
        """读取校准缓存，避免每次重新校准，提速"""
        if os.path.exists(self.calib_cache_path):
            with open(self.calib_cache_path, 'rb') as f:
                print(f"读取校准缓存: {self.calib_cache_path}")
                return f.read()
        return None

    def write_calibration_cache(self, cache):
        # 保存校准缓存，方便下次直接加载
        # with open('tensor_rt_export/classroom/calibration_cache_720p.bin', 'wb') as f:
        with open('tensor_rt_export/sponza-glossy/calibration_cache.bin', 'wb') as f:
            print(f"Writing calibration cache to {self.calib_cache_path}...")
            f.write(cache)

    def get_algorithm(self):
        # 返回INT8校准算法，推荐使用ENTROPY_CALIBRATION_2（兼容性最好）
        return trt.CalibrationAlgoType.ENTROPY_CALIBRATION_2

def compute_quality(inputs,output,targets,img_idx,saving_root):
    torch.cuda.synchronize()
    iterations = 100

    # 从原始输入中提取irradiance和albedo
    x_irradiance = inputs[:, 0:3]
    x_albedo = inputs[:, 3:6]

    # 从TensorRT输出恢复x_final_out
    x_final_out = output  # TensorRT输出的是conv_final的结果

    # 获取模型的kernel_num和padding_size（假设从model中获取）
    kernel_num = 6
    padding_size = 6  # 根据实际情况调整

    # 计算guidemap和alpha
    x_guidemap = torch.exp(x_final_out[:, :kernel_num])
    x_alpha = nn.functional.softmax(x_final_out[:, kernel_num:], dim=1)

    # 填充操作
    pad = (padding_size, padding_size, padding_size, padding_size)
    x_guidemap = nn.functional.pad(x_guidemap, pad)
    x_alpha = nn.functional.pad(x_alpha, pad)
    x_irradiance = nn.functional.pad(x_irradiance, pad)
    x_albedo = nn.functional.pad(x_albedo, pad)

    x_irradiance = x_irradiance.float().contiguous()
    x_albedo = x_albedo.float().contiguous()
    x_guidemap = x_guidemap.float().contiguous()
    x_alpha = x_alpha.float().contiguous()

    # CUDA核函数计时
    cuda_start = torch.cuda.Event(enable_timing=True)
    cuda_end = torch.cuda.Event(enable_timing=True)

    # warmup
    for i in range(iterations):
        _ = CUSTOM_WSKP_auto.forward(x_irradiance, x_albedo, x_guidemap, x_alpha)

    # x_out = CUSTOM_WSKP_auto.forward(x_irradiance, x_albedo, x_guidemap, x_alpha)
    torch.cuda.synchronize()
    # 记录CUDA核函数时间
    cuda_start.record()
    for i in range(iterations):
        x_out = CUSTOM_WSKP_auto.forward(x_irradiance, x_albedo, x_guidemap, x_alpha)
    cuda_end.record()
    torch.cuda.synchronize()
    cuda_time_ms = cuda_start.elapsed_time(cuda_end) / iterations

    # 移除padding
    x_out = x_out[:, :, padding_size:-padding_size, padding_size:-padding_size]

    # -------------------------- 精度损失计算 --------------------------
    # 将输出和目标转换为numpy用于计算SSIM/PSNR
    x_out_np = x_out.cpu().numpy()[0].transpose((1, 2, 0))
    targets_np = targets.cpu().numpy()[0].transpose((1, 2, 0))

    ssim, psnr = ComputeMetrics(targets_np, x_out_np)

    pyexr.write(os.path.join(saving_root, str(img_idx) + ".exr"), x_out_np)

    # 打印时间和当前样本精度
    print(f"Image {img_idx}: SSIM={ssim:.4f}, PSNR={psnr:.2f} dB")
    print(f"Cuda time: {cuda_time_ms:.4f} ms")

    return ssim,psnr,cuda_time_ms

def Inference(model, device, dataloader, calibration_data, use_tensorrt=False, onnx_file="",engine_path = ""):
    # 构建或加载引擎
    engine_path = engine_path
    if not os.path.exists(engine_path):
        print("Building TensorRT engine...")
        engine = build_int8_engine(calibration_data,device, onnx_file,engine_path)
    else:
        print("Loading existing TensorRT engine...")
        logger = trt.Logger(trt.Logger.WARNING)
        runtime = trt.Runtime(logger)
        with open(engine_path, "rb") as f:
            serialized_engine = f.read()
        engine = runtime.deserialize_cuda_engine(serialized_engine)

    if engine is None:
        print("Failed to create engine")
        return

    saving_root = "D:/Documents/WSKPN/weight-sharing-kernel-prediction-denoising/results/test-student/classroom/3.3.base8.420p/"
    # saving_root = "D:/Documents/WSKPN/weight-sharing-kernel-prediction-denoising/results/test-student/classroom/3.3.base14.720p/"

    context = engine.create_execution_context()



    model.eval()
    total_conv_time = 0
    total_cuda_time = 0
    # 初始化精度指标存储
    SSIMs = []
    PSNRs = []
    total_samples = 0

    with torch.no_grad():
        for img_idx, (inputs_crops, targets_crops) in enumerate(dataloader):
            inputs = inputs_crops.to(device, non_blocking=True).contiguous()
            targets = targets_crops.to(device, non_blocking=True).contiguous()
            # 模型输出通道数：根据ConvOnlyModel，输出是conv_final的结果（通道数需和模型一致）
            # 先设置输入形状，再获取输出形状
            # 设置正确的输入形状
            # context.set_binding_shape(0, tuple(inputs.shape))
            # context.set_input_shape("input", tuple(inputs.shape))
            output_shape = (inputs.shape[0], 12, inputs.shape[2], inputs.shape[3])
            output = torch.empty(output_shape, dtype=torch.float32, device=device).contiguous()

            if use_tensorrt:
                context.set_input_shape("input", inputs.shape)

                for i in range(engine.num_io_tensors):
                    name = engine.get_tensor_name(i)
                    mode = engine.get_tensor_mode(name)
                    # print(name,mode,context.get_tensor_shape(name))

                    if mode == trt.TensorIOMode.INPUT:
                        context.set_tensor_address(name, int(inputs.data_ptr()))
                    elif mode == trt.TensorIOMode.OUTPUT:
                        context.set_tensor_address(name, int(output.data_ptr()))

                # bindings = [int(inputs.data_ptr()), int(output.data_ptr())]

                stream = torch.cuda.current_stream().cuda_stream

                conv_start = torch.cuda.Event(enable_timing=True)
                conv_end = torch.cuda.Event(enable_timing=True)
                iterations = 100

                # warmup
                for i in range(iterations):
                    context.execute_async_v3(stream)
                    # context.execute_v2(bindings)

                conv_start.record()
                for i in range(iterations):
                    context.execute_async_v3(stream)
                    # context.execute_v2(bindings)
                conv_end.record()

                torch.cuda.synchronize()  # 等待事件完成
                conv_time_ms = conv_start.elapsed_time(conv_end) / iterations
                print(f"Conv time: {conv_time_ms :.4f} ms")
                # stream.synchronize()
                # output_host = output.cpu().numpy()

                ssim, psnr, cuda_time_ms = compute_quality(inputs,output,targets,img_idx,saving_root)

                # total_ssim += ssim
                # total_psnr += psnr
                SSIMs.append(ssim)
                PSNRs.append(psnr)
                total_samples += 1

                # 打印时间和当前样本精度
                total_conv_time += conv_time_ms
                total_cuda_time += cuda_time_ms
                # print(f"Conv time: {conv_time_ms:.4f} ms, Cuda time: {cuda_time_ms:.4f} ms")

            else:
                # 使用 PyTorch 推理
                start_time = time.time()
                outputs = model(inputs)
                elapsed = time.time() - start_time
                # total_time += elapsed

    if total_samples > 0:
        # avg_ssim = total_ssim / total_samples
        # avg_psnr = total_psnr / total_samples
        avg_ssim = np.mean(SSIMs)
        avg_psnr = np.mean(PSNRs)
        print("\n===== 精度损失评估 =====")
        print(f"Average SSIM: {avg_ssim:.4f}")
        print(f"Average PSNR: {avg_psnr:.2f} dB")
        print(f"Total samples evaluated: {total_samples}")
        SSIMs.append("mean: " + str(avg_ssim))
        PSNRs.append("mean: " + str(avg_psnr))
        np.savetxt(os.path.join(saving_root, "ssim.txt"), SSIMs, fmt="%s")
        np.savetxt(os.path.join(saving_root, "psnr.txt"), PSNRs, fmt="%s")
    avg_conv_time = total_conv_time / len(dataloader)
    avg_cuda_time = total_cuda_time / len(dataloader)
    print(f"Average inference time per image: {avg_conv_time:.4f} ms")
    print(f"Average reconstruction time per image: {avg_cuda_time:.4f} ms")

if __name__ == "__main__":
    torch.cuda.set_device(0)
    current_device = torch.cuda.current_device()
    device_name = torch.cuda.get_device_name(current_device)
    # print(f"设备名称: {device_name}")
    torch.backends.cudnn.deterministic = True  # same result for cpu and gpu
    torch.backends.cudnn.benchmark = True  # key in here: Should be False. Ture will make the training process unstable
    device = torch.device("cuda")

    database = dataset3.DataBase()
    dataset_test = dataset3.BMFRFullResAlDataset(database, use_test=True)
    dataloader_test = torch.utils.data.DataLoader(dataset_test, batch_size=1, shuffle=False, num_workers=0,
                                                  pin_memory=True)
    timestamp = "train-student"
    episode_name = "classroom"
    test_saving_root = os.path.join("results", timestamp, episode_name)
    os.makedirs(test_saving_root, exist_ok=True)
    # name = "model_720p_part_FP16"
    name = "model_420p_base8"

    model_pretrain = dil_net.StudentNet420(device).to(device)
    # model_pretrain = dil_net.StudentNet720(device).to(device)
    map_location = 'cuda:0'

    checkpoint = torch.load("checkpoints/test-student/classroom/3.3.f.420p/distilled_student.pt", map_location)
    # checkpoint = torch.load("checkpoints/test-student/classroom/3.3.f/distilled_student.pt", map_location)

    model_pretrain.load_state_dict(checkpoint['model_state_dict'])
    model_deployment = dil_net.StudentNet420(device, is_deployment=True, model_pretrain=model_pretrain).to(device)
    # model_deployment = dil_net.StudentNet720(device, is_deployment=True, model_pretrain=model_pretrain).to(device)

    # input_shape = (1, 16, 720, 1280)
    input_shape = (1, 16, 420, 746)
    onnx_path = "tensor_rt_export/classroom/"+ name +".onnx"
    engine_path = "tensor_rt_export/classroom/"+ name +".trt"
    # export_to_onnx(model_deployment, device, input_shape=input_shape, onnx_path=onnx_path)

    # 假设你要从60帧测试集中选择前30帧进行校准
    calibration_data = []
    num_calibration_samples = 30  # 使用前30帧进行校准

    # 获取原始输入数据（不要经过dataset的_transform）
    for idx in range(num_calibration_samples):
        # 直接访问数据库的test_inputs
        if idx < len(database.test_inputs):
            # 添加batch维度并转换为float32
            input_np = database.test_inputs[idx].astype(np.float32)  # [H, W, C]
            # 转置为 [C, H, W] 并添加batch维度
            input_np = input_np.transpose(2, 0, 1)  # [C, H, W]
            input_np = np.expand_dims(input_np, axis=0)  # [1, C, H, W]
            calibration_data.append(input_np)

    Inference(model_deployment, device, dataloader_test, calibration_data,use_tensorrt=True, onnx_file=onnx_path,engine_path=engine_path)