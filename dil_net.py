import numpy as np
import torch
import torch.nn as nn
from pyexpat import features

import CUSTOM_WSKP_auto

def BMFRGammaCorrection(img):
    if isinstance(img, np.ndarray):
        return np.clip(np.power(np.maximum(img, 0.0), 0.454545), 0.0, 1.0)
    elif isinstance(img, torch.Tensor):
        return torch.pow(torch.clamp(img, min=0.0, max=1.0), 0.454545)


def SumKernelParameter(kernel_size, device):
    kernel = np.ones((1, 1, kernel_size, kernel_size), dtype=np.float32)
    kernel = torch.from_numpy(kernel.reshape(1, 1, kernel_size, kernel_size))

    kernel = kernel.to(device)
    return torch.nn.Parameter(kernel, requires_grad=False)


def make_equivalent_kernel_t(conv7, conv5, conv3, conv1, conv_dil_list=None, has_identity_pass=False):
    # 基础分支融合
    kernel = torch.nn.functional.pad(conv7.weight, [0, 0, 0, 0])  # 7x7
    kernel += torch.nn.functional.pad(conv5.weight, [1, 1, 1, 1])  # 5x5 -> 7x7
    kernel += torch.nn.functional.pad(conv3.weight, [2, 2, 2, 2])  # 3x3 -> 7x7
    kernel += torch.nn.functional.pad(conv1.weight, [3, 3, 3, 3])  # 1x1 -> 7x7

    # 空洞卷积分支融合
    if conv_dil_list is not None:
        for conv_dil in conv_dil_list:
            d = conv_dil.dilation[0]
            effective_size = 3 + (3 - 1) * (d - 1)
            pad_size = (7 - effective_size) // 2
            kernel += torch.nn.functional.pad(conv_dil.weight, [pad_size, pad_size, pad_size, pad_size])

    if has_identity_pass:
        identity_pass_weight = torch.eye(kernel.shape[0], device=conv7.weight.device).reshape(
            (kernel.shape[0], kernel.shape[0], 1, 1))
        identity_pass_weight = torch.nn.functional.pad(identity_pass_weight, [3, 3, 3, 3])
        kernel += identity_pass_weight

    conv = nn.Conv2d(in_channels=kernel.shape[1], out_channels=kernel.shape[0], kernel_size=7, stride=1, padding=3,
                     bias=False)
    conv.weight.data = kernel.detach().cpu().clone()
    return conv

def make_equivalent_kernel(conv5, conv3, conv1, has_identity_pass=False):
    kernel = conv5.weight + torch.nn.functional.pad(conv3.weight, [1, 1, 1, 1]) + torch.nn.functional.pad(conv1.weight, [2, 2, 2, 2])
    if has_identity_pass:
        identity_pass_weight = torch.eye(kernel.shape[0], device=conv5.weight.device).reshape((kernel.shape[0], kernel.shape[0], 1, 1))
        identity_pass_weight = torch.nn.functional.pad(identity_pass_weight , [2, 2, 2, 2])
        kernel += identity_pass_weight
    conv = nn.Conv2d(in_channels=kernel.shape[1], out_channels=kernel.shape[0], kernel_size=5, stride=1, padding=2, bias=False)
    conv.weight.data = kernel.detach().cpu().clone()
    return conv

def make_equivalent_kernel_3x3(conv3, conv1, has_identity_pass=False):
    kernel = conv3.weight + torch.nn.functional.pad(conv1.weight, [1,1,1,1])
    if has_identity_pass:
        identity = torch.eye(kernel.shape[0], device=kernel.device).view(kernel.shape[0], kernel.shape[0], 1, 1)
        kernel += torch.nn.functional.pad(identity, [1,1,1,1])
    conv = nn.Conv2d(
        kernel.shape[1], kernel.shape[0],
        kernel_size=3, padding=1, bias=False
    )
    conv.weight.data.copy_(kernel)
    return conv


class TeacherNet(nn.Module):
    def __init__(self, device, is_deployment=False, model_pretrain=None):
        super(TeacherNet, self).__init__()
        self.device = device
        self.is_deployment = is_deployment

        #输入层通道数
        conv1_in_channels = 16
        #中间层通道数
        self.base_depth = 20

        self.kernel_num = 6
        self.padding_size = self.kernel_num
        self.kernel_base_size = 3
        self.kernel_size_stride = 2

        self.convSs = []
        for i in range(self.kernel_num):
            kernel_size = self.kernel_base_size + i * self.kernel_size_stride
            padding = (kernel_size - 1) // 2
            convS = nn.Conv2d(in_channels=1, out_channels=1, kernel_size=kernel_size, stride=1, padding=padding,
                              bias=False)
            convS.weight = SumKernelParameter(kernel_size=kernel_size, device=device)
            self.convSs.append(convS)

        if not self.is_deployment:
            # 9层网络结构
            self.layers = nn.ModuleList()
            for layer_idx in range(8):
                layer = nn.ModuleDict({
                    'conv7': nn.Conv2d(conv1_in_channels if layer_idx == 0 else self.base_depth,
                                       self.base_depth, 7, padding=3, bias=False),
                    'conv5': nn.Conv2d(conv1_in_channels if layer_idx == 0 else self.base_depth,
                                       self.base_depth, 5, padding=2, bias=False),
                    'conv3': nn.Conv2d(conv1_in_channels if layer_idx == 0 else self.base_depth,
                                       self.base_depth, 3, padding=1, bias=False),
                    'conv1': nn.Conv2d(conv1_in_channels if layer_idx == 0 else self.base_depth,
                                       self.base_depth, 1, bias=False),
                    'dil': nn.ModuleList([
                        nn.Conv2d(conv1_in_channels if layer_idx == 0 else self.base_depth,
                                  self.base_depth, 3, padding=d, dilation=d, bias=False)
                        for d in [1, 2, 3, 4]  # d=4对应9x9感受野
                    ]),
                    # 'bn': nn.BatchNorm2d(self.base_depth),  # 添加批量归一化
                    'lrelu': nn.LeakyReLU(0.1)
                })
                self.layers.append(layer)
            # 初始化权重修改
            # self._initialize_weights()
            self._initialize_weights_safe()
                # 最终输出层
            output_channels = self.kernel_num * 2
            self.conv_final_7 = nn.Conv2d(self.base_depth, output_channels, 7, padding=3, bias=False)
            self.conv_final_5 = nn.Conv2d(self.base_depth, output_channels, 5, padding=2, bias=False)
            self.conv_final_3 = nn.Conv2d(self.base_depth, output_channels, 3, padding=1, bias=False)
            self.conv_final_1 = nn.Conv2d(self.base_depth, output_channels, 1, bias=False)
            self.conv_final_dil = nn.ModuleList([
                nn.Conv2d(self.base_depth, output_channels, 3, padding=d, dilation=d, bias=False)
                for d in [1, 2, 3, 4]
            ])
            self.softmax = nn.Softmax2d()
            self.dropout = nn.Dropout2d(0.1)
        else:
            # 主网络层的等效卷积
            self.deploy_layers = nn.ModuleList()
            for i in range(7):
                layer_pretrain = model_pretrain.layers[i]
                if i == 0:
                    conv_equivalent = make_equivalent_kernel_t(
                        layer_pretrain['conv7'],
                        layer_pretrain['conv5'],
                        layer_pretrain['conv3'],
                        layer_pretrain['conv1'],
                        layer_pretrain['dil']
                    )
                else:
                    conv_equivalent = make_equivalent_kernel_t(
                        layer_pretrain['conv7'],
                        layer_pretrain['conv5'],
                        layer_pretrain['conv3'],
                        layer_pretrain['conv1'],
                        layer_pretrain['dil'],
                        has_identity_pass=True
                    )
                self.deploy_layers.append(conv_equivalent)

            # 激活函数
            self.lrelu = nn.LeakyReLU(0.1)

            # 最终输出层的等效卷积
            self.conv_final_deploy = make_equivalent_kernel_t(
                model_pretrain.conv_final_7,
                model_pretrain.conv_final_5,
                model_pretrain.conv_final_3,
                model_pretrain.conv_final_1,
                model_pretrain.conv_final_dil
            )

            # 保持其他部署相关参数
            self.softmax = nn.Softmax2d()
            self.convSs = model_pretrain.convSs  # 重用SumKernel


    def _initialize_weights_safe(self):
        """安全的权重初始化"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                # 使用较小的初始化范围
                nn.init.xavier_uniform_(m.weight, gain=0.1)
                # 检查初始化后的权重
                if torch.isnan(m.weight).any():
                    print(f"警告: {m} 权重初始化后包含NaN")
                    nn.init.zeros_(m.weight)

    def forward(self, x_in, return_features=False):
        features = []
        x_irradiance = x_in[:, 0:3]
        x_albedo = x_in[:, 3:6]
        x_inputs = torch.cat((BMFRGammaCorrection(x_irradiance * x_albedo), x_in[:, 3:]), axis=1)

        x = x_inputs
        if not self.is_deployment:
            for i, layer in enumerate(self.layers):
                x_res = x

                x_7 = layer['conv7'](x)
                x_5 = layer['conv5'](x)
                x_3 = layer['conv3'](x)
                x_1 = layer['conv1'](x)
                x_dil = sum(conv(x) for conv in layer['dil'])

                x = x_7 + x_5 + x_3 + x_1 + x_dil
                x = self.dropout(x)
                x = layer['lrelu'](x)
                if i == 0:
                    x = x
                else:
                    x = x + x_res

                if return_features:
                    features.append(x)


            # 最终输出层
            x_final_7 = self.conv_final_7(x)
            x_final_5 = self.conv_final_5(x)
            x_final_3 = self.conv_final_3(x)
            x_final_1 = self.conv_final_1(x)
            x_final_dil = sum(conv(x) for conv in self.conv_final_dil)
            x_final_out = x_final_7 + x_final_5 + x_final_3 + x_final_1 + x_final_dil
            # 检查最终输出NaN
            # if torch.isnan(x_final_out).any():
            #     print("最终输出包含NaN!")
            #     return torch.zeros_like(x_irradiance)
            if return_features:
                features.append(x_final_out)

            x_guidemap = torch.exp(x_final_out[:, :self.kernel_num])  # from 20-NV-AdaptiveSampling
            x_alpha = self.softmax(x_final_out[:, self.kernel_num:])

            B, _, H, W = x_inputs.shape
            # Every channel apply 2d filter with same kernel weight,
            # from https://discuss.pytorch.org/t/applying-conv2d-filter-to-all-channels-seperately-is-my-solution-efficient/22840
            x_out = 0.0
            for i in range(self.kernel_num):
                x_guidemap_windowsum = self.convSs[i](x_guidemap[:, i:(i + 1)])
                x_out += x_alpha[:, i:i + 1] * (
                        self.convSs[i]((x_guidemap[:, i:(i + 1)] * x_irradiance).view(-1, 1, H, W)).view(B, -1, H,
                                                                                                         W) / x_guidemap_windowsum)

            x_out = x_out * x_albedo
            # 最终检查
            if torch.isnan(x_out).any():
                x_out = torch.nan_to_num(x_out, nan=0.0)
        else:
            for layer in self.deploy_layers:
                x_res = x
                x = self.lrelu(layer(x) + x_res)  # 残差连接

            # 最终输出
            x_final_out = self.conv_final_deploy(x)
            x_guidemap = torch.exp(x_final_out[:, :self.kernel_num])  # from 20-NV-AdaptiveSampling
            x_alpha = self.softmax(x_final_out[:, self.kernel_num:])

            # use padding to avoid the boundary judgement in reconstruciton cuda kernel
            x_guidemap = torch.nn.functional.pad(x_guidemap, (
                self.padding_size, self.padding_size, self.padding_size, self.padding_size))
            x_alpha = torch.nn.functional.pad(x_alpha, (
                self.padding_size, self.padding_size, self.padding_size, self.padding_size))
            x_irradiance = torch.nn.functional.pad(x_irradiance, (
                self.padding_size, self.padding_size, self.padding_size, self.padding_size))
            x_albedo = torch.nn.functional.pad(x_albedo, (
                self.padding_size, self.padding_size, self.padding_size, self.padding_size))
            x_out = CUSTOM_WSKP_auto.forward(x_irradiance, x_albedo, x_guidemap, x_alpha)
            x_out = x_out[:, :, self.padding_size:-self.padding_size, self.padding_size:-self.padding_size]

        if return_features:
            return x_out, features
        return x_out

class StudentNet420(nn.Module):
    def __init__(self, device, is_deployment=False, model_pretrain=None):
        super(StudentNet420, self).__init__()
        self.device = device
        self.is_deployment = is_deployment

        conv1_in_channels = 16
        self.base_depth = 8

        self.kernel_num = 6
        self.padding_size = self.kernel_num
        self.kernel_base_size = 3
        self.kernel_size_stride = 2

        self.convSs = []
        for i in range(self.kernel_num):
            kernel_size = self.kernel_base_size + i * self.kernel_size_stride
            padding = (kernel_size - 1) // 2
            convS = nn.Conv2d(in_channels=1, out_channels=1, kernel_size=kernel_size, stride=1, padding=padding,
                              bias=False)
            convS.weight = SumKernelParameter(kernel_size=kernel_size, device=device)
            self.convSs.append(convS)

        if not self.is_deployment:
            self.conv1_5 = nn.Conv2d(in_channels=conv1_in_channels, out_channels=self.base_depth, kernel_size=5,
                                     stride=1, padding=2, bias=False)
            self.conv1_3 = nn.Conv2d(in_channels=conv1_in_channels, out_channels=self.base_depth, kernel_size=3,
                                     stride=1, padding=1, bias=False)
            self.conv1_1 = nn.Conv2d(in_channels=conv1_in_channels, out_channels=self.base_depth, kernel_size=1,
                                     stride=1, padding=0, bias=False)
            self.lrelu1 = nn.LeakyReLU(0.1)


            self.conv2_5 = nn.Conv2d(in_channels=self.base_depth, out_channels=self.base_depth, kernel_size=5, stride=1,
                                     padding=2, bias=False)
            self.conv2_3 = nn.Conv2d(in_channels=self.base_depth, out_channels=self.base_depth, kernel_size=3, stride=1,
                                     padding=1, bias=False)
            self.conv2_1 = nn.Conv2d(in_channels=self.base_depth, out_channels=self.base_depth, kernel_size=1, stride=1,
                                     padding=0, bias=False)
            self.lrelu2 = nn.LeakyReLU(0.1)

            output_channels = self.kernel_num + self.kernel_num

            self.conv_final_5 = nn.Conv2d(in_channels=self.base_depth, out_channels=output_channels, kernel_size=5,
                                          stride=1, padding=2, bias=False)
            self.conv_final_3 = nn.Conv2d(in_channels=self.base_depth, out_channels=output_channels, kernel_size=3,
                                          stride=1, padding=1, bias=False)
            self.conv_final_1 = nn.Conv2d(in_channels=self.base_depth, out_channels=output_channels, kernel_size=1,
                                          stride=1, padding=0, bias=False)
            self.softmax = nn.Softmax2d()
        else:
            self.conv1 = make_equivalent_kernel(model_pretrain.conv1_5, model_pretrain.conv1_3, model_pretrain.conv1_1)
            self.lrelu1 = nn.LeakyReLU(0.1)

            self.conv2 = make_equivalent_kernel(model_pretrain.conv2_5, model_pretrain.conv2_3, model_pretrain.conv2_1,
                                                has_identity_pass=True)
            self.lrelu2 = nn.LeakyReLU(0.1)

            self.conv_final = make_equivalent_kernel(model_pretrain.conv_final_5, model_pretrain.conv_final_3,
                                                     model_pretrain.conv_final_1)
            self.softmax = nn.Softmax2d()

    def forward(self, x_in,return_features=False):
        features = []
        x_irradiance = x_in[:, 0:3]
        x_albedo = x_in[:, 3:6]
        x_inputs = torch.cat((BMFRGammaCorrection(x_irradiance * x_albedo),
                              x_in[:, 3:]), axis=1)

        x0_out = x_inputs

        if not self.is_deployment:
            x1_5 = self.conv1_5(x0_out)
            x1_3 = self.conv1_3(x0_out)
            x1_1 = self.conv1_1(x0_out)
            x1_out = self.lrelu1(x1_5 + x1_3 + x1_1)
            if return_features:
                features.append(x1_out)

            x2_5 = self.conv2_5(x1_out)
            x2_3 = self.conv2_3(x1_out)
            x2_1 = self.conv2_1(x1_out)
            x2_out = self.lrelu2(x2_5 + x2_3 + x2_1 + x1_out)
            if return_features:
                features.append(x2_out)

            x_final_in = x2_out
            x_final_5 = self.conv_final_5(x_final_in)
            x_final_3 = self.conv_final_3(x_final_in)
            x_final_1 = self.conv_final_1(x_final_in)
            x_final_out = x_final_5 + x_final_3 + x_final_1
            if return_features:
                features.append(x_final_out)

            x_guidemap = torch.exp(x_final_out[:, :self.kernel_num])  # from 20-NV-AdaptiveSampling
            x_alpha = self.softmax(x_final_out[:, self.kernel_num:])

            B, _, H, W = x_inputs.shape
            # Every channel apply 2d filter with same kernel weight,
            # from https://discuss.pytorch.org/t/applying-conv2d-filter-to-all-channels-seperately-is-my-solution-efficient/22840
            x_out = 0.0
            for i in range(self.kernel_num):
                x_guidemap_windowsum = self.convSs[i](x_guidemap[:, i:(i + 1)])
                x_out += x_alpha[:, i:i + 1] * (
                            self.convSs[i]((x_guidemap[:, i:(i + 1)] * x_irradiance).view(-1, 1, H, W)).view(B, -1, H,
                                                                                                             W) / x_guidemap_windowsum)

            x_out = x_out * x_albedo
            if return_features:
                return x_out, features
            return x_out

        else:
            x1_out = self.lrelu1(self.conv1(x0_out))
            x2_out = self.lrelu2(self.conv2(x1_out))
            x_final_out = self.conv_final(x2_out)

            x_guidemap = torch.exp(x_final_out[:, :self.kernel_num])  # from 20-NV-AdaptiveSampling
            x_alpha = self.softmax(x_final_out[:, self.kernel_num:])

            # use padding to avoid the boundary judgement in reconstruciton cuda kernel
            x_guidemap = torch.nn.functional.pad(x_guidemap, (
            self.padding_size, self.padding_size, self.padding_size, self.padding_size))
            x_alpha = torch.nn.functional.pad(x_alpha, (
            self.padding_size, self.padding_size, self.padding_size, self.padding_size))
            x_irradiance = torch.nn.functional.pad(x_irradiance, (
            self.padding_size, self.padding_size, self.padding_size, self.padding_size))
            x_albedo = torch.nn.functional.pad(x_albedo, (
            self.padding_size, self.padding_size, self.padding_size, self.padding_size))
            x_out = CUSTOM_WSKP_auto.forward(x_irradiance, x_albedo, x_guidemap, x_alpha)
            x_out = x_out[:, :, self.padding_size:-self.padding_size, self.padding_size:-self.padding_size]

            return x_out

class StudentNet720(nn.Module):
    def __init__(self, device, is_deployment=False, model_pretrain=None):
        super(StudentNet720, self).__init__()
        self.device = device
        self.is_deployment = is_deployment

        conv1_in_channels = 16
        self.base_depth = 14

        self.kernel_num = 6
        self.padding_size = self.kernel_num
        self.kernel_base_size = 3
        self.kernel_size_stride = 2

        self.convSs = []
        for i in range(self.kernel_num):
            kernel_size = self.kernel_base_size + i * self.kernel_size_stride
            padding = (kernel_size - 1) // 2
            convS = nn.Conv2d(in_channels=1, out_channels=1, kernel_size=kernel_size, stride=1, padding=padding,
                              bias=False)
            convS.weight = SumKernelParameter(kernel_size=kernel_size, device=device)
            self.convSs.append(convS)

        if not self.is_deployment:
            self.conv1_5 = nn.Conv2d(in_channels=conv1_in_channels, out_channels=self.base_depth, kernel_size=5,
                                     stride=1, padding=2, bias=False)
            self.conv1_3 = nn.Conv2d(in_channels=conv1_in_channels, out_channels=self.base_depth, kernel_size=3,
                                     stride=1, padding=1, bias=False)
            self.conv1_1 = nn.Conv2d(in_channels=conv1_in_channels, out_channels=self.base_depth, kernel_size=1,
                                     stride=1, padding=0, bias=False)
            self.lrelu1 = nn.LeakyReLU(0.1)


            self.conv2_5 = nn.Conv2d(in_channels=self.base_depth, out_channels=self.base_depth, kernel_size=5, stride=1,
                                     padding=2, bias=False)
            self.conv2_3 = nn.Conv2d(in_channels=self.base_depth, out_channels=self.base_depth, kernel_size=3, stride=1,
                                     padding=1, bias=False)
            self.conv2_1 = nn.Conv2d(in_channels=self.base_depth, out_channels=self.base_depth, kernel_size=1, stride=1,
                                     padding=0, bias=False)
            self.lrelu2 = nn.LeakyReLU(0.1)

            output_channels = self.kernel_num + self.kernel_num

            self.conv_final_5 = nn.Conv2d(in_channels=self.base_depth, out_channels=output_channels, kernel_size=5,
                                          stride=1, padding=2, bias=False)
            self.conv_final_3 = nn.Conv2d(in_channels=self.base_depth, out_channels=output_channels, kernel_size=3,
                                          stride=1, padding=1, bias=False)
            self.conv_final_1 = nn.Conv2d(in_channels=self.base_depth, out_channels=output_channels, kernel_size=1,
                                          stride=1, padding=0, bias=False)
            self.softmax = nn.Softmax2d()
        else:
            self.conv1 = make_equivalent_kernel(model_pretrain.conv1_5, model_pretrain.conv1_3, model_pretrain.conv1_1)
            self.lrelu1 = nn.LeakyReLU(0.1)

            self.conv2 = make_equivalent_kernel(model_pretrain.conv2_5, model_pretrain.conv2_3, model_pretrain.conv2_1,
                                                has_identity_pass=True)
            self.lrelu2 = nn.LeakyReLU(0.1)

            self.conv_final = make_equivalent_kernel(model_pretrain.conv_final_5, model_pretrain.conv_final_3,
                                                     model_pretrain.conv_final_1)
            self.softmax = nn.Softmax2d()

    def forward(self, x_in,return_features=False):
        features = []
        x_irradiance = x_in[:, 0:3]
        x_albedo = x_in[:, 3:6]
        x_inputs = torch.cat((BMFRGammaCorrection(x_irradiance * x_albedo),
                              x_in[:, 3:]), axis=1)

        x0_out = x_inputs

        if not self.is_deployment:
            x1_5 = self.conv1_5(x0_out)
            x1_3 = self.conv1_3(x0_out)
            x1_1 = self.conv1_1(x0_out)
            x1_out = self.lrelu1(x1_5 + x1_3 + x1_1)
            if return_features:
                features.append(x1_out)

            x2_5 = self.conv2_5(x1_out)
            x2_3 = self.conv2_3(x1_out)
            x2_1 = self.conv2_1(x1_out)
            x2_out = self.lrelu2(x2_5 + x2_3 + x2_1 + x1_out)
            if return_features:
                features.append(x2_out)

            x_final_in = x2_out
            x_final_5 = self.conv_final_5(x_final_in)
            x_final_3 = self.conv_final_3(x_final_in)
            x_final_1 = self.conv_final_1(x_final_in)
            x_final_out = x_final_5 + x_final_3 + x_final_1
            if return_features:
                features.append(x_final_out)

            x_guidemap = torch.exp(x_final_out[:, :self.kernel_num])  # from 20-NV-AdaptiveSampling
            x_alpha = self.softmax(x_final_out[:, self.kernel_num:])

            B, _, H, W = x_inputs.shape
            # Every channel apply 2d filter with same kernel weight,
            # from https://discuss.pytorch.org/t/applying-conv2d-filter-to-all-channels-seperately-is-my-solution-efficient/22840
            x_out = 0.0
            for i in range(self.kernel_num):
                x_guidemap_windowsum = self.convSs[i](x_guidemap[:, i:(i + 1)])
                x_out += x_alpha[:, i:i + 1] * (
                            self.convSs[i]((x_guidemap[:, i:(i + 1)] * x_irradiance).view(-1, 1, H, W)).view(B, -1, H,
                                                                                                             W) / x_guidemap_windowsum)

            x_out = x_out * x_albedo
            if return_features:
                return x_out, features
            return x_out

        else:
            x1_out = self.lrelu1(self.conv1(x0_out))
            x2_out = self.lrelu2(self.conv2(x1_out))
            x_final_out = self.conv_final(x2_out)

            x_guidemap = torch.exp(x_final_out[:, :self.kernel_num])  # from 20-NV-AdaptiveSampling
            x_alpha = self.softmax(x_final_out[:, self.kernel_num:])

            # use padding to avoid the boundary judgement in reconstruciton cuda kernel
            x_guidemap = torch.nn.functional.pad(x_guidemap, (
            self.padding_size, self.padding_size, self.padding_size, self.padding_size))
            x_alpha = torch.nn.functional.pad(x_alpha, (
            self.padding_size, self.padding_size, self.padding_size, self.padding_size))
            x_irradiance = torch.nn.functional.pad(x_irradiance, (
            self.padding_size, self.padding_size, self.padding_size, self.padding_size))
            x_albedo = torch.nn.functional.pad(x_albedo, (
            self.padding_size, self.padding_size, self.padding_size, self.padding_size))
            x_out = CUSTOM_WSKP_auto.forward(x_irradiance, x_albedo, x_guidemap, x_alpha)
            x_out = x_out[:, :, self.padding_size:-self.padding_size, self.padding_size:-self.padding_size]

            return x_out