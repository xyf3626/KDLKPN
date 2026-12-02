#include <torch/extension.h>

#include <cuda.h>
#include <cuda_runtime.h>

#include <vector>
// #define C 6
#define TILE 16
#define RADIUS C
#define SHARED_W (TILE + 2 * RADIUS)


namespace {

__device__ inline float3 operator*(const float &a, const float3 &b) {
    return make_float3(a * b.x, a * b.y, a * b.z);
}

__device__ inline float3 operator*(const float3 &a, const float3 &b) {
    return make_float3(a.x * b.x, a.y * b.y, a.z * b.z);
}

__device__ inline float3 operator+(const float3 &a, const float3 &b) {
    return make_float3(a.x + b.x, a.y + b.y, a.z + b.z);
}

__device__ inline float3& operator+=(float3& a, float3& b) {
    a.x += b.x;
    a.y += b.y;
    a.z += b.z;
    return a;
}

template <typename scalar_t>
__global__ void CUSTOM_WSKP_auto_cuda_forward_kernel_shared_layout(
    const torch::PackedTensorAccessor<scalar_t, 4, torch::RestrictPtrTraits, size_t> input,
    const torch::PackedTensorAccessor<scalar_t, 4, torch::RestrictPtrTraits, size_t> albedo,
    const torch::PackedTensorAccessor<scalar_t, 4, torch::RestrictPtrTraits, size_t> guidemap,
    const torch::PackedTensorAccessor<scalar_t, 4, torch::RestrictPtrTraits, size_t> alpha,
    torch::PackedTensorAccessor<scalar_t, 4, torch::RestrictPtrTraits, size_t> output)
{
    constexpr int C = 6;

    const int B = input.size(0);
    const int H = input.size(2);
    const int W = input.size(3);

    const int n = blockIdx.z;
    if (n >= B) return;

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;

    const int ox = blockIdx.x * TILE + tx;
    const int oy = blockIdx.y * TILE + ty;

    // ================= shared memory (optimized layout) =================
    __shared__ float4 sh_input[SHARED_W][SHARED_W];
    __shared__ float  sh_guide[SHARED_W][SHARED_W][C];

    const int base_x = blockIdx.x * TILE - RADIUS;
    const int base_y = blockIdx.y * TILE - RADIUS;

    // cooperative load
    for (int dy = ty; dy < SHARED_W; dy += TILE) {
        for (int dx = tx; dx < SHARED_W; dx += TILE) {
            int gx = base_x + dx;
            int gy = base_y + dy;
            gx = gx < 0 ? 0 : (gx >= W ? W - 1 : gx);
            gy = gy < 0 ? 0 : (gy >= H ? H - 1 : gy);

            sh_input[dy][dx] = make_float4(
                input[n][0][gy][gx],
                input[n][1][gy][gx],
                input[n][2][gy][gx],
                0.f);

            #pragma unroll
            for (int k = 0; k < C; ++k) {
                sh_guide[dy][dx][k] = guidemap[n][k][gy][gx];
            }
        }
    }

    __syncthreads();

    if (ox >= W || oy >= H) return;

    // ================= registers =================
    float weights_sum[C] = {0.f};
    float3 colors[C];
    #pragma unroll
    for (int k = 0; k < C; ++k)
        colors[k] = make_float3(0,0,0);

    const int lx = tx + RADIUS;
    const int ly = ty + RADIUS;

    #pragma unroll
    for (int i = -C; i <= C; ++i) {
        #pragma unroll
        for (int j = -C; j <= C; ++j) {
            const int sy = ly + i;
            const int sx = lx + j;

            const float4 v = sh_input[sy][sx];
            const float3 sub_color = make_float3(v.x, v.y, v.z);

            // k = C-1 (full box)
            float w = sh_guide[sy][sx][C-1];
            weights_sum[C-1] += w;
            colors[C-1] += w * sub_color;

            #pragma unroll
            for (int k = C-1; k > 0; --k) {
                if (i >= -k && i <= k && j >= -k && j <= k) {
                    w = sh_guide[sy][sx][k-1];
                    weights_sum[k-1] += w;
                    colors[k-1] += w * sub_color;
                }
            }
        }
    }

    // ================= alpha fusion =================
    float3 final_color = make_float3(0,0,0);
    #pragma unroll
    for (int k = 0; k < C; ++k) {
        final_color += (alpha[n][k][oy][ox] / weights_sum[k]) * colors[k];
    }

    const float3 alb = make_float3(
        albedo[n][0][oy][ox],
        albedo[n][1][oy][ox],
        albedo[n][2][oy][ox]);

    final_color = final_color * alb;

    output[n][0][oy][ox] = final_color.x;
    output[n][1][oy][ox] = final_color.y;
    output[n][2][oy][ox] = final_color.z;
}


torch::Tensor CUSTOM_WSKP_auto_cuda_forward(
        torch::Tensor input,
        torch::Tensor albedo,
        torch::Tensor guidemap,
        torch::Tensor alpha) {
    
    const auto batch_size = input.size(0);
    const auto height = input.size(2);
    const auto width = input.size(3);

    auto output = torch::zeros_like(input);
    bool use_shared_layout = true;

    if (use_shared_layout){
        const dim3 threads(TILE, TILE);
        const dim3 blocks(
            (width  + TILE - 1) / TILE,
            (height + TILE - 1) / TILE,
            batch_size
        );

        AT_DISPATCH_FLOATING_TYPES(input.scalar_type(), "CUSTOM_WSKP_auto_forward_cuda", ([&] {
            CUSTOM_WSKP_auto_cuda_forward_kernel_shared_layout<scalar_t>
                <<<blocks, threads>>>(
                input.packed_accessor<scalar_t, 4, torch::RestrictPtrTraits, size_t>(),
                albedo.packed_accessor<scalar_t, 4, torch::RestrictPtrTraits, size_t>(),
                guidemap.packed_accessor<scalar_t, 4, torch::RestrictPtrTraits, size_t>(),
                alpha.packed_accessor<scalar_t, 4, torch::RestrictPtrTraits, size_t>(),
                output.packed_accessor<scalar_t, 4, torch::RestrictPtrTraits, size_t>());
        }));
    }
    return output;
}


template <typename scalar_t>
__global__ void CUSTOM_WSKP_time_mask_kernel_halfres(
    const torch::PackedTensorAccessor<scalar_t, 4, torch::RestrictPtrTraits, size_t> current_normal,
    const torch::PackedTensorAccessor<scalar_t, 4, torch::RestrictPtrTraits, size_t> prev_normal,
    const torch::PackedTensorAccessor<scalar_t, 4, torch::RestrictPtrTraits, size_t> current_albedo,
    const torch::PackedTensorAccessor<scalar_t, 4, torch::RestrictPtrTraits, size_t> prev_albedo,
    const torch::PackedTensorAccessor<scalar_t, 4, torch::RestrictPtrTraits, size_t> current_depth,
    const torch::PackedTensorAccessor<scalar_t, 4, torch::RestrictPtrTraits, size_t> prev_depth,
    const torch::PackedTensorAccessor<scalar_t, 4, torch::RestrictPtrTraits, size_t> mvec,
    torch::PackedTensorAccessor<scalar_t, 4, torch::RestrictPtrTraits, size_t> output)
{
    const int n = blockIdx.z;

    const int out_h = blockIdx.y * blockDim.y + threadIdx.y;
    const int out_w = blockIdx.x * blockDim.x + threadIdx.x;

    const int H = current_normal.size(2);
    const int W = current_normal.size(3);

    const int h = out_h * 2;
    const int w = out_w * 2;

    if (n >= current_normal.size(0) || h >= H || w >= W) return;

    // ---------------- motion vector ----------------
    float mv_x = mvec[n][1][h][w];
    float mv_y = mvec[n][0][h][w];

    int prev_h = min(max(int(h + mv_y + 0.5f), 0), H - 1);
    int prev_w = min(max(int(w + mv_x + 0.5f), 0), W - 1);


    // ---------------- normal ----------------
    float3 n1 = make_float3(
        current_normal[n][0][h][w],
        current_normal[n][1][h][w],
        current_normal[n][2][h][w]);

    float3 n2 = make_float3(
        prev_normal[n][0][prev_h][prev_w],
        prev_normal[n][1][prev_h][prev_w],
        prev_normal[n][2][prev_h][prev_w]);

    float normal_diff =
        (1.0f - (n1.x * n2.x + n1.y * n2.y + n1.z * n2.z)) * 0.5f;

    // ---------------- albedo ----------------
    float3 a1 = make_float3(
        current_albedo[n][0][h][w],
        current_albedo[n][1][h][w],
        current_albedo[n][2][h][w]);

    float3 a2 = make_float3(
        prev_albedo[n][0][prev_h][prev_w],
        prev_albedo[n][1][prev_h][prev_w],
        prev_albedo[n][2][prev_h][prev_w]);

    float3 albedo_diff = make_float3(
        fabsf(a1.x - a2.x),
        fabsf(a1.y - a2.y),
        fabsf(a1.z - a2.z));

    // ---------------- depth (SINGLE CHANNEL, NO SQRT) ----------------
    float d1 = current_depth[n][0][h][w];
    float d2 = prev_depth[n][0][prev_h][prev_w];

    float depth_diff2 = (d1 - d2) * (d1 - d2);  // squared

    // ---------------- broadcast to 2x2 ----------------
    #pragma unroll
    for (int dy = 0; dy < 2; ++dy) {
        #pragma unroll
        for (int dx = 0; dx < 2; ++dx) {
            int hh = h + dy;
            int ww = w + dx;
            if (hh < H && ww < W) {
                output[n][0][hh][ww] = depth_diff2;
                output[n][1][hh][ww] = normal_diff;
                output[n][2][hh][ww] = albedo_diff.x;
                output[n][3][hh][ww] = albedo_diff.y;
                output[n][4][hh][ww] = albedo_diff.z;
            }
        }
    }
}

torch::Tensor CUSTOM_WSKP_time_mask_cuda(
    torch::Tensor current_normal,
    torch::Tensor prev_normal,
    torch::Tensor current_albedo,
    torch::Tensor prev_albedo,
    torch::Tensor current_depth,
    torch::Tensor prev_depth,
    torch::Tensor mvec) {

    //创建合并的输出张量 [N,4,H,W]
    auto options = torch::TensorOptions()
        .dtype(current_normal.dtype())
        .device(current_normal.device());

    auto output = torch::zeros({current_normal.size(0), 5,
                      current_normal.size(2),
                      current_normal.size(3)}, options);
    const int batch_size = current_normal.size(0);
    const int height = current_normal.size(2);
    const int width = current_normal.size(3);

    // 使用二维线程块处理空间维度
    const int threads_x = 32;
    const int threads_y = 8;
    const dim3 threads(threads_x, threads_y, 1);

    bool use_halfres = true;

    if(use_halfres){
        int half_h = (height + 1) / 2;
        int half_w = (width  + 1) / 2;

        const dim3 blocks(
            (half_w + threads_x - 1) / threads_x,
            (half_h + threads_y - 1) / threads_y,
            batch_size);
         AT_DISPATCH_FLOATING_TYPES(current_normal.type(), "CUSTOM_WSKP_time_mask_cuda", ([&] {
        CUSTOM_WSKP_time_mask_kernel_halfres<scalar_t><<<blocks, threads>>>(
            current_normal.packed_accessor<scalar_t, 4, torch::RestrictPtrTraits, size_t>(),
            prev_normal.packed_accessor<scalar_t, 4, torch::RestrictPtrTraits, size_t>(),
            current_albedo.packed_accessor<scalar_t, 4, torch::RestrictPtrTraits, size_t>(),
            prev_albedo.packed_accessor<scalar_t, 4, torch::RestrictPtrTraits, size_t>(),
            current_depth.packed_accessor<scalar_t, 4, torch::RestrictPtrTraits, size_t>(),
            prev_depth.packed_accessor<scalar_t, 4, torch::RestrictPtrTraits, size_t>(),
            mvec.packed_accessor<scalar_t, 4, torch::RestrictPtrTraits, size_t>(),
            output.packed_accessor<scalar_t, 4, torch::RestrictPtrTraits, size_t>());
        }));
    }


//spatial mask
template <typename scalar_t>
__global__ void CUSTOM_WSKP_spatial_mask_kernel(
    const torch::PackedTensorAccessor<scalar_t, 3, torch::RestrictPtrTraits, size_t> current_normal,
    const torch::PackedTensorAccessor<scalar_t, 3, torch::RestrictPtrTraits, size_t> current_albedo,
    const torch::PackedTensorAccessor<scalar_t, 3, torch::RestrictPtrTraits, size_t> current_depth,
    torch::PackedTensorAccessor<scalar_t, 2, torch::RestrictPtrTraits, size_t> output) {

    const int h = blockIdx.y * blockDim.y + threadIdx.y;
    const int w = blockIdx.x * blockDim.x + threadIdx.x;

    const int H = current_normal.size(1);
    const int W = current_normal.size(2);

    const float albedo_weight = 0.4;
    const float normal_weight = 0.3;
    const float depth_weight = 0.3;
    const float threshold_k = 0.7;
//     const float threshold_k = 0.6;

    if ( h >= H || w >= W) return;
    // Sobel算子梯度计算
//     float albedo_grad_x = 0.0f, albedo_grad_y = 0.0f;
    float3 albedo_grad_x = make_float3(0.0f,0.0f,0.0f), albedo_grad_y = make_float3(0.0f,0.0f,0.0f);
    float depth_grad_x = 0.0f, depth_grad_y = 0.0f;
    float3 normal_grad_x = make_float3(0.0f,0.0f,0.0f), normal_grad_y = make_float3(0.0f,0.0f,0.0f);

    // 3x3 Sobel算子
        // 边界检查
        int h_l = max(0, h-1); int h_r = min(static_cast<int>(current_albedo.size(1)-1), h+1);
        int w_l = max(0, w-1); int w_r = min(static_cast<int>(current_albedo.size(2)-1), w+1);

        // Albedo梯度
        float3 anll = make_float3(current_albedo[0][h_l][w_l],current_albedo[1][h_l][w_l],current_albedo[2][h_l][w_l]);
        float3 anlr = make_float3(current_albedo[0][h_l][w_r],current_albedo[1][h_l][w_r],current_albedo[2][h_l][w_r]);
        float3 an_l = make_float3(current_albedo[0][h][w_l],current_albedo[1][h][w_l],current_albedo[2][h][w_l]);
        float3 an_r = make_float3(current_albedo[0][h][w_r],current_albedo[1][h][w_r],current_albedo[2][h][w_r]);
        float3 anrl = make_float3(current_albedo[0][h_r][w_l],current_albedo[1][h_r][w_l],current_albedo[2][h_r][w_l]);
        float3 anrr = make_float3(current_albedo[0][h_r][w_r],current_albedo[1][h_r][w_r],current_albedo[2][h_r][w_r]);
        float3 anl_ = make_float3(current_albedo[0][h_l][w],current_albedo[1][h_l][w],current_albedo[2][h_l][w]);
        float3 anr_ = make_float3(current_albedo[0][h_r][w],current_albedo[1][h_r][w],current_albedo[2][h_r][w]);
        albedo_grad_x = -1.0f * anll + 1.0f * anlr +
                         -2.0f * an_l   + 2.0f * an_r +
                         -1.0f * anrl + 1.0f * anrr;

        albedo_grad_y = -1.0f * anll + (-2.0f) * anl_ + (-1.0f) * anlr +
                         1.0f * anrl + 2.0f * anr_ + 1.0f * anrr;

//         albedo_grad_x += -1.0f * static_cast<float>(current_albedo[c][h_l][w_l]) + 1.0f * static_cast<float>(current_albedo[c][h_l][w_r]) +
//                          -2.0f * static_cast<float>(current_albedo[c][h][w_l])   + 2.0f * static_cast<float>(current_albedo[c][h][w_r]) +
//                          -1.0f * static_cast<float>(current_albedo[c][h_r][w_l]) + 1.0f * static_cast<float>(current_albedo[c][h_r][w_r]);
//
//         albedo_grad_y += -1.0f * static_cast<float>(current_albedo[c][h_l][w_l]) - 2.0f * static_cast<float>(current_albedo[c][h_l][w]) - 1.0f * static_cast<float>(current_albedo[c][h_l][w_r]) +
//                          1.0f * static_cast<float>(current_albedo[c][h_r][w_l]) + 2.0f * static_cast<float>(current_albedo[c][h_r][w]) + 1.0f * static_cast<float>(current_albedo[c][h_r][w_r]);

        // Depth梯度 (单通道)
        depth_grad_x = -1.0f * static_cast<float>(current_depth[0][h_l][w_l]) + 1.0f * static_cast<float>(current_depth[0][h_l][w_r]) +
                       -2.0f * static_cast<float>(current_depth[0][h][w_l])   + 2.0f * static_cast<float>(current_depth[0][h][w_r]) +
                       -1.0f * static_cast<float>(current_depth[0][h_r][w_l]) + 1.0f * static_cast<float>(current_depth[0][h_r][w_r]);

        depth_grad_y = -1.0f * static_cast<float>(current_depth[0][h_l][w_l]) - 2.0f * static_cast<float>(current_depth[0][h_l][w]) - 1.0f * static_cast<float>(current_depth[0][h_l][w_r]) +
                       1.0f * static_cast<float>(current_depth[0][h_r][w_l]) + 2.0f * static_cast<float>(current_depth[0][h_r][w]) + 1.0f * static_cast<float>(current_depth[0][h_r][w_r]);

        // Normal梯度
        float3 cnll = make_float3(current_normal[0][h_l][w_l],current_normal[1][h_l][w_l],current_normal[2][h_l][w_l]);
        float3 cnlr = make_float3(current_normal[0][h_l][w_r],current_normal[1][h_l][w_r],current_normal[2][h_l][w_r]);
        float3 cn_l = make_float3(current_normal[0][h][w_l],current_normal[1][h][w_l],current_normal[2][h][w_l]);
        float3 cn_r = make_float3(current_normal[0][h][w_r],current_normal[1][h][w_r],current_normal[2][h][w_r]);
        float3 cnrl = make_float3(current_normal[0][h_r][w_l],current_normal[1][h_r][w_l],current_normal[2][h_r][w_l]);
        float3 cnrr = make_float3(current_normal[0][h_r][w_r],current_normal[1][h_r][w_r],current_normal[2][h_r][w_r]);
        float3 cnl_ = make_float3(current_normal[0][h_l][w],current_normal[1][h_l][w],current_normal[2][h_l][w]);
        float3 cnr_ = make_float3(current_normal[0][h_r][w],current_normal[1][h_r][w],current_normal[2][h_r][w]);
        normal_grad_x = -1.0f * cnll + 1.0f * cnlr +
                         -2.0f * cn_l   + 2.0f * cn_r +
                         -1.0f * cnrl + 1.0f * cnrr;

        normal_grad_y = -1.0f * cnll + (-2.0f) * cnl_ + (-1.0f) * cnlr +
                         1.0f * cnrl + 2.0f * cnr_ + 1.0f * cnrr;

    // 计算梯度幅度
//     float M_albedo = sqrtf(albedo_grad_x*albedo_grad_x + albedo_grad_y*albedo_grad_y);
     float M_albedo = sqrtf(albedo_grad_x.x*albedo_grad_x.x + albedo_grad_x.y*albedo_grad_x.y + albedo_grad_x.z*albedo_grad_x.z +
     albedo_grad_y.x*albedo_grad_y.x + albedo_grad_y.y*albedo_grad_y.y + albedo_grad_y.z*albedo_grad_y.z);
     float M_depth = sqrtf(depth_grad_x*depth_grad_x + depth_grad_y*depth_grad_y);
     float M_normal = sqrtf(normal_grad_x.x*normal_grad_x.x + normal_grad_x.y*normal_grad_x.y + normal_grad_x.z*normal_grad_x.z +
     normal_grad_y.x*normal_grad_y.x + normal_grad_y.y*normal_grad_y.y + normal_grad_y.z*normal_grad_y.z);

    // 加权融合
    float M_fused = albedo_weight * M_albedo +
                    depth_weight * M_depth +
                    normal_weight * M_normal;
//     float M_fused = M_normal;

    // 二值化
    output[h][w] = static_cast<scalar_t>((M_fused >= threshold_k) ? 1.0f : 0.0f);
}


torch::Tensor CUSTOM_WSKP_spatial_mask_cuda(
    torch::Tensor current_normal,
    torch::Tensor current_albedo,
    torch::Tensor current_depth) {

    //创建合并的输出张量 [N,4,H,W]
    auto options = torch::TensorOptions()
        .dtype(current_normal.dtype())
        .device(current_normal.device());
    auto output = torch::zeros({current_normal.size(1),
                              current_normal.size(2)}, options);

    const int height = current_normal.size(1);
    const int width = current_normal.size(2);

    // 使用二维线程块处理空间维度
    const int threads_x = 32;
    const int threads_y = 32;
    const dim3 threads(threads_x, threads_y, 1);
    const dim3 blocks(
        (width + threads_x - 1) / threads_x,
        (height + threads_y - 1) / threads_y);
    bool use_speed = false;
    bool use_shared = false;
    if (use_shared){
        AT_DISPATCH_FLOATING_TYPES(current_normal.type(), "CUSTOM_WSKP_spatial_mask_cuda", ([&] {
        CUSTOM_WSKP_spatial_mask_kernel_shared<scalar_t><<<blocks, threads>>>(
            current_normal.packed_accessor<scalar_t, 3, torch::RestrictPtrTraits, size_t>(),
            current_albedo.packed_accessor<scalar_t, 3, torch::RestrictPtrTraits, size_t>(),
            current_depth.packed_accessor<scalar_t, 3, torch::RestrictPtrTraits, size_t>(),
            output.packed_accessor<scalar_t, 2, torch::RestrictPtrTraits, size_t>());
    }));
    }else{
        AT_DISPATCH_FLOATING_TYPES(current_normal.type(), "CUSTOM_WSKP_spatial_mask_cuda", ([&] {
        CUSTOM_WSKP_spatial_mask_kernel<scalar_t><<<blocks, threads>>>(
            current_normal.packed_accessor<scalar_t, 3, torch::RestrictPtrTraits, size_t>(),
            current_albedo.packed_accessor<scalar_t, 3, torch::RestrictPtrTraits, size_t>(),
            current_depth.packed_accessor<scalar_t, 3, torch::RestrictPtrTraits, size_t>(),
            output.packed_accessor<scalar_t, 2, torch::RestrictPtrTraits, size_t>());
    }));
    }
    return output;
}

