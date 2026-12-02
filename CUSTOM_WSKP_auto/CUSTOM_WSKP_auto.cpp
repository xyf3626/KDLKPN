#include <torch/extension.h>

#include <vector>

// CUDA forward declarations

torch::Tensor CUSTOM_WSKP_auto_cuda_forward(
    torch::Tensor input,
    torch::Tensor albedo,
    torch::Tensor guidemap,
    torch::Tensor alpha);

torch::Tensor CUSTOM_WSKP_time_mask_cuda(
    torch::Tensor current_normal,
    torch::Tensor prev_normal,
    torch::Tensor current_albedo,
    torch::Tensor prev_albedo,
    torch::Tensor current_depth,
    torch::Tensor prev_depth,
    torch::Tensor mvec);

torch::Tensor CUSTOM_WSKP_spatial_mask_cuda(
    torch::Tensor current_normal,
    torch::Tensor current_albedo,
    torch::Tensor current_depth);


// C++ interface

#define CHECK_CUDA(x) TORCH_CHECK(x.type().is_cuda(), #x " must be a CUDA tensor")
#define CHECK_CONTIGUOUS(x) TORCH_CHECK(x.is_contiguous(), #x " must be contiguous")
#define CHECK_INPUT(x) CHECK_CUDA(x); CHECK_CONTIGUOUS(x)

torch::Tensor CUSTOM_WSKP_auto_forward(
        torch::Tensor input,
        torch::Tensor albedo,
        torch::Tensor guidemap,
        torch::Tensor alpha) {
    CHECK_INPUT(input);
    CHECK_INPUT(albedo);
    CHECK_INPUT(guidemap);
    CHECK_INPUT(alpha);

    return CUSTOM_WSKP_auto_cuda_forward(input, albedo, guidemap, alpha);
}

torch::Tensor CUSTOM_WSKP_time_mask(
    torch::Tensor current_normal,
    torch::Tensor prev_normal,
    torch::Tensor current_albedo,
    torch::Tensor prev_albedo,
    torch::Tensor current_depth,
    torch::Tensor prev_depth,
    torch::Tensor mvec) {
    CHECK_INPUT(current_normal);
    CHECK_INPUT(prev_normal);
    CHECK_INPUT(current_albedo);
    CHECK_INPUT(prev_albedo);
    CHECK_INPUT(current_depth);
    CHECK_INPUT(prev_depth);
    CHECK_INPUT(mvec);

    return CUSTOM_WSKP_time_mask_cuda(current_normal, prev_normal,  current_albedo, prev_albedo, current_depth, prev_depth,mvec);
}

torch::Tensor CUSTOM_WSKP_spatial_mask(
    torch::Tensor current_normal,
    torch::Tensor current_albedo,
    torch::Tensor current_depth) {
    CHECK_INPUT(current_normal);
    CHECK_INPUT(current_albedo);
    CHECK_INPUT(current_depth);

    return CUSTOM_WSKP_spatial_mask_cuda(current_normal, current_albedo, current_depth);
}



PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &CUSTOM_WSKP_auto_forward, "CUSTOM_WSKP_auto forward (CUDA)");
    m.def("compute_time_mask", &CUSTOM_WSKP_time_mask, "Compute time mask using motion vectors");
    m.def("compute_spatial_mask", &CUSTOM_WSKP_spatial_mask, "Compute spatial mask using motion vectors");
}