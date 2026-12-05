#include <torch/extension.h>

void hashgrid_launcher(
    torch::Tensor x,
    torch::Tensor table,
    torch::Tensor offsets,
    torch::Tensor primes,
    torch::Tensor out,

    int dim,
    int levels,
    int hashmap_size,
    int feat_per_level,
    int n_vertices,

    float base_resolution,
    float per_level_scale
);

void hashgrid_backward_launcher(
    torch::Tensor x,
    torch::Tensor grad_out,
    torch::Tensor offsets,
    torch::Tensor primes,
    torch::Tensor grad_table,

    int dim,
    int levels,
    int hashmap_size,
    int feat_per_level,
    int n_vertices,

    float base_resolution,
    float per_level_scale
);

void hashgrid_grad_input_launcher(
    torch::Tensor x,
    torch::Tensor grad_out,
    torch::Tensor table,
    torch::Tensor offsets,
    torch::Tensor primes,
    torch::Tensor grad_x,

    int dim,
    int levels,
    int hashmap_size,
    int feat_per_level,
    int n_vertices,

    float base_resolution,
    float per_level_scale
);

torch::Tensor forward(
    torch::Tensor x,
    torch::Tensor table,
    torch::Tensor offsets,
    torch::Tensor primes,

    int dim,
    int levels,
    int hashmap_size,
    int feat_per_level,

    float base_resolution,
    float per_level_scale
)
{
    int N = x.size(0);

    auto out = torch::zeros(
        {N, levels * feat_per_level},
        x.options()
    );

    int n_vertices = 1 << dim;

    hashgrid_launcher(
        x,table,offsets,primes,out,
        dim,levels,hashmap_size,
        feat_per_level,n_vertices,
        base_resolution,
        per_level_scale
    );

    return out;
}

torch::Tensor backward(
    torch::Tensor x,
    torch::Tensor grad_out,
    torch::Tensor offsets,
    torch::Tensor primes,

    int dim,
    int levels,
    int hashmap_size,
    int feat_per_level,

    float base_resolution,
    float per_level_scale
)
{
    int n_vertices = 1 << dim;

    auto grad_table = torch::zeros(
        {levels * hashmap_size, feat_per_level},
        x.options()
    );

    hashgrid_backward_launcher(
        x,
        grad_out,
        offsets,
        primes,
        grad_table,

        dim,
        levels,
        hashmap_size,
        feat_per_level,
        n_vertices,

        base_resolution,
        per_level_scale
    );

    return grad_table;
}

// 计算输出对输入坐标 x 的梯度, 与 backward (对 hash 表的梯度) 相互独立.
// 供位姿自校准等需要对输入坐标求导的场景使用.
torch::Tensor grad_input(
    torch::Tensor x,
    torch::Tensor grad_out,
    torch::Tensor table,
    torch::Tensor offsets,
    torch::Tensor primes,

    int dim,
    int levels,
    int hashmap_size,
    int feat_per_level,

    float base_resolution,
    float per_level_scale
)
{
    int N = x.size(0);

    int n_vertices = 1 << dim;

    // kernel 内逐分量直接赋值, 无需清零
    auto grad_x = torch::empty(
        {N, dim},
        x.options()
    );

    hashgrid_grad_input_launcher(
        x,
        grad_out,
        table,
        offsets,
        primes,
        grad_x,

        dim,
        levels,
        hashmap_size,
        feat_per_level,
        n_vertices,

        base_resolution,
        per_level_scale
    );

    return grad_x;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("forward", &forward);
    m.def("backward", &backward);
    m.def("grad_input", &grad_input);
}
