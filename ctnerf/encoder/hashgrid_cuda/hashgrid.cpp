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

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("forward", &forward);
    m.def("backward", &backward);
}
