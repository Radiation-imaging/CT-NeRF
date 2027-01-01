#include <torch/extension.h>

// backward / grad_input 共用的 grad_out 检查
static void check_grad_out(const torch::Tensor& grad_out)
{
    TORCH_CHECK(grad_out.scalar_type() == torch::kFloat32 && grad_out.is_cuda() &&
                grad_out.is_contiguous(),
                "hashgrid_cuda: grad_out 必须是连续的 CUDA float32 张量");
}

// 通用检查
static void check_common(
    const torch::Tensor& x,
    const torch::Tensor& table,
    const torch::Tensor& offsets,
    const torch::Tensor& primes,
    int64_t hashmap_size)
{
    TORCH_CHECK(x.is_cuda() && table.is_cuda() && offsets.is_cuda() && primes.is_cuda(),
                "hashgrid_cuda: 所有张量必须位于 CUDA 设备上");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32 && table.scalar_type() == torch::kFloat32,
                "hashgrid_cuda: x 与 table 必须是 float32");
    TORCH_CHECK(x.is_contiguous() && table.is_contiguous() && offsets.is_contiguous(),
                "hashgrid_cuda: 张量必须连续");
    TORCH_CHECK(hashmap_size > 0 && (hashmap_size & (hashmap_size - 1)) == 0,
                "hashgrid_cuda: hashmap_size 必须是 2 的幂, 实际为 ", hashmap_size);
}

// backward 入口不接收 table, 单独检查其余输入
static void check_common_no_table(
    const torch::Tensor& x,
    const torch::Tensor& offsets,
    const torch::Tensor& primes,
    int64_t hashmap_size)
{
    TORCH_CHECK(x.is_cuda() && offsets.is_cuda() && primes.is_cuda(),
                "hashgrid_cuda: 所有张量必须位于 CUDA 设备上");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32,
                "hashgrid_cuda: x 必须是 float32");
    TORCH_CHECK(x.is_contiguous() && offsets.is_contiguous(),
                "hashgrid_cuda: 张量必须连续");
    TORCH_CHECK(hashmap_size > 0 && (hashmap_size & (hashmap_size - 1)) == 0,
                "hashgrid_cuda: hashmap_size 必须是 2 的幂, 实际为 ", hashmap_size);
}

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

    check_common(x, table, offsets, primes, hashmap_size);

    // kernel 对每个点写出全部 levels * feat_per_level 个分量, 无需清零
    auto out = torch::empty(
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

    check_common_no_table(x, offsets, primes, hashmap_size);
    check_grad_out(grad_out);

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

    check_common(x, table, offsets, primes, hashmap_size);
    check_grad_out(grad_out);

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
