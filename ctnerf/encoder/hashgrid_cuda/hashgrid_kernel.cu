#include <torch/extension.h>
#include <cuda_runtime.h>

__device__ inline uint32_t hash_func(
    const int* coord,
    const int64_t* primes,
    int dim,
    int hashmap_size)
{
    uint64_t h = 0;

    for(int i = 0; i < dim; i++)
        h ^= coord[i] * primes[i];

    return h % hashmap_size;
}


__global__ void hashgrid_kernel(
    const float* x,
    const float* table,
    const int32_t* offsets,
    const int64_t* primes,

    float* out,

    int N,
    int dim,
    int levels,
    int hashmap_size,
    int feat_per_level,
    int n_vertices,

    float base_resolution,
    float per_level_scale
)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if(idx >= N) return;

    const float* p = x + idx * dim;

    float frac[3];
    int voxel[3];

    for(int level=0; level<levels; level++)
    {
        float res = base_resolution * powf(per_level_scale, level);

        for(int d=0; d<dim; d++)
        {
            float pos = p[d] * res;

            voxel[d] = floorf(pos);

            frac[d] = pos - voxel[d];
        }

        float feat[16] = {0};

        for(int v=0; v<n_vertices; v++)
        {
            int coord[3];

            for(int d=0; d<dim; d++)
                coord[d] = voxel[d] + offsets[v*dim + d];

            uint32_t h = hash_func(
                coord,
                primes,
                dim,
                hashmap_size
            );

            const float* emb =
                table +
                (level * hashmap_size + h) * feat_per_level;

            float w = 1.0;

            for(int d=0; d<dim; d++)
            {
                float t =
                    offsets[v*dim + d]
                    ? frac[d]
                    : (1 - frac[d]);

                w *= t;
            }

            for(int f=0; f<feat_per_level; f++)
                feat[f] += w * emb[f];
        }

        float* out_ptr =
            out + idx*(levels*feat_per_level)
            + level*feat_per_level;

        for(int f=0; f<feat_per_level; f++)
            out_ptr[f] = feat[f];
    }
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
)
{
    int N = x.size(0);

    int threads = 256;
    int blocks = (N + threads - 1) / threads;

    hashgrid_kernel<<<blocks, threads>>>(
        x.data_ptr<float>(),
        table.data_ptr<float>(),
        offsets.data_ptr<int32_t>(),
        primes.data_ptr<int64_t>(),
        out.data_ptr<float>(),

        N,
        dim,
        levels,
        hashmap_size,
        feat_per_level,
        n_vertices,

        base_resolution,
        per_level_scale
    );
}


__global__ void hashgrid_backward_kernel(
    const float* x,
    const float* grad_out,
    const int32_t* offsets,
    const int64_t* primes,

    float* grad_table,

    int N,
    int dim,
    int levels,
    int hashmap_size,
    int feat_per_level,
    int n_vertices,

    float base_resolution,
    float per_level_scale
)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if(idx >= N) return;

    const float* p = x + idx * dim;

    float frac[3];
    int voxel[3];

    for(int level=0; level<levels; level++)
    {
        float res = base_resolution * powf(per_level_scale, level);

        for(int d=0; d<dim; d++)
        {
            float pos = p[d] * res;
            voxel[d] = floorf(pos);
            frac[d] = pos - voxel[d];
        }

        const float* grad_out_ptr =
            grad_out + idx*(levels*feat_per_level)
            + level*feat_per_level;

        for(int v=0; v<n_vertices; v++)
        {
            int coord[3];

            for(int d=0; d<dim; d++)
                coord[d] = voxel[d] + offsets[v*dim + d];

            uint32_t h = hash_func(
                coord,
                primes,
                dim,
                hashmap_size
            );

            float w = 1.0;

            for(int d=0; d<dim; d++)
            {
                float t =
                    offsets[v*dim + d]
                    ? frac[d]
                    : (1 - frac[d]);

                w *= t;
            }

            float* grad_ptr =
                grad_table +
                (level * hashmap_size + h) * feat_per_level;

            for(int f=0; f<feat_per_level; f++)
            {
                atomicAdd(
                    &grad_ptr[f],
                    w * grad_out_ptr[f]
                );
            }
        }
    }
}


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
)
{
    int N = x.size(0);

    int threads = 256;
    int blocks = (N + threads - 1) / threads;

    hashgrid_backward_kernel<<<blocks, threads>>>(
        x.data_ptr<float>(),
        grad_out.data_ptr<float>(),
        offsets.data_ptr<int32_t>(),
        primes.data_ptr<int64_t>(),
        grad_table.data_ptr<float>(),

        N,
        dim,
        levels,
        hashmap_size,
        feat_per_level,
        n_vertices,

        base_resolution,
        per_level_scale
    );
}


// 输入坐标梯度核函数
//
// out[i, l, f] = Σ_v ( Π_d t_{v,d} ) · table[l·hashmap_size + h_v, f],
// 其中 t_{v,d} = offsets[v,d] ? frac_d : (1 - frac_d), frac_d = x_d·res − ⌊x_d·res⌋,
// 因此 ∂out/∂x_d = Σ_v ( Π_{d'≠d} t_{v,d'} ) · (±res) · table[..., f],
// 符号由 offsets[v,d] 决定 (∂t_{v,d}/∂x_d = ±res).
// 每个 thread 负责一个输入点, grad_x 各分量独立累加, 无需 atomicAdd.
__global__ void hashgrid_grad_input_kernel(
    const float* x,
    const float* grad_out,
    const float* table,
    const int32_t* offsets,
    const int64_t* primes,

    float* grad_x,

    int N,
    int dim,
    int levels,
    int hashmap_size,
    int feat_per_level,
    int n_vertices,

    float base_resolution,
    float per_level_scale
)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if(idx >= N) return;

    const float* p = x + idx * dim;

    float gx[3] = {0.f, 0.f, 0.f};

    float frac[3];
    int voxel[3];

    for(int level=0; level<levels; level++)
    {
        float res = base_resolution * powf(per_level_scale, level);

        for(int d=0; d<dim; d++)
        {
            float pos = p[d] * res;

            voxel[d] = floorf(pos);

            frac[d] = pos - voxel[d];
        }

        const float* grad_out_ptr =
            grad_out + idx*(levels*feat_per_level)
            + level*feat_per_level;

        for(int v=0; v<n_vertices; v++)
        {
            int coord[3];

            for(int d=0; d<dim; d++)
                coord[d] = voxel[d] + offsets[v*dim + d];

            uint32_t h = hash_func(
                coord,
                primes,
                dim,
                hashmap_size
            );

            const float* emb =
                table +
                (level * hashmap_size + h) * feat_per_level;

            // 该顶点各维的插值系数 t_d
            float t[3];

            for(int d=0; d<dim; d++)
            {
                t[d] =
                    offsets[v*dim + d]
                    ? frac[d]
                    : (1 - frac[d]);
            }

            // Σ_f emb[f]·grad_out[f], 与维无关, 提出循环外层
            float gsum = 0.0;

            for(int f=0; f<feat_per_level; f++)
                gsum += emb[f] * grad_out_ptr[f];

            for(int d=0; d<dim; d++)
            {
                // w_others = Π_{d'≠d} t_{d'}, 逐维累乘, 避免除零
                float w_others = 1.0;

                for(int dp=0; dp<dim; dp++)
                {
                    if(dp != d)
                        w_others *= t[dp];
                }

                // ∂t_d/∂x_d = ±res
                float s =
                    offsets[v*dim + d]
                    ? res
                    : -res;

                gx[d] += w_others * s * gsum;
            }
        }
    }

    for(int d=0; d<dim; d++)
        grad_x[idx*dim + d] = gx[d];
}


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
)
{
    int N = x.size(0);

    int threads = 256;
    int blocks = (N + threads - 1) / threads;

    hashgrid_grad_input_kernel<<<blocks, threads>>>(
        x.data_ptr<float>(),
        grad_out.data_ptr<float>(),
        table.data_ptr<float>(),
        offsets.data_ptr<int32_t>(),
        primes.data_ptr<int64_t>(),
        grad_x.data_ptr<float>(),

        N,
        dim,
        levels,
        hashmap_size,
        feat_per_level,
        n_vertices,

        base_resolution,
        per_level_scale
    );
}
