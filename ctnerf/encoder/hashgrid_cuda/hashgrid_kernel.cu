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
