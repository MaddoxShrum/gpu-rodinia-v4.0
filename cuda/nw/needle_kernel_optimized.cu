#include "needle.h"

#if BLOCK_SIZE > 32
#error "The shuffle-based Needleman-Wunsch kernel supports at most one warp per tile."
#elif BLOCK_SIZE == 32
#define NEEDLE_SHUFFLE_MASK 0xffffffffu
#else
#define NEEDLE_SHUFFLE_MASK ((1u << BLOCK_SIZE) - 1u)
#endif

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 300
#error "The shuffle-based Needleman-Wunsch kernel requires compute capability 3.0 or newer."
#endif

__device__ __host__ int
maximum(int a, int b, int c)
{
	int k = a > b ? a : b;
	return k > c ? k : c;
}

__device__ __forceinline__ void
needle_shuffle_tile(int* reference, int* matrix, int cols, int penalty,
                    int block_x, int block_y, int* ref_tile)
{
	const int tx = threadIdx.x;
	const int base = cols * BLOCK_SIZE * block_y + BLOCK_SIZE * block_x;
	const int interior = base + cols + 1;
	const int top = matrix[base + tx + 1];

	for (int ty = 0; ty < BLOCK_SIZE; ++ty)
		ref_tile[ty * BLOCK_SIZE + tx] = reference[interior + ty * cols];
	__syncthreads();

	// Each lane retains its two most recent diagonal values for neighbor shuffles.
	int previous = top;
	int current = top;

	for (int m = 0; m < BLOCK_SIZE; ++m) {
		const int west_from_lane = __shfl_up_sync(NEEDLE_SHUFFLE_MASK, current, 1);
		const int northwest_from_lane = __shfl_up_sync(NEEDLE_SHUFFLE_MASK, previous, 1);

		if (tx <= m) {
			const int row = m - tx;
			const int west = tx == 0 ? matrix[base + cols * (m + 1)] : west_from_lane;
			const int northwest = tx == 0 ? matrix[base + cols * m] : northwest_from_lane;
			const int value = maximum(
				northwest + ref_tile[row * BLOCK_SIZE + tx],
				west - penalty,
				current - penalty);

			matrix[interior + row * cols + tx] = value;
			previous = current;
			current = value;
		}
	}

	for (int m = BLOCK_SIZE - 2; m >= 0; --m) {
		const int north_from_lane = __shfl_down_sync(NEEDLE_SHUFFLE_MASK, current, 1);
		const int northwest_from_lane = __shfl_down_sync(NEEDLE_SHUFFLE_MASK, previous, 1);

		if (tx <= m) {
			const int row = BLOCK_SIZE - tx - 1;
			const int col = tx + BLOCK_SIZE - m - 1;
			const int northwest = m == BLOCK_SIZE - 2 ? previous : northwest_from_lane;
			const int value = maximum(
				northwest + ref_tile[row * BLOCK_SIZE + col],
				current - penalty,
				north_from_lane - penalty);

			matrix[interior + row * cols + col] = value;
			previous = current;
			current = value;
		}
	}
}

__global__ void
needle_cuda_shuffle_1(int* reference, int* matrix, int cols, int penalty,
                      int i, int block_width)
{
	const int bx = blockIdx.x;
	const int block_x = bx;
	const int block_y = i - 1 - bx;
	__shared__ int ref_tile[BLOCK_SIZE * BLOCK_SIZE];

	needle_shuffle_tile(reference, matrix, cols, penalty, block_x, block_y, ref_tile);
}

__global__ void
needle_cuda_shuffle_2(int* reference, int* matrix, int cols, int penalty,
                      int i, int block_width)
{
	const int bx = blockIdx.x;
	const int block_x = bx + block_width - i;
	const int block_y = block_width - bx - 1;
	__shared__ int ref_tile[BLOCK_SIZE * BLOCK_SIZE];

	needle_shuffle_tile(reference, matrix, cols, penalty, block_x, block_y, ref_tile);
}
