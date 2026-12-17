/*-----------------------------------------------------------
 ** gaussian_opt.cu -- The program is to solve a linear system Ax = b
 **   by using Gaussian Elimination. The algorithm on page 101
 **   ("Foundations of Parallel Programming") is used.
 **   The sequential version is gaussian.c.  This parallel
 **   implementation converts three independent for() loops
 **   into three Fans.  Use the data file ge_3.dat to verify
 **   the correction of the output.
 **
 ** Written by Andreas Kura, 02/15/95
 ** Modified by Chong-wei Xu, 04/20/95
 ** Modified by Chris Gregg for CUDA, 07/20/2009
 **
 ** OPTIMIZED VARIANT (same algorithm, same results as the original):
 **   - Fan2 maps threadIdx.x to columns (contiguous) and threadIdx.y to
 **     rows, so global accesses coalesce; default block is 32x8, not 4x4.
 **   - Grids are sized per elimination step instead of for the full matrix.
 **   - Per-step cudaThreadSynchronize() calls removed (same-stream kernels
 **     already run in order); one sync + error check after the loop.
 **   - Kernel time measured with cudaEvents.
 **   - m is zeroed on the device (cudaMemset) instead of copied from host.
 **   - Pinned host memory for a and b; m only copied back with -v.
 **   - Error checking on all CUDA calls and file reads; 64-bit indexing.
 **   - Flags: -f file | -s size, -v (print matrices), -q (quiet, default),
 **            -c (verify: print max |Ax-b|).
 **-----------------------------------------------------------
 */
#include <stdio.h>
#include <stdlib.h>
#include <sys/time.h>
#include "cuda.h"
#include <cuda_runtime.h>
#include <string.h>
#include <math.h>

#ifdef TIMING
#include "timing.h"
#endif

#ifdef RD_WG_SIZE_0_0
        #define MAXBLOCKSIZE RD_WG_SIZE_0_0
#elif defined(RD_WG_SIZE_0)
        #define MAXBLOCKSIZE RD_WG_SIZE_0
#elif defined(RD_WG_SIZE)
        #define MAXBLOCKSIZE RD_WG_SIZE
#else
        #define MAXBLOCKSIZE 512
#endif

// 2D block for Fan2: BLOCK_X threads along columns (contiguous in memory),
// BLOCK_Y threads along rows. Override with -DBLOCK_X=.. -DBLOCK_Y=..
#ifndef BLOCK_X
        #define BLOCK_X 32
#endif
#ifndef BLOCK_Y
        #define BLOCK_Y 8
#endif

#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t err_ = (call);                                            \
        if (err_ != cudaSuccess) {                                            \
            fprintf(stderr, "CUDA error at %s:%d: %s (%s)\n",                 \
                    __FILE__, __LINE__, cudaGetErrorString(err_), #call);     \
            exit(EXIT_FAILURE);                                               \
        }                                                                     \
    } while (0)

#ifdef TIMING
struct timeval tv;
struct timeval tv_total_start, tv_total_end;
struct timeval tv_h2d_start, tv_h2d_end;
struct timeval tv_d2h_start, tv_d2h_end;
struct timeval tv_kernel_start, tv_kernel_end;
struct timeval tv_mem_alloc_start, tv_mem_alloc_end;
struct timeval tv_close_start, tv_close_end;
float init_time = 0, mem_alloc_time = 0, h2d_time = 0, kernel_time = 0,
      d2h_time = 0, close_time = 0, total_time = 0;
#endif

int Size = 0;
float *a = NULL, *b = NULL, *finalVec = NULL;
float *m = NULL;          // only allocated when -v is given
int verbose = 0;

FILE *fp = NULL;

void InitProblemOnce(const char *filename);
void ForwardSub();
void BackSub();
__global__ void Fan1(float *m, float *a, int Size, int t);
__global__ void Fan2(float *m, float *a, float *b, int Size, int t);
void InitMat(float *ary, int nrow, int ncol);
void InitAry(float *ary, int ary_size);
void PrintMat(float *ary, int nrow, int ncolumn);
void PrintAry(float *ary, int ary_size);
void PrintDeviceProperties();
void PrintUsage();

double totalKernelMs = 0.0;

static void *pinned_alloc(size_t bytes)
{
	void *p = NULL;
	CUDA_CHECK(cudaMallocHost(&p, bytes));
	return p;
}

static double wall_seconds()
{
	struct timeval t;
	gettimeofday(&t, NULL);
	return (double)t.tv_sec + (double)t.tv_usec * 1e-6;
}

// create both matrix and right hand side, Ke Wang 2013/08/12 11:51:06
void
create_matrix(float *m, int size){
  int i,j;
  float lamda = -0.01;
  float *coe = (float *) malloc((2*(size_t)size-1) * sizeof(float));
  float coe_i =0.0;

  if (!coe) { fprintf(stderr, "malloc failed in create_matrix\n"); exit(EXIT_FAILURE); }

  for (i=0; i < size; i++)
    {
      coe_i = 10*exp(lamda*i);
      j=size-1+i;
      coe[j]=coe_i;
      j=size-1-i;
      coe[j]=coe_i;
    }

  for (i=0; i < size; i++) {
      for (j=0; j < size; j++) {
		m[(size_t)i*size+j]=coe[size-1-i+j];
      }
  }

  free(coe);
}

void PrintUsage()
{
        printf("Usage: gaussian -f filename / -s size [-q] [-v] [-c]\n\n");
        printf("-q (quiet) suppresses printing the matrix and result values (default).\n");
        printf("-v (verbose) prints the matrices and the solution.\n");
        printf("-c (check) prints max |Ax - b| for the computed solution.\n");
        printf("-f (filename) path of input file\n");
        printf("-s (size) size of matrix. Create matrix and rhs in this program \n");
        printf("The first line of the file contains the dimension of the matrix, n.");
        printf("The second line of the file is a newline.\n");
        printf("The next n lines contain n tab separated values for the matrix.");
        printf("The next line of the file is a newline.\n");
        printf("The next line of the file is a 1xn vector with tab separated values.\n");
        printf("The next line of the file is a newline. (optional)\n");
        printf("The final line of the file is the pre-computed solution. (optional)\n");
        printf("Example: matrix4.txt:\n");
        printf("4\n");
        printf("\n");
        printf("-0.6\t-0.5\t0.7\t0.3\n");
        printf("-0.3\t-0.9\t0.3\t0.7\n");
        printf("-0.4\t-0.5\t-0.3\t-0.8\n");
        printf("0.0\t-0.1\t0.2\t0.9\n");
        printf("\n");
        printf("-0.85\t-0.68\t0.24\t-0.53\n");
        printf("\n");
        printf("0.7\t0.0\t-0.4\t-0.5\n");
}

// max |A x - b| using the saved original system (double accumulation).
static void CheckResidual(const float *a0, const float *b0)
{
	double maxres = 0.0;
	for (int i = 0; i < Size; i++) {
		double s = 0.0;
		for (int j = 0; j < Size; j++)
			s += (double)a0[(size_t)Size*i+j] * (double)finalVec[j];
		double r = fabs(s - (double)b0[i]);
		if (r > maxres) maxres = r;
	}
	printf("Max |Ax - b| residual:\t%g\n", maxres);
}

int main(int argc, char *argv[])
{
    printf("WG size of kernel 1 = %d, WG size of kernel 2= %d X %d\n", MAXBLOCKSIZE, BLOCK_X, BLOCK_Y);
    int i, j;
    int check = 0;
    int size_arg = 0;
    const char *filename = NULL;
    char flag;

    if (argc < 2) {
        PrintUsage();
        exit(0);
    }

    PrintDeviceProperties();

    // pass 1: parse flags
    for (i = 1; i < argc; i++) {
      if (argv[i][0] == '-') {
        flag = argv[i][1];
        switch (flag) {
          case 's':
            if (++i >= argc) { PrintUsage(); exit(EXIT_FAILURE); }
            size_arg = atoi(argv[i]);
            break;
          case 'f':
            if (++i >= argc) { PrintUsage(); exit(EXIT_FAILURE); }
            filename = argv[i];
            break;
          case 'q': verbose = 0; break;
          case 'v': verbose = 1; break;
          case 'c': check = 1; break;
          default:
            fprintf(stderr, "Unknown flag: %s\n", argv[i]);
            PrintUsage();
            exit(EXIT_FAILURE);
        }
      }
    }

    // pass 2: build the problem (a file takes priority over -s)
    if (filename) {
        printf("Read file from %s \n", filename);
        InitProblemOnce(filename);
    } else if (size_arg > 1) {
        Size = size_arg;
        printf("Create matrix internally in parse, size = %d \n", Size);
        a = (float *) pinned_alloc((size_t)Size * Size * sizeof(float));
        create_matrix(a, Size);
        b = (float *) pinned_alloc((size_t)Size * sizeof(float));
        for (j = 0; j < Size; j++)
            b[j] = 1.0f;
    } else {
        fprintf(stderr, "Need -f <file> or -s <size> (size > 1).\n");
        PrintUsage();
        exit(EXIT_FAILURE);
    }

    if (verbose) {
        m = (float *) calloc((size_t)Size * Size, sizeof(float));
        if (!m) { fprintf(stderr, "malloc failed for m\n"); exit(EXIT_FAILURE); }
    }

    // keep the original system for the optional residual check
    float *a0 = NULL, *b0 = NULL;
    if (check) {
        a0 = (float *) malloc((size_t)Size * Size * sizeof(float));
        b0 = (float *) malloc((size_t)Size * sizeof(float));
        if (!a0 || !b0) { fprintf(stderr, "malloc failed for check copies\n"); exit(EXIT_FAILURE); }
        memcpy(a0, a, (size_t)Size * Size * sizeof(float));
        memcpy(b0, b, (size_t)Size * sizeof(float));
    }

    //begin timing
    double t_start = wall_seconds();

    // run kernels
    ForwardSub();

    //end timing
    double time_total = wall_seconds() - t_start;

    if (verbose) {
        printf("Matrix m is: \n");
        PrintMat(m, Size, Size);

        printf("Matrix a is: \n");
        PrintMat(a, Size, Size);

        printf("Array b is: \n");
        PrintAry(b, Size);
    }
    BackSub();
    if (verbose) {
        printf("The final solution is: \n");
        PrintAry(finalVec,Size);
    }
    printf("\nTime total (including memory transfers)\t%f sec\n", time_total);
    printf("Time for CUDA kernels:\t%f sec\n", totalKernelMs * 1e-3);

    if (check)
        CheckResidual(a0, b0);

    CUDA_CHECK(cudaFreeHost(a));
    CUDA_CHECK(cudaFreeHost(b));
    free(m);
    free(finalVec);
    free(a0);
    free(b0);

#ifdef  TIMING
		printf("Exec: %f\n", kernel_time);
#endif
    return 0;
}
/*------------------------------------------------------
 ** PrintDeviceProperties
 **-----------------------------------------------------
 */
void PrintDeviceProperties(){
	cudaDeviceProp deviceProp;
	int nDevCount = 0;

	cudaGetDeviceCount( &nDevCount );
	printf( "Total Device found: %d", nDevCount );
	for (int nDeviceIdx = 0; nDeviceIdx < nDevCount; ++nDeviceIdx )
	{
	    memset( &deviceProp, 0, sizeof(deviceProp));
	    if( cudaSuccess == cudaGetDeviceProperties(&deviceProp, nDeviceIdx))
	        {
				printf( "\nDevice Name \t\t - %s ", deviceProp.name );
			    printf( "\n**************************************");
			    printf( "\nTotal Global Memory\t\t\t - %zu KB", (size_t)(deviceProp.totalGlobalMem/1024) );
			    printf( "\nShared memory available per block \t - %zu KB", (size_t)(deviceProp.sharedMemPerBlock/1024) );
			    printf( "\nNumber of registers per thread block \t - %d", deviceProp.regsPerBlock );
			    printf( "\nWarp size in threads \t\t\t - %d", deviceProp.warpSize );
			    printf( "\nMemory Pitch \t\t\t\t - %zu bytes", deviceProp.memPitch );
			    printf( "\nMaximum threads per block \t\t - %d", deviceProp.maxThreadsPerBlock );
			    printf( "\nMaximum Thread Dimension (block) \t - %d %d %d", deviceProp.maxThreadsDim[0], deviceProp.maxThreadsDim[1], deviceProp.maxThreadsDim[2] );
			    printf( "\nMaximum Thread Dimension (grid) \t - %d %d %d", deviceProp.maxGridSize[0], deviceProp.maxGridSize[1], deviceProp.maxGridSize[2] );
			    printf( "\nTotal constant memory \t\t\t - %zu bytes", deviceProp.totalConstMem );
			    printf( "\nCUDA ver \t\t\t\t - %d.%d", deviceProp.major, deviceProp.minor );
			    printf( "\nTexture Alignment \t\t\t - %zu bytes", deviceProp.textureAlignment );
			    printf( "\nNumber of Multi processors \t\t - %d\n\n", deviceProp.multiProcessorCount );
			}
	    else
	        printf( "\n%s", cudaGetErrorString(cudaGetLastError()));
	}
}


/*------------------------------------------------------
 ** InitProblemOnce -- Initialize all of matrices and
 ** vectors by opening a data file specified by the user.
 **
 ** a and b live in pinned host memory.
 **------------------------------------------------------
 */
void InitProblemOnce(const char *filename)
{
	fp = fopen(filename, "r");
	if (!fp) {
		fprintf(stderr, "Cannot open input file %s\n", filename);
		exit(EXIT_FAILURE);
	}

	if (fscanf(fp, "%d", &Size) != 1 || Size < 2) {
		fprintf(stderr, "Bad matrix dimension in %s\n", filename);
		exit(EXIT_FAILURE);
	}

	a = (float *) pinned_alloc((size_t)Size * Size * sizeof(float));
	InitMat(a, Size, Size);

	b = (float *) pinned_alloc((size_t)Size * sizeof(float));
	InitAry(b, Size);

	fclose(fp);
	fp = NULL;
}

/*-------------------------------------------------------
 ** Fan1() -- Calculate multiplier matrix
 ** One thread per row below the pivot. Index r runs from
 ** 0 to Size-2-t; the real row is r + t + 1.
 **-------------------------------------------------------
 */
__global__ void Fan1(float *m_cuda, float *a_cuda, int Size, int t)
{
	int r = blockDim.x * blockIdx.x + threadIdx.x;
	if (r >= Size - 1 - t) return;

	size_t row = (size_t)(r + t + 1);
	m_cuda[(size_t)Size * row + t] =
		a_cuda[(size_t)Size * row + t] / a_cuda[(size_t)Size * t + t];
}

/*-------------------------------------------------------
 ** Fan2() -- Modify the matrix A into LUD
 **
 ** threadIdx.x -> column (contiguous in memory => coalesced)
 ** threadIdx.y -> row
 ** Active region at step t: rows t+1..Size-1, columns t..Size-1.
 **-------------------------------------------------------
 */
__global__ void Fan2(float *m_cuda, float *a_cuda, float *b_cuda, int Size, int t)
{
	int col = blockIdx.x * blockDim.x + threadIdx.x + t;
	int row = blockIdx.y * blockDim.y + threadIdx.y + t + 1;
	if (row >= Size || col >= Size) return;

	float mult = m_cuda[(size_t)Size * row + t];   // same address across x: broadcast
	a_cuda[(size_t)Size * row + col] -= mult * a_cuda[(size_t)Size * t + col];

	// the thread on the pivot column also updates the right-hand side
	if (col == t)
		b_cuda[row] -= mult * b_cuda[t];
}

/*------------------------------------------------------
 ** ForwardSub() -- Forward substitution of Gaussian
 ** elimination.
 **------------------------------------------------------
 */
void ForwardSub()
{
	int t;
	float *m_cuda, *a_cuda, *b_cuda;
	size_t mat_bytes = (size_t)Size * Size * sizeof(float);
	size_t vec_bytes = (size_t)Size * sizeof(float);

	// allocate memory on GPU
	CUDA_CHECK(cudaMalloc((void **) &m_cuda, mat_bytes));
	CUDA_CHECK(cudaMalloc((void **) &a_cuda, mat_bytes));
	CUDA_CHECK(cudaMalloc((void **) &b_cuda, vec_bytes));

	// m starts as all zeros: clear it on the device, no host copy needed
	CUDA_CHECK(cudaMemset(m_cuda, 0, mat_bytes));
	CUDA_CHECK(cudaMemcpy(a_cuda, a, mat_bytes, cudaMemcpyHostToDevice));
	CUDA_CHECK(cudaMemcpy(b_cuda, b, vec_bytes, cudaMemcpyHostToDevice));

	dim3 blk1d(MAXBLOCKSIZE);
	dim3 blk2d(BLOCK_X, BLOCK_Y);

	cudaEvent_t ev_start, ev_stop;
	CUDA_CHECK(cudaEventCreate(&ev_start));
	CUDA_CHECK(cudaEventCreate(&ev_stop));

#ifdef  TIMING
	gettimeofday(&tv_kernel_start, NULL);
#endif

	CUDA_CHECK(cudaEventRecord(ev_start, 0));
	for (t = 0; t < (Size - 1); t++) {
		int rows = Size - 1 - t;   // rows below the pivot
		int cols = Size - t;       // columns from the pivot rightward

		dim3 grid1d((rows + MAXBLOCKSIZE - 1) / MAXBLOCKSIZE);
		dim3 grid2d((cols + BLOCK_X - 1) / BLOCK_X,
		            (rows + BLOCK_Y - 1) / BLOCK_Y);

		// same stream => Fan2 starts after Fan1, next step after this one
		Fan1<<<grid1d, blk1d>>>(m_cuda, a_cuda, Size, t);
		Fan2<<<grid2d, blk2d>>>(m_cuda, a_cuda, b_cuda, Size, t);
	}
	CUDA_CHECK(cudaEventRecord(ev_stop, 0));
	CUDA_CHECK(cudaGetLastError());                 // launch errors
	CUDA_CHECK(cudaEventSynchronize(ev_stop));      // execution errors

	float ms = 0.0f;
	CUDA_CHECK(cudaEventElapsedTime(&ms, ev_start, ev_stop));
	totalKernelMs = ms;
	CUDA_CHECK(cudaEventDestroy(ev_start));
	CUDA_CHECK(cudaEventDestroy(ev_stop));

#ifdef  TIMING
	gettimeofday(&tv_kernel_end, NULL);
	tvsub(&tv_kernel_end, &tv_kernel_start, &tv);
	kernel_time += tv.tv_sec * 1000.0 + (float) tv.tv_usec / 1000.0;
#endif

	// copy memory back to CPU (m only if it will be printed)
	CUDA_CHECK(cudaMemcpy(a, a_cuda, mat_bytes, cudaMemcpyDeviceToHost));
	CUDA_CHECK(cudaMemcpy(b, b_cuda, vec_bytes, cudaMemcpyDeviceToHost));
	if (m)
		CUDA_CHECK(cudaMemcpy(m, m_cuda, mat_bytes, cudaMemcpyDeviceToHost));

	CUDA_CHECK(cudaFree(m_cuda));
	CUDA_CHECK(cudaFree(a_cuda));
	CUDA_CHECK(cudaFree(b_cuda));
}

/*------------------------------------------------------
 ** BackSub() -- Backward substitution
 **------------------------------------------------------
 */

void BackSub()
{
	// create a new vector to hold the final answer
	finalVec = (float *) malloc(Size * sizeof(float));
	if (!finalVec) { fprintf(stderr, "malloc failed for finalVec\n"); exit(EXIT_FAILURE); }
	// solve "bottom up"
	int i,j;
	for(i=0;i<Size;i++){
		finalVec[Size-i-1]=b[Size-i-1];
		for(j=0;j<i;j++)
		{
			finalVec[Size-i-1]-=*(a+(size_t)Size*(Size-i-1)+(Size-j-1)) * finalVec[Size-j-1];
		}
		finalVec[Size-i-1]=finalVec[Size-i-1]/ *(a+(size_t)Size*(Size-i-1)+(Size-i-1));
	}
}

void InitMat(float *ary, int nrow, int ncol)
{
	int i, j;

	for (i=0; i<nrow; i++) {
		for (j=0; j<ncol; j++) {
			if (fscanf(fp, "%f", ary+(size_t)Size*i+j) != 1) {
				fprintf(stderr, "Unexpected end of matrix data at (%d,%d)\n", i, j);
				exit(EXIT_FAILURE);
			}
		}
	}
}

/*------------------------------------------------------
 ** PrintMat() -- Print the contents of the matrix
 **------------------------------------------------------
 */
void PrintMat(float *ary, int nrow, int ncol)
{
	int i, j;

	for (i=0; i<nrow; i++) {
		for (j=0; j<ncol; j++) {
			printf("%8.2f ", *(ary+(size_t)Size*i+j));
		}
		printf("\n");
	}
	printf("\n");
}

/*------------------------------------------------------
 ** InitAry() -- Initialize the array (vector) by reading
 ** data from the data file
 **------------------------------------------------------
 */
void InitAry(float *ary, int ary_size)
{
	int i;

	for (i=0; i<ary_size; i++) {
		if (fscanf(fp, "%f", &ary[i]) != 1) {
			fprintf(stderr, "Unexpected end of vector data at %d\n", i);
			exit(EXIT_FAILURE);
		}
	}
}

/*------------------------------------------------------
 ** PrintAry() -- Print the contents of the array (vector)
 **------------------------------------------------------
 */
void PrintAry(float *ary, int ary_size)
{
	int i;
	for (i=0; i<ary_size; i++) {
		printf("%.2f ", ary[i]);
	}
	printf("\n\n");
}
