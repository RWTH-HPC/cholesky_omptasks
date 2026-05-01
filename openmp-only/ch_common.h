#ifndef _BENCH_CHOLESKY_COMMON_
#define _BENCH_CHOLESKY_COMMON_

#include <mkl.h>
#include <omp.h>

#include <scorep/SCOREP_User.h>

SCOREP_USER_REGION_DEFINE( scorep_parallel_region )
SCOREP_USER_REGION_DEFINE( scorep_single_region )
SCOREP_USER_REGION_DEFINE( scorep_cholesky_single_region )
SCOREP_USER_REGION_DEFINE( scorep_gemm_region )
SCOREP_USER_REGION_DEFINE( scorep_syrk_region )
SCOREP_USER_REGION_DEFINE( scorep_trsm_region )
SCOREP_USER_REGION_DEFINE( scorep_potrf_region )
SCOREP_USER_REGION_DEFINE( scorep_first_gemm_region )
SCOREP_USER_REGION_DEFINE( scorep_later_gemm_region )
SCOREP_USER_REGION_DEFINE( scorep_comm_task_region )
SCOREP_USER_REGION_DEFINE( scorep_init_tile_region )
SCOREP_USER_REGION_DEFINE( scorep_Ans_calc_region )


//#define DEBUG

#ifdef _USE_HBW
#include <hbwmalloc.h>
#endif

void dgemm_(const char *transa, const char *transb, int *l, int *n, int *m,
            double *alpha, const void *a, int *lda, void *b, int *ldb,
            double *beta, void *c, int *ldc);

void dtrsm_(char *side, char *uplo, char *transa, char *diag, int *m, int *n,
            double *alpha, double *a, int *lda, double *b, int *ldb);

void dsyrk_(char *uplo, char *trans, int *n, int *k, double *alpha, double *a,
            int *lda, double *beta, double *c, int *ldc);

void cholesky_single(const int ts, const int nt, double *A[nt][nt]);

void omp_potrf(double *const A, int ts, int ld);
void omp_trsm(double *A, double *B, int ts, int ld);
void omp_gemm(double *A, double *B, double *C, int ts, int ld);
void omp_syrk(double *A, double *B, int ts, int ld);


#ifdef MAIN
int np;
int mype;
int num_threads;
#else
extern int np;
extern int mype;
extern int num_threads;
#endif

#endif
