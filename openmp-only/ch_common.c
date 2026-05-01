
#define MAIN

#include <assert.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <time.h>
#include "omp.h"

#include "ch_common.h"
#include "cholesky.h"

static void get_block_rank(int *block_rank, int nt);

#ifdef USE_TSAN_ANNOTATIONS
#define TsanMemoryReadGetPC(addr, size) __tsan_read_range_pc(addr, size, __builtin_return_address(0))
#define TsanMemoryWriteGetPC(addr, size) __tsan_write_range_pc(addr, size, __builtin_return_address(0))
void __tsan_read_range_pc(void *addr, unsigned long size, void *pc);
void __tsan_write_range_pc(void *addr, unsigned long size, void *pc);
#else
#define TsanMemoryReadGetPC(addr, size)
#define TsanMemoryWriteGetPC(addr, size)
#endif

#define lowTaskPrio 2
#define highTaskPrio 1

void omp_potrf(double *const A, int ts, int ld) {
  static int INFO;
  static const char L = 'L';
  TsanMemoryWriteGetPC(A, sizeof(double)*ts*ts);
  dpotrf_(&L, &ts, A, &ld, &INFO);
}
void omp_trsm(double *A, double *B, int ts, int ld) {
  static char LO = 'L', TR = 'T', NU = 'N', RI = 'R';
  static double DONE = 1.0;
  TsanMemoryReadGetPC(A, sizeof(double)*ts*ts);
  TsanMemoryWriteGetPC(B, sizeof(double)*ts*ts);
  dtrsm_(&RI, &LO, &TR, &NU, &ts, &ts, &DONE, A, &ld, B, &ld);
}
void omp_gemm(double *A, double *B, double *C, int ts, int ld) {
  static const char TR = 'T', NT = 'N';
  static double DONE = 1.0, DMONE = -1.0;
  TsanMemoryReadGetPC(A, sizeof(double)*ts*ts);
  TsanMemoryReadGetPC(B, sizeof(double)*ts*ts);
  TsanMemoryWriteGetPC(C, sizeof(double)*ts*ts);
  dgemm_(&NT, &TR, &ts, &ts, &ts, &DMONE, A, &ld, B, &ld, &DONE, C, &ld);
}
void omp_syrk(double *A, double *B, int ts, int ld) {
  static char LO = 'L', NT = 'N';
  static double DONE = 1.0, DMONE = -1.0;
  TsanMemoryReadGetPC(A, sizeof(double)*ts*ts);
  TsanMemoryWriteGetPC(B, sizeof(double)*ts*ts);
  dsyrk_(&LO, &NT, &ts, &ts, &DMONE, A, &ld, &DONE, B, &ld);
}

void cholesky_single(const int ts, const int nt, double *A[nt][nt]) {
  for (int k = 0; k < nt; k++) {
#ifdef USE_NANOS6
#pragma oss task depend(out : A[k][k]) priority(lowTaskPrio) ompx_name("potrf")
#else
#pragma omp task depend(out : A[k][k]) priority(lowTaskPrio) ompx_name("potrf")
#endif
    { 
      SCOREP_USER_REGION_BEGIN( scorep_potrf_region, "potrf", SCOREP_USER_REGION_TYPE_COMMON)
      omp_potrf(A[k][k], ts, ts);
#ifdef DEBUG
      if (mype == 0)
        printf("potrf:out:A[%d][%d]\n", k, k);
#endif
      SCOREP_USER_REGION_END( scorep_potrf_region)
    }
    for (int i = k + 1; i < nt; i++) {
#ifdef USE_NANOS6
#pragma oss task depend(in : A[k][k]) depend(out : A[k][i]) priority(lowTaskPrio) ompx_name("trsm")
#else
#pragma omp task depend(in : A[k][k]) depend(out : A[k][i]) priority(lowTaskPrio) ompx_name("trsm")
#endif
      {
        SCOREP_USER_REGION_BEGIN( scorep_trsm_region, "trsm", SCOREP_USER_REGION_TYPE_COMMON)
        omp_trsm(A[k][k], A[k][i], ts, ts);
#ifdef DEBUG
        if (mype == 0)
          printf("trsm :in:A[%d][%d]:out:A[%d][%d]\n", k, k, k, i);
#endif
        SCOREP_USER_REGION_END( scorep_trsm_region)
      }
    }
    for (int i = k + 1; i < nt; i++) {
      for (int j = k + 1; j < i; j++) {
        if ((i==k+1) && (j==k+1))
        {
#ifdef USE_NANOS6
#pragma oss task depend(in : A[k][i], A[k][j]) depend(out : A[j][i]) priority(lowTaskPrio) ompx_name("good-gemm")
#else
#pragma omp task depend(in : A[k][i], A[k][j]) depend(out : A[j][i]) priority(lowTaskPrio) ompx_name("good-gemm")
#endif
          {
            SCOREP_USER_REGION_BEGIN( scorep_first_gemm_region, "first_gemm", SCOREP_USER_REGION_TYPE_COMMON)
            omp_gemm(A[k][i], A[k][j], A[j][i], ts, ts);
#ifdef DEBUG
            if (mype == 0)
              printf("gemm :in:A[%d][%d]:A[%d][%d]:out:A[%d][%d]\n", k, i, k, j,
                    j, i);
#endif
            SCOREP_USER_REGION_END( scorep_first_gemm_region)
          }
        }
        else 
        {
#ifdef USE_NANOS6
#pragma oss task depend(in : A[k][i], A[k][j]) depend(out : A[j][i]) priority(highTaskPrio) ompx_name("bad-gemm")
#else
#pragma omp task depend(in : A[k][i], A[k][j]) depend(out : A[j][i]) priority(highTaskPrio) ompx_name("bad-gemm")
#endif       
          {
            SCOREP_USER_REGION_BEGIN( scorep_later_gemm_region, "later_gemm", SCOREP_USER_REGION_TYPE_COMMON)
            omp_gemm(A[k][i], A[k][j], A[j][i], ts, ts);
#ifdef DEBUG
            if (mype == 0)
              printf("gemm :in:A[%d][%d]:A[%d][%d]:out:A[%d][%d]\n", k, i, k, j,
                    j, i);
#endif
             SCOREP_USER_REGION_END( scorep_later_gemm_region)
          }   
        }

        
      }
#ifdef USE_NANOS6
#pragma oss task depend(in : A[k][i]) depend(out : A[i][i]) priority(lowTaskPrio) ompx_name("syrk")
#else
#pragma omp task depend(in : A[k][i]) depend(out : A[i][i]) priority(lowTaskPrio) ompx_name("syrk")
#endif
      {
        SCOREP_USER_REGION_BEGIN( scorep_syrk_region, "syrk", SCOREP_USER_REGION_TYPE_COMMON)
        omp_syrk(A[k][i], A[i][i], ts, ts);
#ifdef DEBUG
        if (mype == 0)
          printf("syrk :in:A[%d][%d]:out:A[%d][%d]\n", k, i, i, i);
#endif
        SCOREP_USER_REGION_END( scorep_syrk_region)
      }
    }
  }
#ifdef USE_NANOS6
#pragma oss taskwait
#else
#pragma omp taskwait
#endif
}

inline void reset_send_flags(char *send_flags) {
  for (int i = 0; i < np; i++)
    send_flags[i] = 0;
}

int main(int argc, char *argv[]) {
  int provided;

  int max_task_prio = omp_get_max_task_priority();
  printf("Maximum task prio: %i\n", max_task_prio);

  

  /* cholesky init */
  const char *result[3] = {"n/a", "successful", "UNSUCCESSFUL"};
  const double eps = BLAS_dfpinfo(blas_eps);

  if (argc < 4) {
        fprintf(stderr, "Usage: %s -n <size> -b <blocksize>[-v <verbosity> -c <check>]\n", argv[0]);
        return EXIT_FAILURE;
  }
  int check = 0;
  int verbose = 1;
  int n, ts;

  // Parse command line arguments
  for (int i = 1; i < argc; i++) {
      if (strcmp(argv[i], "-n") == 0) {
          if (i + 1 < argc) { // Ensure there's a value after -n
              n = strtol(argv[i + 1], NULL, 10); // matrix size
              i++; // Skip the next argument since it's the value for -n
          } else {
              fprintf(stderr, "Error: -n requires a value.\n");
              return EXIT_FAILURE;
          }
      } else if (strcmp(argv[i], "-b") == 0) {
          if (i + 1 < argc) { // Ensure there's a value after -v
              ts = strtol(argv[i + 1], NULL, 10); // tile size
              i++; // Skip the next argument since it's the value for -v
          } else {
              fprintf(stderr, "Error: -n requires a value.\n");
              return EXIT_FAILURE;
          }
      } else if (strcmp(argv[i], "-v") == 0) {
          fprintf(stderr, "Currently verbosity does not have an influence on the prints.\n");
          if (i + 1 < argc) { // Ensure there's a value after -v
              verbose = strtol(argv[i + 1], NULL, 10);
              i++; // Skip the next argument since it's the value for -v
          } else {
              fprintf(stderr, "Warning: -v requires a value. Using default verbosity level.\n");
          }
      }
      else if (strcmp(argv[i], "-c") == 0) {
          if (i + 1 < argc) { // Ensure there's a value after -v
              check = strtol(argv[i + 1], NULL, 10);
              i++; // Skip the next argument since it's the value for -v
          } else {
              fprintf(stderr, "Warning: -c requires a value. Keeping check disabled (default).\n");
          }
      }
  }    

  const int nt = n / ts;


  printf("nt = %d, ts = %d\n", nt, ts);


#ifdef DEBUG
  
  for (int i = 0; i < nt; i++) {
    for (int j = 0; j < nt; j++) {
      printf("%d ", block_rank[i * nt + j]);
    }
    printf("\n");
  }
#endif

  double *Ans[nt][nt];

#ifdef USE_NANOS6
#else
#pragma omp parallel
{
  SCOREP_USER_REGION_BEGIN( scorep_parallel_region, "parallel", SCOREP_USER_REGION_TYPE_COMMON)
#pragma omp single
#endif
  {
    SCOREP_USER_REGION_BEGIN( scorep_single_region, "single", SCOREP_USER_REGION_TYPE_COMMON)
    for (int i = 0; i < nt; i++) {
      for (int j = 0; j < nt; j++) {
#ifdef USE_NANOS6
#pragma oss task depend(out : Ans[i][j]) shared(Ans) priority(highTaskPrio) ompx_name("initialize_tile")
#else
#pragma omp task depend(out : Ans[i][j]) shared(Ans) priority(highTaskPrio) ompx_name("initialize_tile")
#endif
        {
          SCOREP_USER_REGION_BEGIN( scorep_init_tile_region, "init_tile", SCOREP_USER_REGION_TYPE_COMMON)
          Ans[i][j] = malloc(ts * ts * sizeof(double));
          initialize_tile(ts, Ans[i][j]);
          SCOREP_USER_REGION_END( scorep_init_tile_region )
        }
      }
#ifdef USE_NANOS6
#pragma oss task depend(inout : Ans[i][i]) shared(Ans) priority(highTaskPrio) ompx_name("Ans_calc")
#else
#pragma omp task depend(inout : Ans[i][i]) shared(Ans) priority(highTaskPrio) ompx_name("Ans_calc")
#endif
      {
         SCOREP_USER_REGION_BEGIN( scorep_Ans_calc_region, "Ans_calc", SCOREP_USER_REGION_TYPE_COMMON)
        // add to diagonal
        Ans[i][i][ts / 2 * ts + ts / 2] = (double)nt;
        SCOREP_USER_REGION_END( scorep_Ans_calc_region )
      }
    }
    SCOREP_USER_REGION_END( scorep_single_region )
  }  // omp single
  SCOREP_USER_REGION_END( scorep_parallel_region )
} // omp parallel

#ifdef USE_NANOS6
#else
  // variables to measure the elapsed time
  struct timeval t1, t2;
  double etime;
  gettimeofday(&t1, NULL);
  omp_control_tool(omp_control_tool_start, 0, NULL);
#pragma omp parallel
#pragma omp single
#endif
  {
    num_threads = omp_get_max_threads();
    printf("Low task prio: %i, high task prio: %i, max task prio: %i\n", lowTaskPrio, highTaskPrio, omp_get_max_task_priority());

    const float t3 = get_time();
    SCOREP_USER_REGION_BEGIN( scorep_cholesky_single_region, "cholesky_single", SCOREP_USER_REGION_TYPE_COMMON)
    cholesky_single(ts, nt, (double *(*)[nt])Ans);
    SCOREP_USER_REGION_END( scorep_cholesky_single_region)
    const float t4 = get_time() - t3;


    float time_ser = t4;
    float gflops_ser = (((1.0 / 3.0) * n * n * n) / ((time_ser)*1.0e+9));

    printf("test:%s-%d-%d-%d:threads:%2d:gflops_ser:%f:time_ser:%f\n",
          argv[0], n, ts, num_threads, num_threads, gflops_ser, t4);

    //printf("Before free of Ans");
    for (int i = 0; i < nt; i++) {
      for (int j = 0; j < nt; j++) {
        free(Ans[i][j]);
      }
    }
    //printf("After free of Ans");
  }
  omp_control_tool(omp_control_tool_end, 0, NULL);
  gettimeofday(&t2, NULL);
  etime = (t2.tv_sec - t1.tv_sec) * 1000 + (t2.tv_usec - t1.tv_usec) / 1000;
  etime = etime / 1000;
  fprintf(stdout, "Time Program        = %f seconds\n", etime);

    return 0;
  
}

