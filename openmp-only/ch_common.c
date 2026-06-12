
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

#ifdef USE_TSAN_ANNOTATIONS
#define TsanMemoryReadGetPC(addr, size) __tsan_read_range_pc(addr, size, __builtin_return_address(0))
#define TsanMemoryWriteGetPC(addr, size) __tsan_write_range_pc(addr, size, __builtin_return_address(0))
void __tsan_read_range_pc(void *addr, unsigned long size, void *pc);
void __tsan_write_range_pc(void *addr, unsigned long size, void *pc);
#else
#define TsanMemoryReadGetPC(addr, size)
#define TsanMemoryWriteGetPC(addr, size)
#endif

#define prioHighPriorityTasks 1 // tasks with this priority should be scheduled first for a good scheduled execution
#define prioLowPriorityTasks 2 // tasks with this should be scheduled later for a good scheduled execution

// #define PRINT_MATRIX

int isNan(double val) {
  if (val != val) // NaN are unequal even to themselves
    return 1;
  return 0;
}

int isInf(double val) {
  if (isinf(val))
    return 1;
  return 0;
}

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
  printf("Creating task normal\n");
  for (int k = 0; k < nt; k++) {
#ifdef USE_NANOS6
#pragma oss task depend(out : A[k][k])
#else
#pragma omp task depend(out : A[k][k]) priority(prioHighPriorityTasks) ompx_name("potrf")
#endif
    { 
      SCOREP_USER_REGION_BEGIN( scorep_potrf_region, "potrf", SCOREP_USER_REGION_TYPE_COMMON)
      omp_potrf(A[k][k], ts, ts);
      #ifdef DEBUG
      if (isNan(*A[k][k]))
        printf("Nan in potrf for k=%i\n",k);
      if (isInf(*A[k][k]))
        printf("Inf in potrf for k=%i\n",k);
      #endif
#ifdef DEBUG
      printf("potrf:out:A[%d][%d]\n", k, k);
#endif
      SCOREP_USER_REGION_END( scorep_potrf_region)
    }
    for (int i = k + 1; i < nt; i++) {
      int trsm_prio = (i==k+1 || i==k+2) ? prioHighPriorityTasks : prioLowPriorityTasks;
#ifdef USE_NANOS6
#pragma oss task depend(in : A[k][k]) depend(out : A[k][i])
#else
#pragma omp task depend(in : A[k][k]) depend(out : A[k][i]) priority(trsm_prio) ompx_name("trsm")
#endif
      {
        SCOREP_USER_REGION_BEGIN( scorep_trsm_region, "trsm", SCOREP_USER_REGION_TYPE_COMMON)
        omp_trsm(A[k][k], A[k][i], ts, ts);
        #ifdef DEBUG
        if (isNan(*A[k][i]))
          printf("Nan in trsm for k=%i,i=%i\n",k,i);
        if (isInf(*A[k][i]))
          printf("Inf in trsm for k=%i,i=%i\n",k,i);
        #endif
#ifdef DEBUG
        printf("trsm :in:A[%d][%d]:out:A[%d][%d]\n", k, k, k, i);
#endif
        SCOREP_USER_REGION_END( scorep_trsm_region)
      }
    }
    for (int i = k + 1; i < nt; i++) {
      for (int j = k + 1; j < i; j++) {
        int gemm_prio = ((i==k+2) && (j==k+1)) ? prioHighPriorityTasks : prioLowPriorityTasks;
#ifdef USE_NANOS6
#pragma oss task depend(in : A[k][i], A[k][j]) depend(out : A[j][i])
#else
#pragma omp task depend(in : A[k][i], A[k][j]) depend(out : A[j][i]) priority(gemm_prio) ompx_name("gemm")
#endif
          {
            SCOREP_USER_REGION_BEGIN( scorep_gemm_region, "gemm", SCOREP_USER_REGION_TYPE_COMMON)
            omp_gemm(A[k][i], A[k][j], A[j][i], ts, ts);
            #ifdef DEBUG
            if (isNan(*A[j][i]))
              printf("Nan in gemm for j=%i,i=%i (iter k=%i)\n",j,i,k);
            if (isInf(*A[j][i]))
              printf("Inf in gemm for j=%i,i=%i (iter k=%i)\n",j,i,k);
            #endif
#ifdef DEBUG
            printf("gemm :in:A[%d][%d]:A[%d][%d]:out:A[%d][%d]\n", k, i, k, j,
                    j, i);
#endif
            SCOREP_USER_REGION_END( scorep_gemm_region)
          } 
      }
      int syrk_prio = (i==k+1) ? prioHighPriorityTasks : prioLowPriorityTasks;
#ifdef USE_NANOS6
#pragma oss task depend(in : A[k][i]) depend(out : A[i][i])
#else
#pragma omp task depend(in : A[k][i]) depend(out : A[i][i]) priority(syrk_prio) ompx_name("syrk")
#endif
      {
        SCOREP_USER_REGION_BEGIN( scorep_syrk_region, "syrk", SCOREP_USER_REGION_TYPE_COMMON)
        omp_syrk(A[k][i], A[i][i], ts, ts);
        #ifdef DEBUG
        if (isNan(*A[i][i]))
          printf("Nan in syrk for i=%i (iter k=%i)\n",i,k);
        if (isInf(*A[i][i]))
          printf("Inf in syrk for i=%i (iter k=%i)\n",i,k);
        #endif
#ifdef DEBUG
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

void cholesky_check(const int ts, const int nt, double *A[nt][nt]) {
  for (int k = 0; k < nt; k++) {
      omp_potrf(A[k][k], ts, ts);
#ifdef DEBUG
      printf("potrf:out:A[%d][%d]\n", k, k);
#endif
    for (int i = k + 1; i < nt; i++) {
      
        omp_trsm(A[k][k], A[k][i], ts, ts);
#ifdef DEBUG
        printf("trsm :in:A[%d][%d]:out:A[%d][%d]\n", k, k, k, i);
#endif
    }
    for (int i = k + 1; i < nt; i++) {
      for (int j = k + 1; j < i; j++) {
        
            omp_gemm(A[k][i], A[k][j], A[j][i], ts, ts);
#ifdef DEBUG
            printf("gemm :in:A[%d][%d]:A[%d][%d]:out:A[%d][%d]\n", k, i, k, j,
                    j, i);
#endif
      }
      
        omp_syrk(A[k][i], A[i][i], ts, ts);
#ifdef DEBUG
        printf("syrk :in:A[%d][%d]:out:A[%d][%d]\n", k, i, i, i);
#endif
    }
  }
}

void cholesky_single_reversed(const int ts, const int nt, double *A[nt][nt]) {
  printf("Creating task reversed\n");
  for (int k = 0; k < nt; k++) {
#ifdef USE_NANOS6
#pragma oss task depend(out : A[k][k])
#else
#pragma omp task depend(out : A[k][k]) priority(prioHighPriorityTasks) ompx_name("potrf")
#endif
    {
      SCOREP_USER_REGION_BEGIN( scorep_potrf_region, "potrf", SCOREP_USER_REGION_TYPE_COMMON)
      omp_potrf(A[k][k], ts, ts);
      #ifdef DEBUG
      if (isNan(*A[k][k]))
        printf("Nan in potrf for k=%i\n",k);
      if (isInf(*A[k][k]))
        printf("Inf in potrf for k=%i\n",k);
      #endif
#ifdef DEBUG
      printf("potrf:out:A[%d][%d]\n", k, k);
#endif
      SCOREP_USER_REGION_END( scorep_potrf_region)
    }
    for (int i = nt-1; i >= k+1; i--) {
      int trsm_prio = (i==k+1 || i==k+2) ? prioHighPriorityTasks : prioLowPriorityTasks;
#ifdef USE_NANOS6
#pragma oss task depend(in : A[k][k]) depend(out : A[k][i])
#else
#pragma omp task depend(in : A[k][k]) depend(out : A[k][i]) priority(trsm_prio) ompx_name("trsm")
#endif
      {
        SCOREP_USER_REGION_BEGIN( scorep_trsm_region, "trsm", SCOREP_USER_REGION_TYPE_COMMON)
        omp_trsm(A[k][k], A[k][i], ts, ts);
        #ifdef DEBUG
        if (isNan(*A[k][i]))
          printf("Nan in trsm for k=%i,i=%i\n",k,i);
        if (isInf(*A[k][i]))
          printf("Inf in trsm for k=%i,i=%i\n",k,i);
        #endif
#ifdef DEBUG
        printf("trsm :in:A[%d][%d]:out:A[%d][%d]\n", k, k, k, i);
#endif
        SCOREP_USER_REGION_END( scorep_trsm_region)
      }
    }
    for (int i = nt-1; i >= k+1; i--) {
      for (int j = i-1; j >= k+1; j--) {
        int gemm_prio = ((i==k+2) && (j==k+1)) ? prioHighPriorityTasks : prioLowPriorityTasks;
#ifdef USE_NANOS6
#pragma oss task depend(in : A[k][i], A[k][j]) depend(out : A[j][i])
#else
#pragma omp task depend(in : A[k][i], A[k][j]) depend(out : A[j][i]) priority(gemm_prio) ompx_name("gemm")
#endif
          {
            SCOREP_USER_REGION_BEGIN( scorep_gemm_region, "gemm", SCOREP_USER_REGION_TYPE_COMMON)
            omp_gemm(A[k][i], A[k][j], A[j][i], ts, ts);
            #ifdef DEBUG
            if (isNan(*A[j][i]))
              printf("Nan in gemm for j=%i,i=%i (iter k=%i)\n",j,i,k);
            if (isInf(*A[j][i]))
              printf("Inf in gemm for j=%i,i=%i (iter k=%i)\n",j,i,k);
            #endif
#ifdef DEBUG
            printf("gemm :in:A[%d][%d]:A[%d][%d]:out:A[%d][%d]\n", k, i, k, j,
                    j, i);
#endif
            SCOREP_USER_REGION_END( scorep_gemm_region)
          }
      }
      int syrk_prio = (i==k+1) ? prioHighPriorityTasks : prioLowPriorityTasks;
#ifdef USE_NANOS6
#pragma oss task depend(in : A[k][i]) depend(out : A[i][i])
#else
#pragma omp task depend(in : A[k][i]) depend(out : A[i][i]) priority(syrk_prio) ompx_name("syrk")
#endif
      {
        SCOREP_USER_REGION_BEGIN( scorep_syrk_region, "syrk", SCOREP_USER_REGION_TYPE_COMMON)
        omp_syrk(A[k][i], A[i][i], ts, ts);
        #ifdef DEBUG
        if (isNan(*A[i][i]))
          printf("Nan in syrk for i=%i (iter k=%i)\n",i,k);
        if (isInf(*A[i][i]))
          printf("Inf in syrk for i=%i (iter k=%i)\n",i,k);
        #endif
#ifdef DEBUG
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

int main(int argc, char *argv[]) {
  int provided;

  int max_task_prio = omp_get_max_task_priority();
  printf("Maximum task prio: %i \n", max_task_prio);

  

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

  double *Ans[nt][nt];
  double *Ans_check[nt][nt];

  float t_init_1 = get_time();
#pragma omp parallel
{
  #pragma omp single
  {
    for (int i = 0; i < nt; i++) {
      for (int j = 0; j < nt; j++) {
        {
          SCOREP_USER_REGION_BEGIN( scorep_init_tile_region, "init_tile", SCOREP_USER_REGION_TYPE_COMMON)
          Ans[j][i] = malloc(ts * ts * sizeof(double));
          #pragma omp task depend(out: Ans[j][i]) shared(Ans)
          {
              initialize_tile(ts, Ans[j][i]);
          }

          if (check) {
            Ans_check[j][i] = malloc(ts * ts * sizeof(double));
            #pragma omp task depend(out: Ans_check[j][i]) shared(Ans_check)
            {
                initialize_tile(ts, Ans_check[j][i]);
            }
          }

          SCOREP_USER_REGION_END( scorep_init_tile_region )
        }
      }
      #pragma omp task depend(inout: Ans[i][i]) depend(inout: Ans_check[i][i])
      {
         SCOREP_USER_REGION_BEGIN( scorep_Ans_calc_region, "Ans_calc", SCOREP_USER_REGION_TYPE_COMMON)
        // add to diagonal
        for(int ii = 0; ii < ts; ii++)
        {
          Ans[i][i][ii * ts + ii] = (double)nt;
          if (check) {
            Ans_check[i][i][ii * ts + ii] = (double)nt;
          }
        }

        SCOREP_USER_REGION_END( scorep_Ans_calc_region )
      }
    }
  } // omp single
} // omp parallel
  float t_init_2 = get_time() - t_init_1;
  if (verbose)
    printf("Initialization took: %fsec\n", t_init_2);

#ifdef PRINT_MATRIX
for (int i = 0; i < n; i++) {    
  int tile_i = i / ts;
  int inner_i = i - tile_i * ts;

  for (int j = 0; j < n; j++) {
    int tile_j = j / ts;
    int inner_j = j - tile_j * ts;

    printf("%f ",Ans[tile_j][tile_i][ts*inner_j+inner_i]);
  }
  printf("\n");
}
#endif

#ifdef USE_NANOS6
#else
  // variables to measure the elapsed time
  omp_get_max_threads();
  // struct timeval t1, t2;
  // double etime;
  // gettimeofday(&t1, NULL);
  float t1 = get_time();
  omp_control_tool(omp_control_tool_start, 0, NULL);
#pragma omp parallel
{
#pragma omp single
#endif
  {
    num_threads = omp_get_max_threads();
    printf("Prio high prio tasks: %i, prio low prio task: %i, max task prio: %i\n", prioHighPriorityTasks, prioLowPriorityTasks, omp_get_max_task_priority());

    const float t3 = get_time();
    SCOREP_USER_REGION_BEGIN( scorep_cholesky_single_region, "cholesky_single", SCOREP_USER_REGION_TYPE_COMMON)
    cholesky_single(ts, nt, (double *(*)[nt])Ans);
    SCOREP_USER_REGION_END( scorep_cholesky_single_region)
    const float t4 = get_time() - t3;



    float time_par = t4;
    float gflops_par = (((1.0 / 3.0) * n * n * n) / ((time_par)*1.0e+9));

    printf("test:%s-%d-%d-%d:threads:%2d:gflops_ser:%f:time_par:%f:check:%i\n",
          argv[0], n, ts, num_threads, num_threads, gflops_par, time_par, check);



    #ifdef PRINT_MATRIX
    for (int i = 0; i < n; i++) {    
      int tile_i = i / ts;
      int inner_i = i - tile_i * ts;

      for (int j = 0; j < n; j++) {
        int tile_j = j / ts;
        int inner_j = j - tile_j * ts;

        printf("%f ",Ans[tile_j][tile_i][ts*inner_j+inner_i]);
      }
      printf("\n");
    }
    #endif

  }
}
  omp_control_tool(omp_control_tool_end, 0, NULL);
  // gettimeofday(&t2, NULL);
  // etime = (t2.tv_sec - t1.tv_sec) * 1000 + (t2.tv_usec - t1.tv_usec) / 1000;
  // etime = etime / 1000;
  float t2 = get_time() - t1;
  fprintf(stdout, "Time Program        = %f seconds\n", t2);

  
  if (check) {
    const float t5 = get_time();
    cholesky_check(ts, nt, (double *(*)[nt])Ans_check);
    const float t6 = get_time() - t5;

    float time_ser = t6;
    float gflops_ser = (((1.0 / 3.0) * n * n * n) / ((time_ser)*1.0e+9));

    printf("test:%s-%d-%d-%d:threads:%2d:gflops_ser:%f:time_ser:%f:check:%i\n",
          argv[0], n, ts, num_threads, num_threads, gflops_ser, time_ser, check);

    /* Verification */
    int hasFailed = 0;
    for (int i = 0; i < nt; i++) {
      for (int j = 0; j < nt; j++) {
          for (int k = 0; k < ts * ts; k++) {
            if (Ans[i][j][k] != Ans_check[i][j][k]) {
              hasFailed = 1;
              // printf("Failed: %f (calc) vs %f (exp) (at i:%i,j:%i,k:%i)\n",Ans[i][j][k], Ans_check[i][j][k],i,j,k);
            }
        }
      }
    }
    if (hasFailed) {
      printf("CHECK FAILED! Results not matching.\n");
    }
    else {
      printf("Check successful, all matching.\n");
    }

#ifdef PRINT_MATRIX
    printf("Ans Check:\n");    
    for (int i = 0; i < n; i++) {    
      int tile_i = i / ts;
      int inner_i = i - tile_i * ts;

      for (int j = 0; j < n; j++) {
        int tile_j = j / ts;
        int inner_j = j - tile_j * ts;

        printf("%f ",Ans_check[tile_j][tile_i][ts*inner_j+inner_i]);
      }
      printf("\n");
    }
#endif

  }

  // Free matrices
  for (int i = 0; i < nt; i++) {
    for (int j = 0; j < nt; j++) {
      free(Ans[i][j]);
      if (check) {
        free(Ans_check[i][j]);
      }
    }
  }

  return 0;
  
}
