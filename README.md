# cholesky_omptasks
OpenMP-only variants of the distributed Blocked Cholesky Factorization implemented using OpenMP tasks.

# How to build
```
cd openmp-only
make TARGET=clang
```

For building with Score-P, Score-P needs to be available in the PATH
```
make TARGET=scorep_clang
```

For other compilers, new <compiler>.def files have to be created with appropriately set variables. Then:
```
make TARGET=compiler
```

# How to execute
```
OMP_NUM_THREADS=<nthreads> OMP_MAX_TASK_PRIORITY=2 ./ch_icx_fine -n <matrix-size> -b <block-size>
```

Providing OMP_MAX_TASK_PRIORITY is optional, but with values lower than 2 the provided priorities in the code will be ignored.
