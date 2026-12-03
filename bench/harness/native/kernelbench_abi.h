/* CoreForge KernelBench CPU ABI v1. Supplied by Harness via compiler -include. */
#ifndef COREFORGE_KERNELBENCH_ABI_H
#define COREFORGE_KERNELBENCH_ABI_H
#include <stdint.h>
#define CF_KB_ABI_VERSION 1
#define CF_KB_MAX_RANK 8
/* dtype: 0=float32, 1=int64, 2=bool (one byte); flags: 0=input, 1=parameter, 2=mutable buffer, 3=output. */
typedef struct {
    const char* name;
    void* data;
    int32_t dtype;
    int32_t ndim;
    int64_t shape[CF_KB_MAX_RANK];
    int64_t strides[CF_KB_MAX_RANK];
    int64_t nbytes;
    int32_t flags;
} CFTensor;
/* scalar type: 0=int, 1=float, 2=bool, 3=string. Original scalar inputs use arg.NAME;
   fixed module settings use config.MODULE.ATTRIBUTE and numeric tuple suffixes. */
typedef struct {
    const char* name;
    int32_t type;
    int64_t i64;
    double f64;
    const char* text;
} CFScalar;
#ifdef __cplusplus
extern "C" {
#endif
/* Return zero on success; fully write every output and update mutable buffers.
   Do not change tensor descriptors, inputs or parameters. All scratch belongs
   inside this call and must be released before returning. */
int coreforge_kernel(const CFTensor* inputs, int64_t n_inputs,
                     const CFTensor* state, int64_t n_state,
                     const CFTensor* outputs, int64_t n_outputs,
                     const CFScalar* scalars, int64_t n_scalars);
#ifdef __cplusplus
}
#endif
#endif
