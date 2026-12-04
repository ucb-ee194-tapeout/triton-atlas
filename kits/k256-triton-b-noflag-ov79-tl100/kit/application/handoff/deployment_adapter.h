#pragma once
#include "capsule_combined.h"
#define MERLIN_DEPLOYMENT_IMEM_BASE UINT64_C(131072)
#define MERLIN_DEPLOYMENT_CSR_BASE UINT64_C(262144)
#define MERLIN_DEPLOYMENT_IMEM_BYTES 131072u
#define MERLIN_DEPLOYMENT_MAX_POLLS 10000000u
int merlin_deployment_bind(atlas_host *, atlas_tile_memory_io, size_t);
int merlin_deployment_run(void);
typedef struct { uintptr_t address; size_t bytes; const char *name; const char *role; } atlas_authored_hash_range;
extern const atlas_authored_hash_range merlin_deployment_hash_ranges[];
extern const size_t merlin_deployment_hash_count;
