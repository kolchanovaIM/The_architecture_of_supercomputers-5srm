#ifndef BRANDES_CORE_H
#define BRANDES_CORE_H

#define _POSIX_C_SOURCE 200809L

#include <stdint.h>
#include <stddef.h>

typedef struct {
    int32_t n;
    int32_t m;
    int32_t *row_ptr;
    int32_t *col_idx;
    uint32_t *weight;
} CSRGraph;

typedef struct {
    int32_t *nodes;
    int32_t *pos;
    int32_t size;
} MinHeap;

typedef struct {
    uint64_t *dist;
    double *sigma;
    double *delta;
    int32_t *stack;
    int32_t *pred_head;
    int32_t *pred_node;
    int32_t *pred_next;
    MinHeap heap;
} BrandesWorkspace;

typedef struct {
    int32_t id;
    double value;
} TopNode;

double now_sec(void);
void *xmalloc(size_t bytes);
void *xcalloc(size_t count, size_t size);

void load_dimacs_gr(const char *path, CSRGraph *g);
void free_csr(CSRGraph *g);

void workspace_init(BrandesWorkspace *ws, int32_t n, int32_t m);
void workspace_free(BrandesWorkspace *ws);

void brandes_single_source(const CSRGraph *g, BrandesWorkspace *ws, int32_t s, double *bc_local);

void write_top_nodes_csv(const char *csv_path, const TopNode *top, int count);
void append_run_csv(const char *csv_path, const char *mode,
                    int32_t n, int32_t m, int32_t k,
                    int mpi_ranks, int omp_threads,
                    double compute_sec, double checksum);
void write_trace_csv(const char *csv_path, const char *mode,
                     int mpi_ranks, int omp_threads, int32_t k,
                     double total_compute_sec,
                     const int *tr_rank, const int *tr_tid, const int *tr_node,
                     const double *tr_start, const double *tr_end);

void report_top_and_save(const CSRGraph *g, const double *bc,
                         const char *mode_name, int32_t k_sources,
                         int mpi_ranks, int omp_threads,
                         double load_sec, double compute_sec,
                         const char *top_csv, const char *runs_csv);

#endif
