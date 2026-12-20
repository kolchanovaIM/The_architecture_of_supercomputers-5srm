#include "brandes_core.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "Использование: %s <graph.gr> <K_sources> [top_nodes.csv] [runs.csv] [trace.csv]\n", argv[0]);
        return EXIT_FAILURE;
    }

    const char *graph_path = argv[1];
    int32_t k_sources = atoi(argv[2]);
    const char *top_csv = (argc >= 4) ? argv[3] : NULL;
    const char *runs_csv = (argc >= 5) ? argv[4] : NULL;
    const char *trace_csv = (argc >= 6) ? argv[5] : NULL;
    int enable_trace = (trace_csv != NULL && strcmp(trace_csv, "/dev/null") != 0);

    if (k_sources <= 0) {
        fprintf(stderr, "Число источников K должно быть больше 0\n");
        return EXIT_FAILURE;
    }

    double t_load_start = now_sec();
    CSRGraph g;
    load_dimacs_gr(graph_path, &g);
    double t_load_end = now_sec();

    if (k_sources > g.n) {
        k_sources = g.n;
    }

    float *bc = (float *)xcalloc((size_t)g.n, sizeof(float));
    memset(bc, 0, (size_t)g.n * sizeof(float));

    int *tr_rank = NULL;
    int *tr_tid = NULL;
    int *tr_node = NULL;
    double *tr_start = NULL;
    double *tr_end = NULL;
    if (enable_trace) {
        tr_rank = (int *)xcalloc((size_t)k_sources, sizeof(int));
        tr_tid = (int *)xcalloc((size_t)k_sources, sizeof(int));
        tr_node = (int *)xcalloc((size_t)k_sources, sizeof(int));
        tr_start = (double *)xcalloc((size_t)k_sources, sizeof(double));
        tr_end = (double *)xcalloc((size_t)k_sources, sizeof(double));
    }

    BrandesWorkspace ws;
    workspace_init(&ws, g.n, g.m);
    workspace_warmup(&ws, g.n);

    double t_comp_start = now_sec();

    for (int32_t idx = 0; idx < k_sources; idx++) {
        int32_t s = (int32_t)(((int64_t)idx * g.n) / k_sources);
        double ts0 = enable_trace ? (now_sec() - t_comp_start) : 0.0;
        brandes_single_source(&g, &ws, s, bc);
        if (enable_trace) {
            double ts1 = now_sec() - t_comp_start;
            tr_rank[idx] = 0;
            tr_tid[idx] = 0;
            tr_node[idx] = (int)(s + 1);
            tr_start[idx] = ts0;
            tr_end[idx] = ts1;
        }
    }

    double t_comp_end = now_sec();
    workspace_free(&ws);

    double compute_sec = t_comp_end - t_comp_start;

    if (enable_trace) {
        write_trace_csv(trace_csv, "seq", 1, 1, k_sources, compute_sec,
                        tr_rank, tr_tid, tr_node, tr_start, tr_end);
        free(tr_rank);
        free(tr_tid);
        free(tr_node);
        free(tr_start);
        free(tr_end);
    }

    report_top_and_save(&g, bc, "seq", k_sources, 1, 1,
                        t_load_end - t_load_start, compute_sec,
                        top_csv, runs_csv);

    free(bc);
    free_csr(&g);
    return EXIT_SUCCESS;
}
