#include "brandes_core.h"

#include <mpi.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv) {
    int rank = 0;
    int mpi_ranks = 1;
    int omp_threads = 1;

    int provided = MPI_THREAD_SINGLE;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &mpi_ranks);

    if (argc < 3) {
        if (rank == 0) {
            fprintf(stderr, "Использование: %s <graph.gr> <K_sources> [top_nodes.csv] [runs.csv] [trace.csv]\n", argv[0]);
        }
        MPI_Finalize();
        return EXIT_FAILURE;
    }

    const char *graph_path = argv[1];
    int32_t k_sources = atoi(argv[2]);
    const char *top_csv = (argc >= 4) ? argv[3] : NULL;
    const char *runs_csv = (argc >= 5) ? argv[4] : NULL;
    const char *trace_csv = (argc >= 6) ? argv[5] : NULL;
    int enable_trace = (trace_csv != NULL && strcmp(trace_csv, "/dev/null") != 0);

    if (k_sources <= 0) {
        if (rank == 0) {
            fprintf(stderr, "Число источников K должно быть больше 0\n");
        }
        MPI_Finalize();
        return EXIT_FAILURE;
    }

    double t_load_start = now_sec();
    CSRGraph g;
    load_dimacs_gr(graph_path, &g);
    double t_load_end = now_sec();

    if (k_sources > g.n) {
        k_sources = g.n;
    }

    double *bc = (double *)xcalloc((size_t)g.n, sizeof(double));
    double *bc_rank = (double *)xcalloc((size_t)g.n, sizeof(double));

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

    MPI_Barrier(MPI_COMM_WORLD);
    double t_comp_start = now_sec();

#pragma omp parallel
    {
        BrandesWorkspace local_ws;
        workspace_init(&local_ws, g.n, g.m);
        double *local_bc = (double *)xcalloc((size_t)g.n, sizeof(double));
        int tid = omp_get_thread_num();

#pragma omp single
        {
            omp_threads = omp_get_num_threads();
        }

#pragma omp for schedule(dynamic, 1)
        for (int32_t idx = rank; idx < k_sources; idx += mpi_ranks) {
            int32_t s = (int32_t)(((int64_t)idx * g.n) / k_sources);
            double ts0 = enable_trace ? (now_sec() - t_comp_start) : 0.0;
            brandes_single_source(&g, &local_ws, s, local_bc);
            if (enable_trace) {
                double ts1 = now_sec() - t_comp_start;
                tr_rank[idx] = rank;
                tr_tid[idx] = tid;
                tr_node[idx] = (int)(s + 1);
                tr_start[idx] = ts0;
                tr_end[idx] = ts1;
            }
        }

#pragma omp critical
        {
            for (int32_t v = 0; v < g.n; v++) {
                bc_rank[v] += local_bc[v];
            }
        }

        free(local_bc);
        workspace_free(&local_ws);
    }

    MPI_Reduce(bc_rank, bc, g.n, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);

    double t_comp_end = now_sec();
    double compute_sec = t_comp_end - t_comp_start;

    double max_compute_sec = 0.0;
    MPI_Reduce(&compute_sec, &max_compute_sec, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    compute_sec = max_compute_sec;

    if (enable_trace) {
        int *all_rank = NULL;
        int *all_tid = NULL;
        int *all_node = NULL;
        double *all_start = NULL;
        double *all_end = NULL;
        if (rank == 0) {
            all_rank = (int *)xcalloc((size_t)k_sources, sizeof(int));
            all_tid = (int *)xcalloc((size_t)k_sources, sizeof(int));
            all_node = (int *)xcalloc((size_t)k_sources, sizeof(int));
            all_start = (double *)xcalloc((size_t)k_sources, sizeof(double));
            all_end = (double *)xcalloc((size_t)k_sources, sizeof(double));
        }

        MPI_Reduce(tr_rank, all_rank, k_sources, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
        MPI_Reduce(tr_tid, all_tid, k_sources, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
        MPI_Reduce(tr_node, all_node, k_sources, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
        MPI_Reduce(tr_start, all_start, k_sources, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
        MPI_Reduce(tr_end, all_end, k_sources, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);

        if (rank == 0) {
            write_trace_csv(trace_csv, "mpi+omp", mpi_ranks, omp_threads, k_sources,
                            compute_sec, all_rank, all_tid, all_node, all_start, all_end);
            free(all_rank);
            free(all_tid);
            free(all_node);
            free(all_start);
            free(all_end);
        }

        free(tr_rank);
        free(tr_tid);
        free(tr_node);
        free(tr_start);
        free(tr_end);
    }

    if (rank == 0) {
        report_top_and_save(&g, bc, "mpi+omp", k_sources, mpi_ranks, omp_threads,
                            t_load_end - t_load_start, compute_sec,
                            top_csv, runs_csv);
    }

    free(bc);
    free(bc_rank);
    free_csr(&g);
    MPI_Finalize();
    return EXIT_SUCCESS;
}
