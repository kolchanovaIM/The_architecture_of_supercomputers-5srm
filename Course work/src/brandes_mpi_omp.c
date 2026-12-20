#include "brandes_core.h"

#include <mpi.h> /* [MPI] подключение MPI поверх версии OpenMP */
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv) {
    /* [MPI] инициализация среды MPI с поддержкой OpenMP */
    int rank = 0;
    int mpi_ranks = 1;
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

    int omp_threads = 1;
    int max_threads = omp_get_max_threads();
    if (max_threads < 1) {
        max_threads = 1;
    }
    float **all_local_bc = (float **)xcalloc((size_t)max_threads, sizeof(float *));

    double t_comp_start = 0.0;
    double t_comp_end = 0.0;

    /* [OMP] параллельный регион внутри каждого MPI-процесса;
       при OMP_NUM_THREADS=1 работает ровно 1 поток без оверхеда (чистый MPI) */
#pragma omp parallel
    {
        int tid = omp_get_thread_num();
        int nthreads = omp_get_num_threads();

        BrandesWorkspace ws;
        workspace_init(&ws, g.n, g.m);
        workspace_warmup(&ws, g.n);

        float *local_bc = (tid == 0) ? bc : (float *)xcalloc((size_t)g.n, sizeof(float));
        if (tid != 0) {
            memset(local_bc, 0, (size_t)g.n * sizeof(float));
        }
        all_local_bc[tid] = local_bc;

#pragma omp barrier
#pragma omp master
        {
            omp_threads = nthreads;
            MPI_Barrier(MPI_COMM_WORLD); /* [MPI] синхронный старт всех узлов */
            t_comp_start = now_sec();
        }
#pragma omp barrier

        /* [MPI+OMP] распределение стартовых вершин: сначала по рангам MPI, затем по потокам OpenMP */
#pragma omp for schedule(dynamic, 1)
        for (int32_t idx = rank; idx < k_sources; idx += mpi_ranks) {
            int32_t s = (int32_t)(((int64_t)idx * g.n) / k_sources);
            double ts0 = enable_trace ? (now_sec() - t_comp_start) : 0.0;
            brandes_single_source(&g, &ws, s, local_bc);
            if (enable_trace) {
                double ts1 = now_sec() - t_comp_start;
                tr_rank[idx] = rank; /* [MPI] фиксация ранга-исполнителя */
                tr_tid[idx] = tid;
                tr_node[idx] = (int)(s + 1);
                tr_start[idx] = ts0;
                tr_end[idx] = ts1;
            }
        }

        if (nthreads > 1) {
#pragma omp for schedule(static)
            for (int32_t v = 0; v < g.n; v++) {
                float sum = bc[v];
                for (int t = 1; t < nthreads; t++) {
                    sum += all_local_bc[t][v];
                }
                bc[v] = sum;
            }
        }

#pragma omp master
        {
            /* [MPI] сбор суммарной центральности со всех узлов на ранг 0 */
            if (mpi_ranks > 1) {
                if (rank == 0) {
                    MPI_Reduce(MPI_IN_PLACE, bc, g.n, MPI_FLOAT, MPI_SUM, 0, MPI_COMM_WORLD);
                } else {
                    MPI_Reduce(bc, NULL, g.n, MPI_FLOAT, MPI_SUM, 0, MPI_COMM_WORLD);
                }
            }
            t_comp_end = now_sec();
        }
#pragma omp barrier

        if (tid != 0) {
            free(local_bc);
        }
        workspace_free(&ws);
    }

    free(all_local_bc);

    /* [MPI] итоговое время расчёта — максимум по всем узлам */
    double local_compute_sec = t_comp_end - t_comp_start;
    double compute_sec = local_compute_sec;
    if (mpi_ranks > 1) {
        MPI_Reduce(&local_compute_sec, &compute_sec, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    }

    if (enable_trace) {
        /* [MPI] сбор трасс выполнения на ранг 0 */
        if (mpi_ranks > 1) {
            if (rank == 0) {
                MPI_Reduce(MPI_IN_PLACE, tr_rank, k_sources, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
                MPI_Reduce(MPI_IN_PLACE, tr_tid, k_sources, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
                MPI_Reduce(MPI_IN_PLACE, tr_node, k_sources, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
                MPI_Reduce(MPI_IN_PLACE, tr_start, k_sources, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
                MPI_Reduce(MPI_IN_PLACE, tr_end, k_sources, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
            } else {
                MPI_Reduce(tr_rank, NULL, k_sources, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
                MPI_Reduce(tr_tid, NULL, k_sources, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
                MPI_Reduce(tr_node, NULL, k_sources, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
                MPI_Reduce(tr_start, NULL, k_sources, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
                MPI_Reduce(tr_end, NULL, k_sources, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
            }
        }
        if (rank == 0) {
            write_trace_csv(trace_csv, "mpi+omp", mpi_ranks, omp_threads, k_sources,
                            compute_sec, tr_rank, tr_tid, tr_node, tr_start, tr_end);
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
    free_csr(&g);
    MPI_Finalize(); /* [MPI] завершение среды MPI */
    return EXIT_SUCCESS;
}
