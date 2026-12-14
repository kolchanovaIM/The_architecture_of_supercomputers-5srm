#include "brandes_core.h"

#include <errno.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

void *xmalloc(size_t bytes) {
    void *p = malloc(bytes ? bytes : 1);
    if (!p) {
        fprintf(stderr, "Ошибка выделения памяти (%zu байт)\n", bytes);
        exit(EXIT_FAILURE);
    }
    return p;
}

void *xcalloc(size_t count, size_t size) {
    void *p = calloc(count ? count : 1, size ? size : 1);
    if (!p) {
        fprintf(stderr, "Ошибка выделения памяти (%zu x %zu байт)\n", count, size);
        exit(EXIT_FAILURE);
    }
    return p;
}

void load_dimacs_gr(const char *path, CSRGraph *g) {
    FILE *fp = fopen(path, "r");
    if (!fp) {
        perror("Не удалось открыть файл графа");
        exit(EXIT_FAILURE);
    }

    char line[256];
    int32_t n = 0, m = 0;
    int header_found = 0;

    int32_t *eu = NULL;
    int32_t *ev = NULL;
    uint32_t *ew = NULL;
    int32_t *deg = NULL;
    int32_t edge_count = 0;

    while (fgets(line, sizeof(line), fp)) {
        if (line[0] == 'c' || line[0] == '\n' || line[0] == '\r') {
            continue;
        }
        if (line[0] == 'p') {
            if (sscanf(line, "p sp %" SCNd32 " %" SCNd32, &n, &m) != 2 || n <= 0 || m <= 0) {
                fprintf(stderr, "Некорректный заголовок DIMACS: %s", line);
                fclose(fp);
                exit(EXIT_FAILURE);
            }
            header_found = 1;
            eu = (int32_t *)xmalloc((size_t)m * sizeof(int32_t));
            ev = (int32_t *)xmalloc((size_t)m * sizeof(int32_t));
            ew = (uint32_t *)xmalloc((size_t)m * sizeof(uint32_t));
            deg = (int32_t *)xcalloc((size_t)n, sizeof(int32_t));
        } else if (line[0] == 'a') {
            if (!header_found) {
                fprintf(stderr, "Строка ребра встретилась до заголовка p sp\n");
                fclose(fp);
                exit(EXIT_FAILURE);
            }
            int32_t u = 0, v = 0;
            uint32_t w = 0;
            if (sscanf(line, "a %" SCNd32 " %" SCNd32 " %" SCNu32, &u, &v, &w) != 3) {
                continue;
            }
            if (u < 1 || u > n || v < 1 || v > n || edge_count >= m) {
                continue;
            }
            u--;
            v--;
            if (w == 0) {
                w = 1;
            }
            eu[edge_count] = u;
            ev[edge_count] = v;
            ew[edge_count] = w;
            deg[u]++;
            edge_count++;
        }
    }
    fclose(fp);

    if (!header_found) {
        fprintf(stderr, "В файле отсутствует заголовок p sp\n");
        exit(EXIT_FAILURE);
    }

    g->n = n;
    g->m = edge_count;
    g->row_ptr = (int32_t *)xmalloc((size_t)(n + 1) * sizeof(int32_t));
    g->col_idx = (int32_t *)xmalloc((size_t)edge_count * sizeof(int32_t));
    g->weight = (uint32_t *)xmalloc((size_t)edge_count * sizeof(uint32_t));

    g->row_ptr[0] = 0;
    for (int32_t i = 0; i < n; i++) {
        g->row_ptr[i + 1] = g->row_ptr[i] + deg[i];
    }

    memcpy(deg, g->row_ptr, (size_t)n * sizeof(int32_t));
    for (int32_t e = 0; e < edge_count; e++) {
        int32_t dst = deg[eu[e]]++;
        g->col_idx[dst] = ev[e];
        g->weight[dst] = ew[e];
    }

    free(eu);
    free(ev);
    free(ew);
    free(deg);
}

void free_csr(CSRGraph *g) {
    free(g->row_ptr);
    free(g->col_idx);
    free(g->weight);
}

void workspace_init(BrandesWorkspace *ws, int32_t n, int32_t m) {
    ws->dist = (uint64_t *)xmalloc((size_t)n * sizeof(uint64_t));
    ws->sigma = (double *)xmalloc((size_t)n * sizeof(double));
    ws->delta = (double *)xmalloc((size_t)n * sizeof(double));
    ws->stack = (int32_t *)xmalloc((size_t)n * sizeof(int32_t));
    ws->pred_head = (int32_t *)xmalloc((size_t)n * sizeof(int32_t));
    ws->pred_node = (int32_t *)xmalloc((size_t)m * sizeof(int32_t));
    ws->pred_next = (int32_t *)xmalloc((size_t)m * sizeof(int32_t));
    ws->heap.nodes = (int32_t *)xmalloc((size_t)n * sizeof(int32_t));
    ws->heap.pos = (int32_t *)xmalloc((size_t)n * sizeof(int32_t));
    ws->heap.size = 0;
}

void workspace_free(BrandesWorkspace *ws) {
    free(ws->dist);
    free(ws->sigma);
    free(ws->delta);
    free(ws->stack);
    free(ws->pred_head);
    free(ws->pred_node);
    free(ws->pred_next);
    free(ws->heap.nodes);
    free(ws->heap.pos);
}

static inline void heap_sift_up(MinHeap *h, const uint64_t *dist, int32_t idx) {
    int32_t v = h->nodes[idx];
    uint64_t dv = dist[v];
    while (idx > 0) {
        int32_t parent = (idx - 1) >> 1;
        int32_t pv = h->nodes[parent];
        if (dist[pv] <= dv) {
            break;
        }
        h->nodes[idx] = pv;
        h->pos[pv] = idx;
        idx = parent;
    }
    h->nodes[idx] = v;
    h->pos[v] = idx;
}

static inline void heap_sift_down(MinHeap *h, const uint64_t *dist, int32_t idx) {
    int32_t v = h->nodes[idx];
    uint64_t dv = dist[v];
    int32_t half = h->size >> 1;
    while (idx < half) {
        int32_t left = (idx << 1) + 1;
        int32_t right = left + 1;
        int32_t best = left;
        if (right < h->size && dist[h->nodes[right]] < dist[h->nodes[left]]) {
            best = right;
        }
        int32_t bv = h->nodes[best];
        if (dv <= dist[bv]) {
            break;
        }
        h->nodes[idx] = bv;
        h->pos[bv] = idx;
        idx = best;
    }
    h->nodes[idx] = v;
    h->pos[v] = idx;
}

static inline void heap_push_or_decrease(MinHeap *h, const uint64_t *dist, int32_t v) {
    if (h->pos[v] == -1) {
        int32_t idx = h->size++;
        h->nodes[idx] = v;
        h->pos[v] = idx;
        heap_sift_up(h, dist, idx);
    } else {
        heap_sift_up(h, dist, h->pos[v]);
    }
}

static inline int32_t heap_pop(MinHeap *h, const uint64_t *dist) {
    int32_t top = h->nodes[0];
    h->pos[top] = -1;
    h->size--;
    if (h->size > 0) {
        int32_t last = h->nodes[h->size];
        h->nodes[0] = last;
        h->pos[last] = 0;
        heap_sift_down(h, dist, 0);
    }
    return top;
}

void brandes_single_source(const CSRGraph *g, BrandesWorkspace *ws, int32_t s, double *bc_local) {
    const int32_t n = g->n;
    uint64_t *dist = ws->dist;
    double *sigma = ws->sigma;
    double *delta = ws->delta;
    int32_t *stack = ws->stack;
    int32_t *pred_head = ws->pred_head;
    int32_t *pred_node = ws->pred_node;
    int32_t *pred_next = ws->pred_next;
    MinHeap *heap = &ws->heap;

    for (int32_t v = 0; v < n; v++) {
        dist[v] = UINT64_MAX;
        sigma[v] = 0.0;
        delta[v] = 0.0;
        pred_head[v] = -1;
        heap->pos[v] = -1;
    }
    heap->size = 0;

    int32_t stack_top = 0;
    int32_t pred_top = 0;

    dist[s] = 0;
    sigma[s] = 1.0;
    heap_push_or_decrease(heap, dist, s);

    while (heap->size > 0) {
        int32_t v = heap_pop(heap, dist);
        stack[stack_top++] = v;
        uint64_t dv = dist[v];

        int32_t start = g->row_ptr[v];
        int32_t end = g->row_ptr[v + 1];
        for (int32_t e = start; e < end; e++) {
            int32_t w = g->col_idx[e];
            uint64_t nd = dv + (uint64_t)g->weight[e];

            if (nd < dist[w]) {
                dist[w] = nd;
                sigma[w] = sigma[v];
                pred_head[w] = pred_top;
                pred_node[pred_top] = v;
                pred_next[pred_top] = -1;
                pred_top++;
                heap_push_or_decrease(heap, dist, w);
            } else if (nd == dist[w]) {
                sigma[w] += sigma[v];
                pred_node[pred_top] = v;
                pred_next[pred_top] = pred_head[w];
                pred_head[w] = pred_top;
                pred_top++;
            }
        }
    }

    while (stack_top > 0) {
        int32_t w = stack[--stack_top];
        double coeff = (1.0 + delta[w]) / sigma[w];
        for (int32_t p = pred_head[w]; p != -1; p = pred_next[p]) {
            int32_t v = pred_node[p];
            delta[v] += sigma[v] * coeff;
        }
        if (w != s) {
            bc_local[w] += delta[w];
        }
    }
}

static void ensure_parent_dir(const char *filepath) {
    if (!filepath || strcmp(filepath, "/dev/null") == 0) {
        return;
    }
    char copy[512];
    size_t len = strlen(filepath);
    if (len == 0 || len >= sizeof(copy)) {
        return;
    }
    memcpy(copy, filepath, len + 1);
    char *slash = strrchr(copy, '/');
    if (!slash || slash == copy) {
        return;
    }
    *slash = '\0';
    if (mkdir(copy, 0755) != 0 && errno != EEXIST) {
        perror(copy);
        exit(EXIT_FAILURE);
    }
}

void write_top_nodes_csv(const char *csv_path, const TopNode *top, int count) {
    if (!csv_path || strcmp(csv_path, "/dev/null") == 0) {
        return;
    }
    ensure_parent_dir(csv_path);
    FILE *fp = fopen(csv_path, "w");
    if (!fp) {
        perror(csv_path);
        exit(EXIT_FAILURE);
    }
    fprintf(fp, "rank,node_id,betweenness\n");
    for (int i = 0; i < count && top[i].id != -1; i++) {
        fprintf(fp, "%d,%" PRId32 ",%.6f\n", i + 1, top[i].id + 1, top[i].value);
    }
    fclose(fp);
}

void append_run_csv(const char *csv_path, const char *mode,
                    int32_t n, int32_t m, int32_t k,
                    int mpi_ranks, int omp_threads,
                    double compute_sec, double checksum) {
    if (!csv_path || strcmp(csv_path, "/dev/null") == 0) {
        return;
    }
    ensure_parent_dir(csv_path);
    int need_header = 1;
    FILE *check = fopen(csv_path, "r");
    if (check) {
        fseek(check, 0, SEEK_END);
        if (ftell(check) > 0) {
            need_header = 0;
        }
        fclose(check);
    }

    FILE *fp = fopen(csv_path, "a");
    if (!fp) {
        perror(csv_path);
        exit(EXIT_FAILURE);
    }
    if (need_header) {
        fprintf(fp, "mode,vertices,edges,k,mpi_ranks,omp_threads,compute_sec,checksum\n");
    }
    fprintf(fp, "%s,%" PRId32 ",%" PRId32 ",%" PRId32 ",%d,%d,%.6f,%.6f\n",
            mode, n, m, k, mpi_ranks, omp_threads, compute_sec, checksum);
    fclose(fp);
}

void write_trace_csv(const char *csv_path, const char *mode,
                     int mpi_ranks, int omp_threads, int32_t k,
                     double total_compute_sec,
                     const int *tr_rank, const int *tr_tid, const int *tr_node,
                     const double *tr_start, const double *tr_end) {
    if (!csv_path || strcmp(csv_path, "/dev/null") == 0) {
        return;
    }
    ensure_parent_dir(csv_path);
    FILE *fp = fopen(csv_path, "w");
    if (!fp) {
        perror(csv_path);
        exit(EXIT_FAILURE);
    }
    fprintf(fp, "mode,mpi_ranks,omp_threads,k,rank,tid,source_idx,source_node,start_sec,end_sec,dur_sec,total_compute_sec\n");
    for (int32_t i = 0; i < k; i++) {
        double dur = tr_end[i] - tr_start[i];
        fprintf(fp, "%s,%d,%d,%" PRId32 ",%d,%d,%" PRId32 ",%d,%.6f,%.6f,%.6f,%.6f\n",
                mode, mpi_ranks, omp_threads, k,
                tr_rank[i], tr_tid[i], i, tr_node[i],
                tr_start[i], tr_end[i], dur, total_compute_sec);
    }
    fclose(fp);
}

void report_top_and_save(const CSRGraph *g, const double *bc,
                         const char *mode_name, int32_t k_sources,
                         int mpi_ranks, int omp_threads,
                         double load_sec, double compute_sec,
                         const char *top_csv, const char *runs_csv) {
    double checksum = 0.0;
    TopNode top10[10];
    for (int i = 0; i < 10; i++) {
        top10[i].id = -1;
        top10[i].value = -1.0;
    }

    for (int32_t v = 0; v < g->n; v++) {
        double val = bc[v];
        checksum += val;

        int32_t out_deg = g->row_ptr[v + 1] - g->row_ptr[v];
        if (out_deg < 3) {
            continue;
        }

        if (val > top10[9].value) {
            int pos = 9;
            while (pos > 0 && val > top10[pos - 1].value) {
                top10[pos] = top10[pos - 1];
                pos--;
            }
            top10[pos].id = v;
            top10[pos].value = val;
        }
    }

    printf("mode=%s,vertices=%" PRId32 ",edges=%" PRId32 ",k=%" PRId32
           ",mpi_ranks=%d,omp_threads=%d,load_sec=%.6f,compute_sec=%.6f,checksum=%.6f\n",
           mode_name, g->n, g->m, k_sources, mpi_ranks, omp_threads,
           load_sec, compute_sec, checksum);

    printf("TOP-10 critical intersections (out_deg >= 3, 1-based DIMACS ID):\n");
    for (int i = 0; i < 10 && top10[i].id != -1; i++) {
        printf("%2d. node=%" PRId32 " bc=%.6f\n", i + 1, top10[i].id + 1, top10[i].value);
    }

    if (top_csv != NULL) {
        write_top_nodes_csv(top_csv, top10, 10);
    }
    if (runs_csv != NULL) {
        append_run_csv(runs_csv, mode_name, g->n, g->m, k_sources,
                       mpi_ranks, omp_threads, compute_sec, checksum);
    }
}
