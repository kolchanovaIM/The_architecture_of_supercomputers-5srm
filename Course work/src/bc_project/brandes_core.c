#include "brandes_core.h"

#include <errno.h>
#include <inttypes.h>
#include <math.h>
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

void *xaligned_alloc64(size_t bytes) {
    void *p = NULL;
    size_t sz = bytes ? bytes : 64;
    if (posix_memalign(&p, 64, sz) != 0 || !p) {
        fprintf(stderr, "Ошибка выровненного выделения памяти (%zu байт)\n", bytes);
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
    g->row_ptr = NULL;
    g->col_idx = NULL;
    g->weight = NULL;
    g->n = 0;
    g->m = 0;
}

void workspace_init(BrandesWorkspace *ws, int32_t n, int32_t m) {
    size_t pred_cap = (size_t)(m > n ? m : n);
    ws->vstate = (VertexState *)xaligned_alloc64((size_t)n * sizeof(VertexState));
    ws->stack = (int32_t *)xaligned_alloc64((size_t)n * sizeof(int32_t));
    ws->preds = (PredEdge *)xaligned_alloc64(pred_cap * sizeof(PredEdge));
    ws->heap.items = (HeapItem *)xaligned_alloc64((size_t)n * sizeof(HeapItem));
    ws->epoch = 0;
    ws->heap.size = 0;
    memset(ws->vstate, 0, (size_t)n * sizeof(VertexState));
}

void workspace_warmup(BrandesWorkspace *ws, int32_t n) {
    memset(ws->vstate, 0, (size_t)n * sizeof(VertexState));
    memset(ws->stack, 0, (size_t)n * sizeof(int32_t));
    memset(ws->preds, 0, (size_t)n * sizeof(PredEdge));
    ws->epoch = 0;
    ws->heap.size = 0;
}

void workspace_free(BrandesWorkspace *ws) {
    free(ws->vstate);
    free(ws->stack);
    free(ws->preds);
    free(ws->heap.items);
    ws->vstate = NULL;
    ws->stack = NULL;
    ws->preds = NULL;
    ws->heap.items = NULL;
    ws->heap.size = 0;
}

static inline void heap_sift_up(MinHeap *h, VertexState *vstate, int32_t idx) {
    HeapItem item = h->items[idx];
    while (idx > 0) {
        int32_t parent = (idx - 1) >> 2;
        if (h->items[parent].dist <= item.dist) {
            break;
        }
        h->items[idx] = h->items[parent];
        vstate[h->items[idx].node].heap_pos = idx;
        idx = parent;
    }
    h->items[idx] = item;
    vstate[item.node].heap_pos = idx;
}

static inline void heap_sift_down(MinHeap *h, VertexState *vstate, int32_t idx) {
    HeapItem item = h->items[idx];
    const int32_t size = h->size;
    for (;;) {
        int32_t c0 = (idx << 2) + 1;
        if (c0 >= size) {
            break;
        }
        int32_t best = c0;
        uint32_t best_dist = h->items[c0].dist;
        int32_t c_end = c0 + 4;
        if (c_end > size) {
            c_end = size;
        }
        for (int32_t c = c0 + 1; c < c_end; c++) {
            uint32_t d = h->items[c].dist;
            if (d < best_dist) {
                best_dist = d;
                best = c;
            }
        }
        if (item.dist <= best_dist) {
            break;
        }
        h->items[idx] = h->items[best];
        vstate[h->items[idx].node].heap_pos = idx;
        idx = best;
    }
    h->items[idx] = item;
    vstate[item.node].heap_pos = idx;
}

static inline void heap_push_or_decrease(MinHeap *h, VertexState *vstate, int32_t v, uint32_t dv) {
    int32_t p = vstate[v].heap_pos;
    if (p == -1) {
        p = h->size++;
        h->items[p].node = v;
        h->items[p].dist = dv;
        vstate[v].heap_pos = p;
    } else {
        h->items[p].dist = dv;
    }
    heap_sift_up(h, vstate, p);
}

static inline HeapItem heap_pop(MinHeap *h, VertexState *vstate) {
    HeapItem top = h->items[0];
    vstate[top.node].heap_pos = -1;
    h->size--;
    if (h->size > 0) {
        h->items[0] = h->items[h->size];
        vstate[h->items[0].node].heap_pos = 0;
        heap_sift_down(h, vstate, 0);
    }
    return top;
}

static inline VertexState *touch_vertex(VertexState *vstate, int32_t v, uint16_t epoch) {
    VertexState *st = &vstate[v];
    if (st->seen != epoch) {
        st->seen = epoch;
        st->dist = UINT32_MAX;
        st->sigma = 0.0;
        st->delta = 0.0;
        st->pred_head = -1;
        st->heap_pos = -1;
    }
    return st;
}

void brandes_single_source(const CSRGraph *g, BrandesWorkspace *ws, int32_t s, float *bc_local) {
    const int32_t n = g->n;
    if (s < 0 || s >= n) {
        return;
    }

    VertexState *vstate = ws->vstate;
    int32_t *stack = ws->stack;
    PredEdge *preds = ws->preds;
    MinHeap *heap = &ws->heap;

    ws->epoch++;
    if (ws->epoch == 0) {
        for (int32_t i = 0; i < n; i++) {
            vstate[i].seen = 0;
        }
        ws->epoch = 1;
    }
    const uint16_t epoch = ws->epoch;

    heap->size = 0;
    int32_t stack_top = 0;
    int32_t pred_top = 0;

    VertexState *st_s = touch_vertex(vstate, s, epoch);
    st_s->dist = 0;
    st_s->sigma = 1.0;
    heap_push_or_decrease(heap, vstate, s, 0);

    while (heap->size > 0) {
        HeapItem cur = heap_pop(heap, vstate);
        int32_t v = cur.node;
        uint32_t dv = cur.dist;
        double sigma_v = vstate[v].sigma;
        stack[stack_top++] = v;

        int32_t start = g->row_ptr[v];
        int32_t end = g->row_ptr[v + 1];
        for (int32_t e = start; e < end; e++) {
            int32_t w = g->col_idx[e];
            uint64_t nd64 = (uint64_t)dv + (uint64_t)g->weight[e];
            if (nd64 >= (uint64_t)UINT32_MAX) {
                fprintf(stderr, "Ошибка: переполнение uint32_t в dist (узел %" PRId32 ", dist=%" PRIu64 ")\n",
                        w + 1, nd64);
                exit(EXIT_FAILURE);
            }
            uint32_t nd = (uint32_t)nd64;

            VertexState *st_w = touch_vertex(vstate, w, epoch);
            uint32_t dw = st_w->dist;

            if (nd < dw) {
                st_w->dist = nd;
                st_w->sigma = sigma_v;
                st_w->pred_head = pred_top;
                preds[pred_top].node = v;
                preds[pred_top].next = -1;
                pred_top++;
                heap_push_or_decrease(heap, vstate, w, nd);
            } else if (nd == dw) {
                st_w->sigma += sigma_v;
                preds[pred_top].node = v;
                preds[pred_top].next = st_w->pred_head;
                st_w->pred_head = pred_top;
                pred_top++;
            }
        }
    }

    while (stack_top > 0) {
        int32_t w = stack[--stack_top];
        VertexState *st_w = &vstate[w];
        double sw = st_w->sigma;
        double dw = st_w->delta;
        double coeff = (sw > 0.0 && isfinite(sw) && isfinite(dw))
                           ? ((1.0 + dw) / sw)
                           : 0.0;
        if (!isfinite(coeff)) {
            coeff = 0.0;
        }
        for (int32_t p = st_w->pred_head; p != -1; p = preds[p].next) {
            int32_t v = preds[p].node;
            VertexState *st_v = &vstate[v];
            double contrib = st_v->sigma * coeff;
            if (isfinite(contrib)) {
                st_v->delta += contrib;
            }
        }
        if (w != s && isfinite(dw)) {
            bc_local[w] += (float)dw;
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

void report_top_and_save(const CSRGraph *g, const float *bc,
                         const char *mode_name, int32_t k_sources,
                         int mpi_ranks, int omp_threads,
                         double load_sec, double compute_sec,
                         const char *top_csv, const char *runs_csv) {
    double checksum = 0.0;
    const int TOP_N = 100;
    TopNode top[100];
    for (int i = 0; i < TOP_N; i++) {
        top[i].id = -1;
        top[i].value = -1.0;
    }

    for (int32_t v = 0; v < g->n; v++) {
        double val = (double)bc[v];
        if (!isfinite(val)) {
            val = 0.0;
        }
        checksum += val;

        int32_t out_deg = g->row_ptr[v + 1] - g->row_ptr[v];
        if (out_deg < 3) {
            continue;
        }

        if (val > top[TOP_N - 1].value) {
            int pos = TOP_N - 1;
            while (pos > 0 && val > top[pos - 1].value) {
                top[pos] = top[pos - 1];
                pos--;
            }
            top[pos].id = v;
            top[pos].value = val;
        }
    }
    printf("mode=%s,vertices=%" PRId32 ",edges=%" PRId32 ",k=%" PRId32
           ",mpi_ranks=%d,omp_threads=%d,load_sec=%.6f,compute_sec=%.6f,checksum=%.6f\n",
           mode_name, g->n, g->m, k_sources, mpi_ranks, omp_threads,
           load_sec, compute_sec, checksum);

    printf("TOP-10 critical intersections (out_deg >= 3, 1-based DIMACS ID):\n");
    for (int i = 0; i < 10 && top[i].id != -1; i++) {
        printf("%2d. node=%" PRId32 " bc=%.6f\n", i + 1, top[i].id + 1, top[i].value);
    }

    if (top_csv != NULL) {
        write_top_nodes_csv(top_csv, top, TOP_N);
    }
    if (runs_csv != NULL) {
        append_run_csv(runs_csv, mode_name, g->n, g->m, k_sources,
                       mpi_ranks, omp_threads, compute_sec, checksum);
    }
}
