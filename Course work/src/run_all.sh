#!/usr/bin/env bash
set -euo pipefail

WORKDIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$WORKDIR"

abs_path() {
    case "$1" in
        /*) printf '%s\n' "$1" ;;
        *)  printf '%s/%s\n' "$WORKDIR" "$1" ;;
    esac
}

GRAPH="${GRAPH:-data/USA-road-t.FLA.gr}"
COORDS="${COORDS:-data/USA-road-d.FLA.co}"
K="${K:-128}"
REPEATS="${REPEATS:-1}"
CLEAN_RUNS="${CLEAN_RUNS:-1}"
TRACE_ENABLED="${TRACE_ENABLED:-1}"
CPU_STAT_ENABLED="${CPU_STAT_ENABLED:-1}"
OMP_THREADS_LIST="${OMP_THREADS_LIST:-1 2}"
MPI_CONFIGS="${MPI_CONFIGS:-2:1 2:2 3:1 3:2 4:1 4:2}"

WORKERS="${WORKERS:-cn01 cn02 cn03}"
HOSTS="${HOSTS:-mgnt,cn01,cn02,cn03}"
HOSTFILE="${HOSTFILE:-}"
OUT_DIR="${OUT_DIR:-out}"
TOP_CSV="${TOP_CSV:-$OUT_DIR/top_nodes_FLA.csv}"
RUNS_CSV="${RUNS_CSV:-$OUT_DIR/runs.csv}"

GRAPH_ABS="$(abs_path "$GRAPH")"
COORDS_ABS="$(abs_path "$COORDS")"
OUT_DIR_ABS="$(abs_path "$OUT_DIR")"
TRACE_DIR_ABS="$OUT_DIR_ABS/traces"
TOP_CSV_ABS="$(abs_path "$TOP_CSV")"
RUNS_CSV_ABS="$(abs_path "$RUNS_CSV")"

SEQ_BIN="$WORKDIR/brandes_seq"
OMP_BIN="$WORKDIR/brandes_omp"
MPI_BIN="$WORKDIR/brandes_mpi_omp"

mkdir -p "$OUT_DIR_ABS" "$TRACE_DIR_ABS"

STAT_MGNT_PID=""
STAT_ACTIVE=0

stop_cpu_stat() {
    if [[ "$CPU_STAT_ENABLED" != "1" ]]; then
        return
    fi
    if [[ -n "$STAT_MGNT_PID" ]]; then
        kill "$STAT_MGNT_PID" 2>/dev/null || true
        wait "$STAT_MGNT_PID" 2>/dev/null || true
        STAT_MGNT_PID=""
    fi
    for h in $WORKERS; do
        ssh -o ConnectTimeout=5 "$h" "pkill -f 'grep -E \^cpu\[0-9\]+ /proc/stat' 2>/dev/null || true" >/dev/null 2>&1 || true
    done
    STAT_ACTIVE=0
}

collect_cpu_stat() {
    if [[ "$CPU_STAT_ENABLED" != "1" ]]; then
        return
    fi
    stop_cpu_stat
    for h in $WORKERS; do
        scp -q "$h:$OUT_DIR_ABS/proc_stat_${h}.log" "$OUT_DIR_ABS/proc_stat_${h}.log" 2>/dev/null || true
    done
}

cleanup_on_exit() {
    if [[ "$STAT_ACTIVE" == "1" ]]; then
        stop_cpu_stat
    fi
}
trap cleanup_on_exit EXIT

start_cpu_stat() {
    if [[ "$CPU_STAT_ENABLED" != "1" ]]; then
        return
    fi
    rm -f "$OUT_DIR_ABS"/proc_stat_*.log
    for h in $WORKERS; do
        ssh -o ConnectTimeout=5 "$h" "mkdir -p '$OUT_DIR_ABS'; rm -f '$OUT_DIR_ABS/proc_stat_${h}.log'" 2>/dev/null || true
    done

    (
        while true; do
            echo "=== $(date +%s) ==="
            grep -E '^cpu[0-9]+' /proc/stat
            sleep 1
        done
    ) > "$OUT_DIR_ABS/proc_stat_mgnt.log" 2>&1 &
    STAT_MGNT_PID=$!

    for h in $WORKERS; do
        ssh -o ConnectTimeout=5 "$h" "nohup bash -c 'while true; do echo \"=== \$(date +%s) ===\"; grep -E \"^cpu[0-9]+\" /proc/stat; sleep 1; done' > '$OUT_DIR_ABS/proc_stat_${h}.log' 2>&1 </dev/null &" >/dev/null 2>&1 || true
    done
    STAT_ACTIVE=1
}

echo "=== 1. Проверка ресурсов узлов ==="
echo "mgnt: $(nproc)"
for h in $WORKERS; do
    echo -n "$h: "
    ssh -o ConnectTimeout=5 "$h" "nproc"
done

echo "=== 2. Сборка бинарных файлов (seq, omp, mpi+omp) ==="
rm -f "$WORKDIR/brandes_core.o" "$SEQ_BIN" "$OMP_BIN" "$MPI_BIN"
gcc -O3 -std=c11 -Wall -Wextra -c "$WORKDIR/brandes_core.c" -o "$WORKDIR/brandes_core.o"
gcc -O3 -std=c11 -Wall -Wextra "$WORKDIR/brandes_seq.c" "$WORKDIR/brandes_core.o" -o "$SEQ_BIN"
gcc -O3 -std=c11 -Wall -Wextra -fopenmp "$WORKDIR/brandes_omp.c" "$WORKDIR/brandes_core.o" -o "$OMP_BIN"
mpicc -O3 -std=c11 -Wall -Wextra -fopenmp "$WORKDIR/brandes_mpi_omp.c" "$WORKDIR/brandes_core.o" -o "$MPI_BIN"

echo "=== 3. Синхронизация исполняемого файла и графа на рабочие узлы ==="
for h in $WORKERS; do
    ssh -o ConnectTimeout=5 "$h" "mkdir -p '$WORKDIR/data'"
    scp -q "$MPI_BIN" "$h:$MPI_BIN"
    if [[ -f "$GRAPH_ABS" ]]; then
        scp -q "$GRAPH_ABS" "$h:$GRAPH_ABS"
    fi
done

if [[ "$CLEAN_RUNS" == "1" ]]; then
    rm -f "$RUNS_CSV_ABS" "$TRACE_DIR_ABS"/*.png
fi

start_cpu_stat

echo "=== 4. Последовательный запуск (seq) ==="
for rep in $(seq 1 "$REPEATS"); do
    trace_arg="/dev/null"
    top_arg="/dev/null"
    if [[ "$TRACE_ENABLED" == "1" && "$rep" -eq "$REPEATS" ]]; then
        trace_arg="$TRACE_DIR_ABS/trace_seq.csv"
        top_arg="$TOP_CSV_ABS"
    fi
    echo "--- seq: повтор $rep/$REPEATS ---"
    "$SEQ_BIN" "$GRAPH_ABS" "$K" "$top_arg" "$RUNS_CSV_ABS" "$trace_arg"
done

echo "=== 5. Запуски OpenMP (потоки: [$OMP_THREADS_LIST], повторов: $REPEATS) ==="
for t in $OMP_THREADS_LIST; do
    for rep in $(seq 1 "$REPEATS"); do
        trace_arg="/dev/null"
        if [[ "$TRACE_ENABLED" == "1" && "$rep" -eq "$REPEATS" ]]; then
            trace_arg="$TRACE_DIR_ABS/trace_omp_t${t}.csv"
        fi
        echo "--- omp: t=$t, повтор $rep/$REPEATS ---"
        OMP_NUM_THREADS="$t" "$OMP_BIN" "$GRAPH_ABS" "$K" /dev/null "$RUNS_CSV_ABS" "$trace_arg"
    done
done

echo "=== 6. Гибридные запуски MPI+OpenMP (конфигурации: [$MPI_CONFIGS], повторов: $REPEATS) ==="
mpi_loc_args=(--host "$HOSTS")
if [[ -n "$HOSTFILE" ]]; then
    HOSTFILE_ABS="$(abs_path "$HOSTFILE")"
    if [[ -f "$HOSTFILE_ABS" ]]; then
        mpi_loc_args=(--hostfile "$HOSTFILE_ABS")
    fi
fi

for cfg in $MPI_CONFIGS; do
    IFS=':' read -r r t <<< "$cfg"
    for rep in $(seq 1 "$REPEATS"); do
        trace_arg="/dev/null"
        if [[ "$TRACE_ENABLED" == "1" && "$rep" -eq "$REPEATS" ]]; then
            trace_arg="$TRACE_DIR_ABS/trace_mpi_r${r}_t${t}.csv"
        fi
        echo "--- mpi+omp: r=$r, t=$t (всего потоков: $((r * t)), повтор $rep/$REPEATS) ---"
        OMP_NUM_THREADS="$t" \
        PMIX_MCA_ptl_tcp_if_include="enp0s8" \
        PRTE_MCA_oob_tcp_if_include="enp0s8" \
        OMPI_MCA_btl_tcp_if_include="enp0s8" \
        OMPI_MCA_oob_tcp_if_include="enp0s8" \
        OMPI_MCA_btl_tcp_ipv6_fail_if_nonexistent=0 \
        mpirun \
            "${mpi_loc_args[@]}" \
            --map-by ppr:1:node \
            --bind-to none \
            -np "$r" \
            -x OMP_NUM_THREADS \
            -x PMIX_MCA_ptl_tcp_if_include \
            -x PRTE_MCA_oob_tcp_if_include \
            -x OMPI_MCA_btl_tcp_if_include \
            -x OMPI_MCA_oob_tcp_if_include \
            "$MPI_BIN" "$GRAPH_ABS" "$K" /dev/null "$RUNS_CSV_ABS" "$trace_arg"
    done
done

collect_cpu_stat

echo "=== 7. Построение графиков и карты ==="
if [[ -f "$WORKDIR/plot_brandes.py" ]]; then
    python3 "$WORKDIR/plot_brandes.py" \
        --top-csv "$TOP_CSV_ABS" \
        --runs-csv "$RUNS_CSV_ABS" \
        --traces-dir "$TRACE_DIR_ABS" \
        --out-dir "$OUT_DIR_ABS" \
        --k "$K"
fi

if [[ -f "$WORKDIR/plot_core_steps.py" ]]; then
    python3 "$WORKDIR/plot_core_steps.py" \
        --stat-glob "$OUT_DIR_ABS/proc_stat_*.log" \
        --out-dir "$OUT_DIR_ABS"
fi

if [[ -f "$WORKDIR/plot_top_map.py" && -f "$TOP_CSV_ABS" && -f "$COORDS_ABS" ]]; then
    python3 "$WORKDIR/plot_top_map.py" \
        --top-csv "$TOP_CSV_ABS" \
        --co "$COORDS_ABS" \
        --gr "$GRAPH_ABS" \
        --out-dir "$OUT_DIR_ABS"
fi

echo "Готово. Результаты сохранены в $OUT_DIR_ABS"
