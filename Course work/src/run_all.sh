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

usage() {
    cat <<'EOF'
Использование: ./run_all.sh [ФЛАГИ]

Выбор версий (можно комбинировать; если не указано — запускаются все):
  --all                       Запустить все версии (seq, omp, mpi-pure, mpi, hybrid)
  --seq                       Эталонная последовательная версия (brandes_seq)
  --omp                       OpenMP версия (brandes_omp)
  --mpi-pure                  Чистый MPI на основе seq без OpenMP (brandes_mpi, mode=mpi)
  --mpi                       MPI через гибридную версию с OMP_NUM_THREADS=1 (brandes_mpi_omp, mode=mpi+omp)
  --hybrid                    Гибридная версия MPI+OpenMP (brandes_mpi_omp)
  --mode LIST                 Список версий через запятую: seq,omp,mpi-pure,mpi,hybrid
  --plots-only                Только построить все графики и карты по уже собранным данным в out/

Задание конфигураций (значения через пробел или запятую):
  -t, --omp-threads LIST      Число потоков для omp (по умолчанию: "1 2")
  -r, --mpi-ranks LIST        Число рангов для mpi-pure и mpi с t=1 (по умолчанию: "1 2 3 4")
  -c, --hybrid-configs LIST   Пары r:t для hybrid (по умолчанию: "2:2 3:2 4:2")
  -k, --k NUM                 Число стартовых вершин K (по умолчанию: 64)
  -n, --repeats NUM           Число повторов каждой конфигурации (по умолчанию: 3)
      --warmup NUM            K для холостого прогрева, 0 — отключить (по умолчанию: 16)
      --cooldown SEC          Пауза между конфигурациями в секундах (по умолчанию: 3)
      --map-stride NUM        Шаг отбора рёбер на полных картах (по умолчанию: 4)

Управление этапами:
      --clean                 Полностью очистить runs.csv и трассы перед запуском
      --no-clean              Сохранить runs.csv, перезаписав строки только запускаемых конфигураций
      --no-build              Не пересобирать бинарные файлы
      --no-sync               Не копировать бинарники и граф на рабочие узлы
      --no-trace              Отключить запись trace_*.csv
      --no-cpu-stat           Отключить сбор /proc/stat
      --no-plots              Не запускать Python-скрипты построения графиков
  -h, --help                  Показать эту справку

Примеры:
  ./run_all.sh
  ./run_all.sh --plots-only
  ./run_all.sh --seq --mpi-pure --mpi -r "1 2 3 4" -n 3 --clean
  ./run_all.sh --hybrid -c "2:2 3:2 4:2"
EOF
}

GRAPH="${GRAPH:-data/USA-road-t.W.gr}"
COORDS="${COORDS:-data/USA-road-d.W.co}"
K="${K:-32}"
REPEATS="${REPEATS:-3}"
WARMUP_K="${WARMUP_K:-16}"
COOLDOWN_SEC="${COOLDOWN_SEC:-3}"
MAP_STRIDE="${MAP_STRIDE:-4}"
TRACE_ENABLED="${TRACE_ENABLED:-1}"
CPU_STAT_ENABLED="${CPU_STAT_ENABLED:-1}"
BUILD_ENABLED="${BUILD_ENABLED:-1}"
SYNC_ENABLED="${SYNC_ENABLED:-1}"
PLOTS_ENABLED="${PLOTS_ENABLED:-1}"

OMP_THREADS_LIST="${OMP_THREADS_LIST:-1 2}"
MPI_RANKS_LIST="${MPI_RANKS_LIST:-1 2 3 4}"
HYBRID_CONFIGS="${HYBRID_CONFIGS:-2:2 3:2 4:2}"

WORKERS="${WORKERS:-cn01 cn02 cn03}"
HOSTS="${HOSTS:-mgnt,cn01,cn02,cn03}"
HOSTFILE="${HOSTFILE:-}"
OUT_DIR="${OUT_DIR:-out}"
TOP_CSV="${TOP_CSV:-$OUT_DIR/top_nodes_FLA.csv}"
RUNS_CSV="${RUNS_CSV:-$OUT_DIR/runs.csv}"

RUN_SEQ=0
RUN_OMP=0
RUN_MPI_PURE=0
RUN_MPI=0
RUN_HYBRID=0
PLOTS_ONLY=0
MODE_SPECIFIED=0

CLEAN_RUNS_OPT="${CLEAN_RUNS:-}"

enable_mode_token() {
    case "$1" in
        all)
            RUN_SEQ=1; RUN_OMP=1; RUN_MPI_PURE=1; RUN_MPI=1; RUN_HYBRID=1
            ;;
        seq)
            RUN_SEQ=1
            ;;
        omp)
            RUN_OMP=1
            ;;
        mpi-pure|mpi_pure)
            RUN_MPI_PURE=1
            ;;
        mpi)
            RUN_MPI=1
            ;;
        hybrid|mpi+omp)
            RUN_HYBRID=1
            ;;
        *)
            echo "Ошибка: неизвестный режим '$1' (допустимы: all, seq, omp, mpi-pure, mpi, hybrid)" >&2
            exit 1
            ;;
    esac
}

require_arg() {
    if [[ $# -lt 2 ]]; then
        echo "Ошибка: флаг '$1' требует аргумент" >&2
        exit 1
    fi
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --all)
            enable_mode_token all
            MODE_SPECIFIED=1
            shift
            ;;
        --seq)
            RUN_SEQ=1
            MODE_SPECIFIED=1
            shift
            ;;
        --omp)
            RUN_OMP=1
            MODE_SPECIFIED=1
            shift
            ;;
        --mpi-pure|--mpi_pure)
            RUN_MPI_PURE=1
            MODE_SPECIFIED=1
            shift
            ;;
        --mpi)
            RUN_MPI=1
            MODE_SPECIFIED=1
            shift
            ;;
        --hybrid|--mpi+omp)
            RUN_HYBRID=1
            MODE_SPECIFIED=1
            shift
            ;;
        --plots-only)
            PLOTS_ONLY=1
            MODE_SPECIFIED=1
            shift
            ;;
        --mode)
            require_arg "$@"
            IFS=',' read -ra _modes <<< "$2"
            for m in "${_modes[@]}"; do
                enable_mode_token "$m"
            done
            MODE_SPECIFIED=1
            shift 2
            ;;
        --mode=*)
            IFS=',' read -ra _modes <<< "${1#*=}"
            for m in "${_modes[@]}"; do
                enable_mode_token "$m"
            done
            MODE_SPECIFIED=1
            shift
            ;;
        -t|--omp-threads)
            require_arg "$@"
            OMP_THREADS_LIST="${2//,/ }"
            shift 2
            ;;
        --omp-threads=*)
            OMP_THREADS_LIST="${1#*=}"
            OMP_THREADS_LIST="${OMP_THREADS_LIST//,/ }"
            shift
            ;;
        -r|--mpi-ranks)
            require_arg "$@"
            MPI_RANKS_LIST="${2//,/ }"
            shift 2
            ;;
        --mpi-ranks=*)
            MPI_RANKS_LIST="${1#*=}"
            MPI_RANKS_LIST="${MPI_RANKS_LIST//,/ }"
            shift
            ;;
        -c|--hybrid-configs)
            require_arg "$@"
            HYBRID_CONFIGS="${2//,/ }"
            shift 2
            ;;
        --hybrid-configs=*)
            HYBRID_CONFIGS="${1#*=}"
            HYBRID_CONFIGS="${HYBRID_CONFIGS//,/ }"
            shift
            ;;
        -k|--k)
            require_arg "$@"
            K="$2"
            shift 2
            ;;
        --k=*)
            K="${1#*=}"
            shift
            ;;
        -n|--repeats)
            require_arg "$@"
            REPEATS="$2"
            shift 2
            ;;
        --repeats=*)
            REPEATS="${1#*=}"
            shift
            ;;
        --warmup)
            require_arg "$@"
            WARMUP_K="$2"
            shift 2
            ;;
        --warmup=*)
            WARMUP_K="${1#*=}"
            shift
            ;;
        --cooldown)
            require_arg "$@"
            COOLDOWN_SEC="$2"
            shift 2
            ;;
        --cooldown=*)
            COOLDOWN_SEC="${1#*=}"
            shift
            ;;
        --map-stride)
            require_arg "$@"
            MAP_STRIDE="$2"
            shift 2
            ;;
        --map-stride=*)
            MAP_STRIDE="${1#*=}"
            shift
            ;;
        --clean)
            CLEAN_RUNS_OPT="1"
            shift
            ;;
        --no-clean)
            CLEAN_RUNS_OPT="0"
            shift
            ;;
        --no-build)
            BUILD_ENABLED=0
            shift
            ;;
        --no-sync)
            SYNC_ENABLED=0
            shift
            ;;
        --no-trace)
            TRACE_ENABLED=0
            shift
            ;;
        --no-cpu-stat)
            CPU_STAT_ENABLED=0
            shift
            ;;
        --no-plots)
            PLOTS_ENABLED=0
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Ошибка: неизвестный аргумент '$1'" >&2
            usage >&2
            exit 1
            ;;
    esac
done

if [[ "$PLOTS_ONLY" == "1" ]]; then
    RUN_SEQ=0
    RUN_OMP=0
    RUN_MPI_PURE=0
    RUN_MPI=0
    RUN_HYBRID=0
    BUILD_ENABLED=0
    SYNC_ENABLED=0
    WARMUP_K=0
    CPU_STAT_ENABLED=0
    PLOTS_ENABLED=1
    CLEAN_RUNS=0
else
    if [[ "$MODE_SPECIFIED" == "0" ]]; then
        RUN_SEQ=1
        RUN_OMP=1
        RUN_MPI_PURE=1
        RUN_MPI=1
        RUN_HYBRID=1
    fi

    if [[ -n "$CLEAN_RUNS_OPT" ]]; then
        CLEAN_RUNS="$CLEAN_RUNS_OPT"
    elif [[ "$RUN_SEQ" == "1" && "$RUN_OMP" == "1" && "$RUN_MPI_PURE" == "1" && "$RUN_MPI" == "1" && "$RUN_HYBRID" == "1" ]]; then
        CLEAN_RUNS=1
    else
        CLEAN_RUNS=0
    fi
fi

NEED_WORKERS=0
if [[ "$RUN_MPI_PURE" == "1" || "$RUN_MPI" == "1" || "$RUN_HYBRID" == "1" ]]; then
    NEED_WORKERS=1
fi

GRAPH_ABS="$(abs_path "$GRAPH")"
COORDS_ABS="$(abs_path "$COORDS")"
OUT_DIR_ABS="$(abs_path "$OUT_DIR")"
TRACE_DIR_ABS="$OUT_DIR_ABS/traces"
TOP_CSV_ABS="$(abs_path "$TOP_CSV")"
RUNS_CSV_ABS="$(abs_path "$RUNS_CSV")"

SEQ_BIN="$WORKDIR/brandes_seq"
OMP_BIN="$WORKDIR/brandes_omp"
MPI_PURE_BIN="$WORKDIR/brandes_mpi"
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
    if [[ "$NEED_WORKERS" == "1" ]]; then
        for h in $WORKERS; do
            ssh -o ConnectTimeout=5 "$h" "pkill -f 'grep -E \^cpu\[0-9\]+ /proc/stat' 2>/dev/null || true" >/dev/null 2>&1 || true
        done
    fi
    STAT_ACTIVE=0
}

collect_cpu_stat() {
    if [[ "$CPU_STAT_ENABLED" != "1" ]]; then
        return
    fi
    stop_cpu_stat
    if [[ "$NEED_WORKERS" == "1" ]]; then
        for h in $WORKERS; do
            scp -q "$h:$OUT_DIR_ABS/proc_stat_${h}.log" "$OUT_DIR_ABS/proc_stat_${h}.log" 2>/dev/null || true
        done
    fi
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
    if [[ "$NEED_WORKERS" == "1" ]]; then
        for h in $WORKERS; do
            ssh -o ConnectTimeout=5 "$h" "mkdir -p '$OUT_DIR_ABS'; rm -f '$OUT_DIR_ABS/proc_stat_${h}.log'" 2>/dev/null || true
        done
    fi

    (
        while true; do
            echo "=== $(date +%s) ==="
            grep -E '^cpu[0-9]+' /proc/stat
            sleep 1
        done
    ) > "$OUT_DIR_ABS/proc_stat_mgnt.log" 2>&1 &
    STAT_MGNT_PID=$!

    if [[ "$NEED_WORKERS" == "1" ]]; then
        for h in $WORKERS; do
            ssh -o ConnectTimeout=5 "$h" "nohup bash -c 'while true; do echo \"=== \$(date +%s) ===\"; grep -E \"^cpu[0-9]+\" /proc/stat; sleep 1; done' > '$OUT_DIR_ABS/proc_stat_${h}.log' 2>&1 </dev/null &" >/dev/null 2>&1 || true
        done
    fi
    STAT_ACTIVE=1
}

cooldown() {
    if [[ "$COOLDOWN_SEC" -gt 0 ]]; then
        sleep "$COOLDOWN_SEC"
    fi
}

prune_runs_csv() {
    local mode="$1" k="$2" r="$3" t="$4"
    [[ -f "$RUNS_CSV_ABS" ]] || return 0
    awk -F',' -v m="$mode" -v k="$k" -v r="$r" -v t="$t" '
        NR == 1 || !($1 == m && $4 == k && $5 == r && $6 == t)
    ' "$RUNS_CSV_ABS" > "${RUNS_CSV_ABS}.tmp" && mv "${RUNS_CSV_ABS}.tmp" "$RUNS_CSV_ABS"
}

mpi_loc_args=(--host "$HOSTS")
if [[ -n "$HOSTFILE" ]]; then
    HOSTFILE_ABS="$(abs_path "$HOSTFILE")"
    if [[ -f "$HOSTFILE_ABS" ]]; then
        mpi_loc_args=(--hostfile "$HOSTFILE_ABS")
    fi
fi

run_mpi_pure_cfg() {
    local r="$1"

    prune_runs_csv "mpi" "$K" "$r" 1

    for rep in $(seq 1 "$REPEATS"); do
        local trace_arg="/dev/null"
        if [[ "$TRACE_ENABLED" == "1" && "$rep" -eq "$REPEATS" ]]; then
            trace_arg="$TRACE_DIR_ABS/trace_mpi_pure_r${r}.csv"
        fi
        echo "--- mpi-pure: r=${r} (без OpenMP, повтор ${rep}/${REPEATS}) ---"
        PMIX_MCA_ptl_tcp_if_include="enp0s8" \
        PRTE_MCA_oob_tcp_if_include="enp0s8" \
        OMPI_MCA_pml="ob1" \
        OMPI_MCA_btl="self,tcp" \
        OMPI_MCA_btl_tcp_if_include="enp0s8" \
        OMPI_MCA_oob_tcp_if_include="enp0s8" \
        OMPI_MCA_btl_tcp_ipv6_fail_if_nonexistent="0" \
        OMPI_MCA_mpi_yield_when_idle="1" \
        mpirun \
            "${mpi_loc_args[@]}" \
            --map-by ppr:1:node \
            --bind-to none \
            -np "$r" \
            -x PMIX_MCA_ptl_tcp_if_include \
            -x PRTE_MCA_oob_tcp_if_include \
            -x OMPI_MCA_pml \
            -x OMPI_MCA_btl \
            -x OMPI_MCA_btl_tcp_if_include \
            -x OMPI_MCA_oob_tcp_if_include \
            -x OMPI_MCA_btl_tcp_ipv6_fail_if_nonexistent \
            -x OMPI_MCA_mpi_yield_when_idle \
            "$MPI_PURE_BIN" "$GRAPH_ABS" "$K" /dev/null "$RUNS_CSV_ABS" "$trace_arg"
    done
    cooldown
}

run_mpi_omp_cfg() {
    local label="$1"
    local r="$2"
    local t="$3"

    prune_runs_csv "mpi+omp" "$K" "$r" "$t"

    for rep in $(seq 1 "$REPEATS"); do
        local trace_arg="/dev/null"
        if [[ "$TRACE_ENABLED" == "1" && "$rep" -eq "$REPEATS" ]]; then
            trace_arg="$TRACE_DIR_ABS/trace_mpi_r${r}_t${t}.csv"
        fi
        echo "--- ${label}: r=${r}, t=${t} (всего потоков: $((r * t)), повтор ${rep}/${REPEATS}) ---"
        OMP_NUM_THREADS="$t" \
        OMP_WAIT_POLICY="PASSIVE" \
        GOMP_SPINCOUNT="0" \
        OMP_PROC_BIND="close" \
        OMP_PLACES="cores" \
        PMIX_MCA_ptl_tcp_if_include="enp0s8" \
        PRTE_MCA_oob_tcp_if_include="enp0s8" \
        OMPI_MCA_pml="ob1" \
        OMPI_MCA_btl="self,tcp" \
        OMPI_MCA_btl_tcp_if_include="enp0s8" \
        OMPI_MCA_oob_tcp_if_include="enp0s8" \
        OMPI_MCA_btl_tcp_ipv6_fail_if_nonexistent="0" \
        OMPI_MCA_mpi_yield_when_idle="1" \
        mpirun \
            "${mpi_loc_args[@]}" \
            --map-by ppr:1:node \
            --bind-to none \
            -np "$r" \
            -x OMP_NUM_THREADS \
            -x OMP_WAIT_POLICY \
            -x GOMP_SPINCOUNT \
            -x OMP_PROC_BIND \
            -x OMP_PLACES \
            -x PMIX_MCA_ptl_tcp_if_include \
            -x PRTE_MCA_oob_tcp_if_include \
            -x OMPI_MCA_pml \
            -x OMPI_MCA_btl \
            -x OMPI_MCA_btl_tcp_if_include \
            -x OMPI_MCA_oob_tcp_if_include \
            -x OMPI_MCA_btl_tcp_ipv6_fail_if_nonexistent \
            -x OMPI_MCA_mpi_yield_when_idle \
            "$MPI_BIN" "$GRAPH_ABS" "$K" /dev/null "$RUNS_CSV_ABS" "$trace_arg"
    done
    cooldown
}

echo "=== 0. План запуска ==="
echo "Режимы: seq=$RUN_SEQ, omp=$RUN_OMP, mpi-pure=$RUN_MPI_PURE, mpi=$RUN_MPI, hybrid=$RUN_HYBRID, plots-only=$PLOTS_ONLY | K=$K, repeats=$REPEATS, clean=$CLEAN_RUNS"

if [[ "$PLOTS_ONLY" != "1" ]]; then
    echo "=== 1. Проверка ресурсов узлов ==="
    echo "mgnt: $(nproc)"
    if [[ "$NEED_WORKERS" == "1" ]]; then
        for h in $WORKERS; do
            echo -n "$h: "
            ssh -o ConnectTimeout=5 "$h" "nproc"
        done
    fi
fi

if [[ "$BUILD_ENABLED" == "1" ]]; then
    echo "=== 2. Сборка бинарных файлов ==="
    rm -f "$WORKDIR/brandes_core.o"
    gcc -O3 -march=native -std=c11 -Wall -Wextra -c "$WORKDIR/brandes_core.c" -o "$WORKDIR/brandes_core.o"

    if [[ "$RUN_SEQ" == "1" || "$WARMUP_K" -gt 0 ]]; then
        rm -f "$SEQ_BIN"
        gcc -O3 -march=native -std=c11 -Wall -Wextra "$WORKDIR/brandes_seq.c" "$WORKDIR/brandes_core.o" -o "$SEQ_BIN"
    fi
    if [[ "$RUN_OMP" == "1" ]]; then
        rm -f "$OMP_BIN"
        gcc -O3 -march=native -std=c11 -Wall -Wextra -fopenmp "$WORKDIR/brandes_omp.c" "$WORKDIR/brandes_core.o" -o "$OMP_BIN"
    fi
    if [[ "$RUN_MPI_PURE" == "1" ]]; then
        rm -f "$MPI_PURE_BIN"
        mpicc -O3 -march=native -std=c11 -Wall -Wextra "$WORKDIR/brandes_mpi.c" "$WORKDIR/brandes_core.o" -o "$MPI_PURE_BIN"
    fi
    if [[ "$RUN_MPI" == "1" || "$RUN_HYBRID" == "1" ]]; then
        rm -f "$MPI_BIN"
        mpicc -O3 -march=native -std=c11 -Wall -Wextra -fopenmp "$WORKDIR/brandes_mpi_omp.c" "$WORKDIR/brandes_core.o" -o "$MPI_BIN"
    fi
fi

if [[ "$NEED_WORKERS" == "1" && "$SYNC_ENABLED" == "1" ]]; then
    echo "=== 3. Синхронизация исполняемых файлов и графа на рабочие узлы ==="
    for h in $WORKERS; do
        ssh -o ConnectTimeout=5 "$h" "mkdir -p '$WORKDIR/data'"
        if [[ "$RUN_MPI_PURE" == "1" && -f "$MPI_PURE_BIN" ]]; then
            scp -q "$MPI_PURE_BIN" "$h:$MPI_PURE_BIN"
        fi
        if [[ ("$RUN_MPI" == "1" || "$RUN_HYBRID" == "1") && -f "$MPI_BIN" ]]; then
            scp -q "$MPI_BIN" "$h:$MPI_BIN"
        fi
        if [[ -f "$GRAPH_ABS" ]]; then
            scp -q "$GRAPH_ABS" "$h:$GRAPH_ABS"
        fi
    done
fi

if [[ "$CLEAN_RUNS" == "1" ]]; then
    rm -f "$RUNS_CSV_ABS" "$TRACE_DIR_ABS"/*.csv "$TRACE_DIR_ABS"/*.png
fi

if [[ "$WARMUP_K" -gt 0 && -x "$SEQ_BIN" ]]; then
    echo "=== Прогрев перед серией замеров (K=$WARMUP_K) ==="
    "$SEQ_BIN" "$GRAPH_ABS" "$WARMUP_K" /dev/null /dev/null /dev/null >/dev/null
    cooldown
fi

start_cpu_stat

if [[ "$RUN_SEQ" == "1" ]]; then
    echo "=== 4. Эталонная последовательная версия (seq) ==="
    prune_runs_csv "seq" "$K" 1 1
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
    cooldown
fi

if [[ "$RUN_OMP" == "1" ]]; then
    echo "=== 5. Версия OpenMP (потоки: [$OMP_THREADS_LIST], повторов: $REPEATS) ==="
    for t in $OMP_THREADS_LIST; do
        prune_runs_csv "omp" "$K" 1 "$t"
        for rep in $(seq 1 "$REPEATS"); do
            trace_arg="/dev/null"
            if [[ "$TRACE_ENABLED" == "1" && "$rep" -eq "$REPEATS" ]]; then
                trace_arg="$TRACE_DIR_ABS/trace_omp_t${t}.csv"
            fi
            echo "--- omp: t=$t, повтор $rep/$REPEATS ---"
            OMP_NUM_THREADS="$t" \
            OMP_WAIT_POLICY="PASSIVE" \
            GOMP_SPINCOUNT="0" \
            OMP_PROC_BIND="close" \
            OMP_PLACES="cores" \
            "$OMP_BIN" "$GRAPH_ABS" "$K" /dev/null "$RUNS_CSV_ABS" "$trace_arg"
        done
        cooldown
    done
fi

if [[ "$RUN_MPI_PURE" == "1" ]]; then
    echo "=== 6. Отдельное исследование: чистый MPI без OpenMP (ранги: [$MPI_RANKS_LIST], повторов: $REPEATS) ==="
    for r in $MPI_RANKS_LIST; do
        run_mpi_pure_cfg "$r"
    done
fi

if [[ "$RUN_MPI" == "1" ]]; then
    echo "=== 7. MPI через гибридную версию (OMP_NUM_THREADS=1; ранги: [$MPI_RANKS_LIST], повторов: $REPEATS) ==="
    for r in $MPI_RANKS_LIST; do
        run_mpi_omp_cfg "mpi+omp (t=1)" "$r" 1
    done
fi

if [[ "$RUN_HYBRID" == "1" ]]; then
    echo "=== 8. Гибридная версия MPI+OpenMP (конфигурации: [$HYBRID_CONFIGS], повторов: $REPEATS) ==="
    for cfg in $HYBRID_CONFIGS; do
        if [[ "$cfg" != *:* ]]; then
            echo "Ошибка: конфигурация '$cfg' должна иметь формат r:t (например, 2:2)" >&2
            exit 1
        fi
        IFS=':' read -r r t <<< "$cfg"
        run_mpi_omp_cfg "mpi+omp" "$r" "$t"
    done
fi

collect_cpu_stat

if [[ "$PLOTS_ENABLED" == "1" ]]; then
    echo "=== 9. Построение всех графиков и карт ==="

    if [[ -f "$WORKDIR/plot_brandes.py" ]]; then
        runs_arg=""
        if [[ -f "$RUNS_CSV_ABS" ]] && grep -q '^seq,' "$RUNS_CSV_ABS"; then
            runs_arg="$RUNS_CSV_ABS"
        else
            echo "Предупреждение: в $RUNS_CSV_ABS нет базовой строки seq — графики ускорения будут пропущены."
        fi
        python3 "$WORKDIR/plot_brandes.py" \
            --top-csv "$TOP_CSV_ABS" \
            --runs-csv "$runs_arg" \
            --traces-dir "$TRACE_DIR_ABS" \
            --out-dir "$OUT_DIR_ABS" \
            --k "$K"
    fi

    if [[ -f "$WORKDIR/plot_core_steps.py" ]] && compgen -G "$OUT_DIR_ABS/proc_stat_*.log" >/dev/null; then
        python3 "$WORKDIR/plot_core_steps.py" \
            --stat-glob "$OUT_DIR_ABS/proc_stat_*.log" \
            --out-dir "$OUT_DIR_ABS"
    fi

    if [[ -f "$WORKDIR/plot_western_map.py" && -f "$COORDS_ABS" && -f "$GRAPH_ABS" ]]; then
        python3 "$WORKDIR/plot_western_map.py" \
            --co "$COORDS_ABS" \
            --gr "$GRAPH_ABS" \
            --out "$OUT_DIR_ABS/road_map.png" \
            --stride "$MAP_STRIDE"
    fi

    if [[ -f "$WORKDIR/plot_top_map.py" && -f "$TOP_CSV_ABS" && -f "$COORDS_ABS" ]]; then
        python3 "$WORKDIR/plot_top_map.py" \
            --top-csv "$TOP_CSV_ABS" \
            --co "$COORDS_ABS" \
            --gr "$GRAPH_ABS" \
            --out-dir "$OUT_DIR_ABS" \
            --top-n 10 \
            --annotate-n 10

        python3 "$WORKDIR/plot_top_map.py" \
            --top-csv "$TOP_CSV_ABS" \
            --co "$COORDS_ABS" \
            --gr "$GRAPH_ABS" \
            --out-dir "$OUT_DIR_ABS" \
            --top-n 100 \
            --annotate-n 10

        python3 "$WORKDIR/plot_top_map.py" \
            --top-csv "$TOP_CSV_ABS" \
            --co "$COORDS_ABS" \
            --gr "$GRAPH_ABS" \
            --out-dir "$OUT_DIR_ABS" \
            --top-n 10 \
            --annotate-n 10 \
            --full-map \
            --edge-stride "$MAP_STRIDE"

        python3 "$WORKDIR/plot_top_map.py" \
            --top-csv "$TOP_CSV_ABS" \
            --co "$COORDS_ABS" \
            --gr "$GRAPH_ABS" \
            --out-dir "$OUT_DIR_ABS" \
            --top-n 100 \
            --annotate-n 0 \
            --full-map \
            --edge-stride "$MAP_STRIDE"
    fi
fi

echo "Готово. Результаты сохранены в $OUT_DIR_ABS"
