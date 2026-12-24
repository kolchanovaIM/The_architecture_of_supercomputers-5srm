# Параллельный алгоритм Брандеса: OpenMP и MPI (курсовый проект)

Проект вычисляет приближённую **посредственность (betweenness centrality)** вершин
алгоритмом Брандеса на дорожном графе США DIMACS `USA-road-t.W`
(6 262 104 вершины, 15 248 146 рёбер) и сравнивает четыре реализации:

| Реализация | Исполняемый файл | Параллелизм |
|---|---|---|
| Эталон (последовательная) | `brandes_seq` | нет |
| OpenMP | `brandes_omp` | потоки в одном процессе |
| Чистый MPI | `brandes_mpi` | процессы (ранги) между узлами |
| Гибрид MPI + OpenMP | `brandes_mpi_omp` | ранги между узлами + потоки внутри ранга |

Замеры (время, ускорение, эффективность, балансировка) собираются скриптом
`run_all.sh`, графики строятся Python-скриптами, текст отчёта лежит
в `Course work/Report/`.

---

## Структура проекта

```
The_architecture_of_supercomputers-5srm/
├── README.md                          ← этот файл
└── Course work/
    ├── src/                           ← исходники, скрипты, результаты замеров
    │   ├── brandes_core.h             ← ядро: CSR-граф, куча, структуры
    │   ├── brandes_core.c             ← ядро: Dijkstra, обратный проход Brandes
    │   ├── brandes_seq.c              ← эталонная последовательная версия
    │   ├── brandes_omp.c              ← версия OpenMP
    │   ├── brandes_mpi.c              ← версия чистого MPI (без OpenMP)
    │   ├── brandes_mpi_omp.c          ← гибридная версия MPI + OpenMP
    │   ├── run_all.sh                 ← сборка + запуски + графики (основной скрипт)
    │   ├── plot_brandes.py            ← графики ускорения, анализа потоков и балансировки
    │   ├── plot_core_steps.py         ← графики загрузки ядер (по журналам /proc/stat)
    │   ├── plot_western_map.py        ← карта рёбер США (road_map.png)
    │   ├── plot_top_map.py            ← карты топ-10 / топ-100 вершин
    │   ├── runs.csv                   ← результаты замеров (те, что в отчёте)
    │   └── data/                      ← сюда скачать датасет (создаётся вручную)
    └── Report/
        ├── Отчет OPM и MPI.tex        ← отчёт (LaTeX)
        └── out/                       ← готовые графики PNG, вставленные в отчёт
```

**Модули подробно**

| Файл | Назначение |
|---|---|
| `brandes_core.h` / `brandes_core.c` | общее ядро для всех четырёх версий: представление графа CSR, 4-ary min-heap, разбор файла DIMACS, обход из одного источника (прямой + обратный проходы), суммарный `checksum` |
| `brandes_seq.c` | эталон: последовательный цикл по `K` источникам; с него считается ускорение |
| `brandes_omp.c` | один параллельный регион OpenMP, `omp for` с динамическим распределением, локальные массивы центральности + редукция |
| `brandes_mpi.c` | чистый MPI: полный граф на каждом ранге, циклическое деление источников (`idx += mpi_ranks`), `MPI_Reduce` на ранге 0 |
| `brandes_mpi_omp.c` | гибрид: `MPI_Init_thread(MPI_THREAD_FUNNELED)`, источники по рангам, внутри — OpenMP; та же обёртка используется для MPI при `OMP_NUM_THREADS=1` |
| `run_all.sh` | сборка (`gcc`/`mpicc`), прогрев, прогоны всех конфигураций с повторами, копирование бинарников и графа на рабочие узлы, сбор журналов загрузки ядер, вызов Python-графиков |
| `plot_brandes.py` | по `runs.csv` и `out/traces/trace_*.csv`: кривые масштабирования и ускорения, анализ потоков, 14 графиков балансировки |
| `plot_core_steps.py` | по `out/proc_stat_*.log`: загрузка каждого ядра во времени |
| `plot_western_map.py`, `plot_top_map.py` | карты: рёбра графа по координатам `.co`, отметки топ-вершин |
| `runs.csv` | столбцы `mode,vertices,edges,k,mpi_ranks,omp_threads,compute_sec,checksum` |

---

## Зависимости (все библиотеки и пакеты)

### Управляющий узел / машина с исходниками (`mgnt`)

```bash
sudo apt update
sudo apt install -y gcc build-essential \
    openmpi-bin libopenmpi-dev \
    python3 python3-matplotlib python3-numpy \
    gzip openssh-client
```

* `gcc`, `build-essential` — компиляция C11-исходников;
* `openmpi-bin` — `mpirun`; `libopenmpi-dev` — `mpicc` (сборка MPI-версий);
* `python3`, `python3-matplotlib`, `python3-numpy` — построение графиков и карт;
* `gzip` — распаковка датасета;
* `openssh-client` — доступ к рабочим узлам (нужен только для кластерного запуска).

OpenMP входит в компилятор `gcc` (библиотека `libgomp`) — отдельного пакета не требует.

### Рабочие узлы `cn01`, `cn02`, `cn03` (для MPI-прогонов)

```bash
sudo apt install -y openmpi-bin
```

(только рантайм Open MPI для запуска рангов; `sudo` — если его ещё нет).

### Необязательно

`git`, `graphviz`, `xfce4` устанавливались в ходе работы, но **для запуска
проекта не требуются**.

---

## Датасет

Скачивается **отдельно, в архив включать не нужно** (файлы большие).
Исходный ресурс `www.dis.uniroma1.it` недоступен — зеркало `web.archive.org`:

```bash
cd "Course work/src"
mkdir -p data && cd data

wget -L "https://web.archive.org/web/20120213151113/http://www.dis.uniroma1.it/~challenge9/data/USA-road-t/USA-road-t.W.gr.gz"
gzip -dk USA-road-t.W.gr.gz

wget -L "https://web.archive.org/web/20120213151113/http://www.dis.uniroma1.it/~challenge9/data/USA-road-d/USA-road-d.W.co.gz"
gzip -dk USA-road-d.W.co.gz
```

Проверка:

```bash
grep -m1 "^p sp" data/USA-road-t.W.gr   # ожидается: p sp 6262104 15248146
```

* `data/USA-road-t.W.gr` — **обязателен**: рёбра с весами (время проезда);
* `data/USA-road-d.W.co` — координаты вершин, нужны **только для карт**;
  без него скрипты карт просто пропускаются.

---

## Сборка

Сборка выполняется автоматически внутри `run_all.sh`. Вручную то же самое:

```bash
cd "Course work/src"
gcc -O3 -march=native -std=c11 -Wall -Wextra -c brandes_core.c -o brandes_core.o
gcc -O3 -march=native -std=c11 -Wall -Wextra brandes_seq.c    brandes_core.o -o brandes_seq
gcc -O3 -march=native -std=c11 -Wall -Wextra -fopenmp brandes_omp.c brandes_core.o -o brandes_omp
mpicc -O3 -march=native -std=c11 -Wall -Wextra brandes_mpi.c   brandes_core.o -o brandes_mpi
mpicc -O3 -march=native -std=c11 -Wall -Wextra -fopenmp brandes_mpi_omp.c brandes_core.o -o brandes_mpi_omp
```

---

## Запуск

### 1. Проверка на одной машине (без кластера)

```bash
cd "Course work/src"
./run_all.sh --seq --omp            # эталон + OpenMP, без ssh
```

Прогрев (`K=16`), затем `REPEATS=3` прогона каждой конфигурации с паузами.
Одна последовательная итерация на `K=32` занимает ~23 с — это нормально.

Проверить MPI вручную на одной машине (для ознакомления):

```bash
mpirun -np 2 ./brandes_mpi data/USA-road-t.W.gr 32 /dev/null out/runs.csv /dev/null
```

### 2. Полный запуск на кластере (все пять конфигураций)

Требуется кластер из 4 узлов (`mgnt`, `cn01`, `cn02`, `cn03`):

1. **SSH без пароля** с `mgnt` на все узлы:
   ```bash
   ssh-keygen -t ed25519 -N "" -f ~/.ssh/id_ed25519   # один раз
   for h in cn01 cn02 cn03; do ssh-copy-id "$h"; done
   ```
2. Скрипт зафиксирован на внутреннем интерфейсе стенда **`enp0s8`**
   (параметры транспорта Open MPI в `run_all.sh`). На другом стенде замените
   `enp0s8` на свой интерфейс или уберите эти переменные окружения.
3. Запуск:
   ```bash
   cd "Course work/src"
   ./run_all.sh                 # все версии: seq, omp, mpi-pure, mpi (t=1), hybrid
   ```

Скрипт сам: соберёт бинарники → скопирует их и граф на рабочие узлы
(`scp`) → выполнит прогоны через `mpirun --host mgnt,cn01,cn02,cn03
--map-by ppr:1:node --bind-to none` → соберёт журналы загрузки ядер →
построит все графики.

Конфигурации по умолчанию: OpenMP `t = 1, 2`; MPI-ранги `r = 1..4`;
гибрид `r:t = 2:2, 3:2, 4:2` (всего 14 конфигураций × 3 повтора).

### 3. Только графики по уже собранным данным

```bash
./run_all.sh --plots-only        # не пересобирает и не запускает ничего
```

### Полезные флаги `run_all.sh`

| Флаг | Назначение (значение по умолчанию) |
|---|---|
| `--all` / `--seq` / `--omp` / `--mpi-pure` / `--mpi` / `--hybrid` | выбор версий; по умолчанию запускаются все |
| `--mode seq,omp,...` | то же списком |
| `-t, --omp-threads "1 2"` | потоки OpenMP |
| `-r, --mpi-ranks "1 2 3 4"` | числа рангов (чистый MPI и MPI при `t=1`) |
| `-c, --hybrid-configs "2:2 3:2 4:2"` | пары `ранги:потоки` гибрида |
| `-k, --k 32` | число стартовых вершин `K` (фактический дефолт — **32**; в тексте `--help` указано устаревшее 64) |
| `-n, --repeats 3` | повторов каждой конфигурации |
| `--warmup 16`, `--cooldown 3` | прогрев и пауза между конфигурациями, сек |
| `--clean` / `--no-clean` | очистить `runs.csv` с трассами перед серией / сохранить |
| `--no-build`, `--no-sync`, `--no-trace`, `--no-cpu-stat`, `--no-plots` | отключить отдельные этапы |
| `--plots-only` | только построить графики |
| `-h, --help` | полная справка |

Переменные окружения (задаются перед запуском): `GRAPH`, `COORDS`, `K`,
`REPEATS`, `HOSTS` (`mgnt,cn01,cn02,cn03`), `WORKERS` (`cn01 cn02 cn03`),
`OUT_DIR`, `OMP_THREADS_LIST`, `MPI_RANKS_LIST`, `HYBRID_CONFIGS`,
`MAP_STRIDE`, `TRACE_ENABLED`, `CPU_STAT_ENABLED`.

### Ручной запуск одной программы

```
./<бинарник> <graph.gr> <K> [top_nodes.csv] [runs.csv] [trace.csv]
```

```bash
./brandes_seq    data/USA-road-t.W.gr 32 out/top_nodes.csv out/runs.csv out/traces/trace_seq.csv
OMP_NUM_THREADS=2 ./brandes_omp data/USA-road-t.W.gr 32 /dev/null out/runs.csv out/traces/trace_omp_t2.csv
mpirun -np 4 ./brandes_mpi     data/USA-road-t.W.gr 32 /dev/null out/runs.csv /dev/null
OMP_NUM_THREADS=2 mpirun -np 2 -x OMP_NUM_THREADS ./brandes_mpi_omp data/USA-road-t.W.gr 32 /dev/null out/runs.csv /dev/null
```

Отрицательные проверки корректности: равные `checksum` между версиями при
одинаковых `K` и `r = 1`, одинаковая таблица топ-100.

---

## Выходные файлы (`Course work/src/out/`)

| Файл | Содержимое |
|---|---|
| `runs.csv` | каждая строка: режим, размеры графа, `K`, ранги, потоки, `compute_sec`, `checksum` |
| `traces/trace_*.csv` | на каждый источник: ранг, поток, вершина, время начала/конца — для графиков балансировки |
| `top_nodes_FLA.csv` | таблица топ-100 вершин (записывается на последнем повторе `seq`) |
| `proc_stat_*.log` | журнал загрузки ядер каждую секунду (для `plot_core_steps.py`) |
| `*.png` | графики масштабирования, ускорения, потоков, балансировки, карты |

Итоговые PNG, вставленные в отчёт, уже лежат в `Course work/Report/out/`.

---

## Что положить в архив преподавателю

Преподавателю нужны **исходники + отчёт + эта инструкция**; зависимости
ставятся одной командой из раздела «Зависимости», датасет качается по
разделу «Датасет».

**Включать:**

1. `README.md` — инструкция (зависимости, датасет, запуск);
2. `Course work/src/` — все исходники (`.c`, `.h`), `run_all.sh`,
   `plot_*.py`, `runs.csv`;
3. `Course work/src/out/` — если уже запускались: трассы и журналы ядер,
   чтобы графики пересоздались полностью;
4. `Course work/Report/` — отчёт `.tex` и готовые графики `out/*.png`.

**Не включать:**

* `Course work/src/data/` — датасет (сотни мегабайт, качается по README);
* собранные бинарники `brandes_seq`, `brandes_omp`, `brandes_mpi`,
  `brandes_mpi_omp` и `brandes_core.o` — на машине преподавателя
  соберутся заново (флаги `-march=native` делает сборку машинозависимой);
* каталог `.git` и временные файлы сборки LaTeX (`.aux`, `.log`,
  `.synctex.gz` — они перечислены в `Course work/.gitignore`).

**Команда упаковки** (из корня репозитория):

```bash
tar --exclude='.git' \
    --exclude='Course work/src/data' \
    --exclude='Course work/src/brandes_seq' \
    --exclude='Course work/src/brandes_omp' \
    --exclude='Course work/src/brandes_mpi' \
    --exclude='Course work/src/brandes_mpi_omp' \
    --exclude='Course work/src/brandes_core.o' \
    --exclude='Course work/Report/*.aux' \
    --exclude='Course work/Report/*.synctex.gz' \
    -czf bc_project.tar.gz README.md "Course work"
```

**Порядок действий у преподавателя после распаковки:**

```bash
# 1. зависимости (одна команда, раздел «Зависимости»)
sudo apt install -y gcc build-essential openmpi-bin libopenmpi-dev \
    python3 python3-matplotlib python3-numpy gzip

# 2. датасет (раздел «Датасет»), положить в Course work/src/data/

# 3. проверка: последовательная + OpenMP на любой машине
cd "Course work/src"
./run_all.sh --seq --omp

# 4. графики по готовым данным (без перезапуска замеров)
./run_all.sh --plots-only

# 5. полные MPI-прогоны — на кластере из 4 узлов (раздел «Запуск», п. 2)
./run_all.sh
```
