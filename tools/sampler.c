// Watches one process, read-only: every 2 s, CPU time per thread group (as % of one core), time spent waiting for a core,
// clocks, GPU load, memory pressure. sampler <cmdline substring> <max wait s> <out dir>. Prints the pid once found.
#define _GNU_SOURCE
#include <dirent.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
typedef unsigned long long u64;
static int slurp(const char* p, char* b, int n) { FILE* f = fopen(p, "r"); if (!f) { b[0] = 0; return 0; } int k = fread(b, 1, n - 1, f); b[k > 0 ? k : 0] = 0; fclose(f); return k; }
static int find(const char* pat, int* tid) {
    DIR* d = opendir("/proc"); struct dirent* e; char p[300], b[512]; int r = 0;
    while (d && !r && (e = readdir(d))) { int pid = atoi(e->d_name); if (pid <= 0 || pid == getpid()) continue;
        snprintf(p, sizeof p, "/proc/%d/cmdline", pid); int k = slurp(p, b, sizeof b); for (int i = 0; i < k; i++) if (!b[i]) b[i] = ' '; if (!strstr(b, pat) || strstr(b, "sampler") || strstr(b, "record.sh")) continue;
        snprintf(p, sizeof p, "/proc/%d/task", pid); DIR* t = opendir(p); struct dirent* x;
        while (t && (x = readdir(t))) { snprintf(p, sizeof p, "/proc/%d/task/%s/comm", pid, x->d_name); slurp(p, b, 64); if (!strncmp(b, "Render thread", 13)) { r = pid; *tid = atoi(x->d_name); } } if (t) closedir(t); }
    if (d) closedir(d); return r; }
static const char* const groups[] = {"Render thread", "Worker-Main", "Server thread", "C1 Comp", "C2 Comp", "GC Thread", "G1 ", "VM Thread", "mali", "other"};
enum { NG = sizeof groups / sizeof *groups, MAXT = 1024 };
static struct { int tid; u64 run, wait; } old[MAXT]; static int no;
int main(int c, char** v) {
    if (c < 4) return 2;
    int pid = 0, tid = 0; for (int i = 0; i < atoi(v[2]) && !(pid = find(v[1], &tid)); i++) sleep(1);
    if (!pid) return 1;
    char p[400], b[4096]; snprintf(p, sizeof p, "%s/pid", v[3]); FILE* f = fopen(p, "w"); fprintf(f, "%d %d\n", pid, tid); fclose(f);
    snprintf(p, sizeof p, "%s/threads.txt", v[3]); f = fopen(p, "w"); setvbuf(f, NULL, _IOLBF, 0); u64 t0 = 0;
    for (int it = 0;; it++, sleep(2)) {
        snprintf(p, sizeof p, "/proc/%d/task", pid); DIR* d = opendir(p); if (!d) break; struct dirent* e; u64 run[NG] = {0}, wait[NG] = {0}; int cnt[NG] = {0};
        struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); u64 t = ts.tv_sec * 1000000000ull + ts.tv_nsec; struct { int tid; u64 run, wait; } now[MAXT]; int nn = 0, cpu = -1;
        while ((e = readdir(d))) { int id = atoi(e->d_name); if (id <= 0 || nn == MAXT) continue; char nm[64]; u64 r = 0, w = 0;
            snprintf(p, sizeof p, "/proc/%d/task/%d/comm", pid, id); slurp(p, nm, sizeof nm); snprintf(p, sizeof p, "/proc/%d/task/%d/schedstat", pid, id); slurp(p, b, sizeof b); sscanf(b, "%llu %llu", &r, &w);
            int g = 0; while (id != tid && g < NG - 1 && strncmp(nm, groups[g], strlen(groups[g]))) g++; cnt[g]++;
            for (int k = 0; k < no; k++) if (old[k].tid == id) { run[g] += r - old[k].run; wait[g] += w - old[k].wait; break; }
            now[nn].tid = id; now[nn].run = r; now[nn++].wait = w;
            if (id == tid) { snprintf(p, sizeof p, "/proc/%d/task/%d/stat", pid, id); slurp(p, b, sizeof b); char* q = strrchr(b, ')'); for (int k = 0; q && k < 37; k++) { q = strchr(q + 1, ' '); } if (q) cpu = atoi(q); } }
        closedir(d); if (!nn) break; memcpy(old, now, sizeof(*now) * nn); no = nn; struct tm lt; time_t s = time(NULL); localtime_r(&s, &lt);
        if (t0) { double el = (t - t0) / 100.; fprintf(f, "%02d:%02d:%02d", lt.tm_hour, lt.tm_min, lt.tm_sec); for (int g = 0; g < NG; g++) if (cnt[g]) fprintf(f, " | %s x%d %.0f%% wait %.0f%%", groups[g], cnt[g], run[g] / el, wait[g] / el);
            fprintf(f, " | on cpu%d | MHz", cpu); int cl[] = {0, 4, 7}; for (int k = 0; k < 3; k++) { snprintf(p, sizeof p, "/sys/devices/system/cpu/cpu%d/cpufreq/scaling_cur_freq", cl[k]); slurp(p, b, 32); fprintf(f, " %d", atoi(b) / 1000); }
            slurp("/sys/kernel/ged/hal/gpu_utilization", b, 32); fprintf(f, " | gpu %d%%", atoi(b)); slurp("/proc/meminfo", b, sizeof b); char* q = strstr(b, "MemAvailable:"); fprintf(f, " | free %d MB", q ? atoi(q + 13) / 1024 : 0);
            slurp("/proc/pressure/memory", b, sizeof b); q = strstr(b, "avg10="); fprintf(f, " | mem stall %.4s", q ? q + 6 : "?"); snprintf(p, sizeof p, "/proc/%d/task/%d/stat", pid, tid); slurp(p, b, sizeof b); q = strrchr(b, ')'); u64 mf = 0; if (q) sscanf(q + 2, "%*c %*d %*d %*d %*d %*d %*u %*u %*u %llu", &mf); fprintf(f, " | major faults %llu\n", mf); }
        t0 = t; if (it % 10 == 0) { snprintf(p, sizeof p, "cat /proc/%d/maps | grep -E 'rwxp|r-xp' > %s/maps.%d", pid, v[3], it / 10); system(p); }
    }
    fclose(f); return 0; }
