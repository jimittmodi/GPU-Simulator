/*
 * libnvidia-ml.so.1 for gpusim: an NVML implementation backed by simulated GPUs.
 *
 * NVIDIA's real GPU Operator operands (k8s-device-plugin, gpu-feature-discovery,
 * nvidia-container-toolkit, k8s-mig-manager) talk to GPUs only through NVML.
 * The gpusim driver container ships this library in its driver root, so those
 * unmodified images find it exactly where they would find the real one.
 *
 * State comes from nvml.state, a tab-separated file the gpusim node agent
 * renders from hardware.json / mig.json / driver.json (see internal/hw/nvml.go).
 * MIG changes made through NVML (by the real mig-manager) are written back to
 * mig.json and nvml.state, so the rest of gpusim sees them.
 *
 * Functions not implemented here are generated stubs (stubs_gen.c) that return
 * NVML_ERROR_NOT_SUPPORTED and log their name once to stderr.
 *
 * Written in C, not Go: the clients are Go programs, and loading a second Go
 * runtime into a Go process through dlopen is not reliable.
 */
#define _GNU_SOURCE
#include <ctype.h>
#include <dlfcn.h>
#include <errno.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "nvml.h"

#define MAXGPU 16
#define MAXPROF 16
#define MAXGI 8
#define MEM_SLICES 8
#define COMPUTE_SLICES 7

/* ------------------------------------------------------------------------- */
/* model                                                                      */

typedef struct {
    char name[48];         /* 1g.10gb */
    unsigned enumId;       /* NVML_GPU_INSTANCE_PROFILE_* */
    unsigned id;           /* nvidia-smi profile id (19, 20, 15, 14, 9, 5, 0) */
    unsigned compute;      /* compute slices of 7 */
    unsigned memSlices;    /* memory slices of 8 */
    unsigned max;          /* instances per GPU */
    unsigned long long memMiB;
    unsigned sms, ce, dec, media;
} prof_t;

struct nvmlDevice_st;
struct nvmlGpuInstance_st;

struct nvmlComputeInstance_st {
    struct nvmlGpuInstance_st *gi;
    unsigned id;
    int used;
};

struct nvmlGpuInstance_st {
    struct nvmlDevice_st *dev;   /* parent physical GPU */
    int used;
    unsigned id;
    unsigned start;              /* memory-slice placement */
    prof_t *prof;
    char uuid[NVML_DEVICE_UUID_V2_BUFFER_SIZE];
    struct nvmlComputeInstance_st ci;
    struct nvmlDevice_st *migdev;
};

struct nvmlDevice_st {
    int isMig;
    unsigned index, minor;
    char uuid[NVML_DEVICE_UUID_V2_BUFFER_SIZE];
    char serial[32], busId[32], vbios[32];
    int migEnabled, migPending;
    unsigned memUsedMiB, util, temp, powerW;
    struct nvmlGpuInstance_st gis[MAXGI];
    struct nvmlDevice_st *parent;  /* MIG device -> physical GPU */
    struct nvmlGpuInstance_st *gi; /* MIG device -> its GPU instance */
};

struct nvmlEventSet_st {
    long lastSeq;
    unsigned long long mask[MAXGPU];
};

static struct {
    int loaded;
    char dir[512];
    char driver[64];
    unsigned cuda;               /* 13020 */
    char migConfig[64];
    /* model */
    char key[16], name[96], family[16];
    unsigned long long memMiB;
    unsigned sms, ccMajor, ccMinor, tdpW, idleW, maxSM, memClock, nvlinks;
    unsigned pciDeviceId;
    prof_t prof[MAXPROF];
    int nprof;
    struct nvmlDevice_st gpu[MAXGPU];
    struct nvmlDevice_st mig[MAXGPU][MAXGI];
    int ngpu;
} S;

static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
static int refcount;

static void dbg(const char *fmt, ...) {
    static int on = -1;
    if (on < 0) on = getenv("GPUSIM_NVML_DEBUG") != NULL;
    if (!on) return;
    va_list ap;
    va_start(ap, fmt);
    fprintf(stderr, "gpusim-nvml: ");
    vfprintf(stderr, fmt, ap);
    fprintf(stderr, "\n");
    va_end(ap);
}

/* Called by generated stubs. */
void gpusim_nvml_unimplemented(const char *fn) {
    static char seen[64][64];
    static int nseen;
    pthread_mutex_lock(&mu);
    for (int i = 0; i < nseen; i++)
        if (strcmp(seen[i], fn) == 0) { pthread_mutex_unlock(&mu); return; }
    if (nseen < 64) snprintf(seen[nseen++], sizeof seen[0], "%s", fn);
    pthread_mutex_unlock(&mu);
    if (getenv("GPUSIM_NVML_QUIET") == NULL)
        fprintf(stderr, "gpusim-nvml: %s is not simulated (NVML_ERROR_NOT_SUPPORTED)\n", fn);
}

/* ------------------------------------------------------------------------- */
/* state file                                                                 */

static int exists(const char *p) { return access(p, R_OK) == 0; }

/* The library lives at <root>/usr/lib/<triple>/libnvidia-ml.so.1 inside the
 * driver root; the agent's state is at <root>/run/nvidia/gpusim. */
static int find_dir(char *out, size_t n) {
    const char *env = getenv("GPUSIM_DIR");
    char p[600];
    if (env && *env) {
        snprintf(p, sizeof p, "%s/nvml.state", env);
        if (exists(p)) { snprintf(out, n, "%s", env); return 0; }
    }
    Dl_info info;
    if (dladdr((void *)find_dir, &info) && info.dli_fname) {
        char root[512];
        snprintf(root, sizeof root, "%s", info.dli_fname);
        char *u = strstr(root, "/usr/lib");
        if (!u) u = strstr(root, "/lib");
        if (u) {
            *u = 0;
            snprintf(p, sizeof p, "%s/run/nvidia/gpusim/nvml.state", root);
            if (exists(p)) { snprintf(out, n, "%s/run/nvidia/gpusim", root); return 0; }
        }
    }
    const char *cands[] = {"/run/gpusim", "/run/nvidia/gpusim", "/host/run/nvidia/gpusim",
                           "/driver-root/run/nvidia/gpusim", "/run/nvidia/driver/run/nvidia/gpusim", NULL};
    for (int i = 0; cands[i]; i++) {
        snprintf(p, sizeof p, "%s/nvml.state", cands[i]);
        if (exists(p)) { snprintf(out, n, "%s", cands[i]); return 0; }
    }
    return -1;
}

static int split(char *line, char **f, int max) {
    int n = 0;
    char *save = NULL;
    for (char *t = strtok_r(line, "\t\n", &save); t && n < max; t = strtok_r(NULL, "\t\n", &save)) f[n++] = t;
    return n;
}

static prof_t *prof_by_name(const char *name) {
    for (int i = 0; i < S.nprof; i++)
        if (strcmp(S.prof[i].name, name) == 0) return &S.prof[i];
    return NULL;
}

static prof_t *prof_by_enum(unsigned e) {
    for (int i = 0; i < S.nprof; i++)
        if (S.prof[i].enumId == e) return &S.prof[i];
    return NULL;
}

static prof_t *prof_by_id(unsigned id) {
    for (int i = 0; i < S.nprof; i++)
        if (S.prof[i].id == id) return &S.prof[i];
    return NULL;
}

static void link_mig(struct nvmlDevice_st *g) {
    for (int k = 0; k < MAXGI; k++) {
        struct nvmlGpuInstance_st *gi = &g->gis[k];
        struct nvmlDevice_st *m = &S.mig[g->index][k];
        memset(m, 0, sizeof *m);
        gi->dev = g;
        gi->ci.gi = gi;
        gi->migdev = m;
        m->isMig = 1;
        m->parent = g;
        m->gi = gi;
        m->index = g->index;
        m->minor = g->minor;
        snprintf(m->uuid, sizeof m->uuid, "%s", gi->uuid);
        snprintf(m->busId, sizeof m->busId, "%s", g->busId);
        snprintf(m->serial, sizeof m->serial, "%s", g->serial);
    }
}

static nvmlReturn_t load_state(void) {
    char path[600];
    if (find_dir(S.dir, sizeof S.dir) != 0) {
        dbg("nvml.state not found");
        return NVML_ERROR_DRIVER_NOT_LOADED;
    }
    snprintf(path, sizeof path, "%s/nvml.state", S.dir);
    FILE *fp = fopen(path, "r");
    if (!fp) return NVML_ERROR_DRIVER_NOT_LOADED;

    memset(&S.gpu, 0, sizeof S.gpu);
    S.ngpu = 0;
    S.nprof = 0;
    S.driver[0] = 0;
    S.migConfig[0] = 0;
    char line[1024];
    char *f[24];
    while (fgets(line, sizeof line, fp)) {
        int n = split(line, f, 24);
        if (n == 0) continue;
        if (!strcmp(f[0], "driver") && n >= 3) {
            snprintf(S.driver, sizeof S.driver, "%s", f[1]);
            S.cuda = (unsigned)strtoul(f[2], NULL, 10);
        } else if (!strcmp(f[0], "migconfig") && n >= 2) {
            snprintf(S.migConfig, sizeof S.migConfig, "%s", f[1]);
        } else if (!strcmp(f[0], "model") && n >= 15) {
            snprintf(S.key, sizeof S.key, "%s", f[1]);
            snprintf(S.name, sizeof S.name, "%s", f[2]);
            snprintf(S.family, sizeof S.family, "%s", f[3]);
            S.memMiB = strtoull(f[4], NULL, 10);
            S.sms = atoi(f[5]); S.ccMajor = atoi(f[6]); S.ccMinor = atoi(f[7]);
            S.tdpW = atoi(f[8]); S.idleW = atoi(f[9]); S.maxSM = atoi(f[10]); S.memClock = atoi(f[11]);
            S.pciDeviceId = (unsigned)strtoul(f[12], NULL, 0);
            S.nvlinks = atoi(f[13]);
        } else if (!strcmp(f[0], "profile") && n >= 12 && S.nprof < MAXPROF) {
            prof_t *p = &S.prof[S.nprof++];
            snprintf(p->name, sizeof p->name, "%s", f[1]);
            p->enumId = atoi(f[2]); p->id = atoi(f[3]); p->compute = atoi(f[4]); p->memSlices = atoi(f[5]);
            p->max = atoi(f[6]); p->memMiB = strtoull(f[7], NULL, 10); p->sms = atoi(f[8]);
            p->ce = atoi(f[9]); p->dec = atoi(f[10]); p->media = atoi(f[11]);
        } else if (!strcmp(f[0], "gpu") && n >= 12 && S.ngpu < MAXGPU) {
            struct nvmlDevice_st *g = &S.gpu[S.ngpu++];
            g->index = atoi(f[1]);
            snprintf(g->uuid, sizeof g->uuid, "%s", f[2]);
            snprintf(g->serial, sizeof g->serial, "%s", f[3]);
            snprintf(g->busId, sizeof g->busId, "%s", f[4]);
            g->minor = atoi(f[5]);
            snprintf(g->vbios, sizeof g->vbios, "%s", f[6]);
            g->migEnabled = g->migPending = atoi(f[7]);
            g->memUsedMiB = atoi(f[8]); g->util = atoi(f[9]); g->temp = atoi(f[10]); g->powerW = atoi(f[11]);
        } else if (!strcmp(f[0], "mig") && n >= 7) {
            unsigned gidx = atoi(f[1]);
            for (int i = 0; i < S.ngpu; i++) {
                struct nvmlDevice_st *g = &S.gpu[i];
                if (g->index != gidx) continue;
                prof_t *p = prof_by_name(f[5]);
                if (!p) break;
                for (int k = 0; k < MAXGI; k++) {
                    struct nvmlGpuInstance_st *gi = &g->gis[k];
                    if (gi->used) continue;
                    gi->used = 1;
                    gi->id = atoi(f[2]);
                    gi->ci.id = atoi(f[3]);
                    gi->ci.used = 1;
                    gi->start = atoi(f[4]);
                    gi->prof = p;
                    snprintf(gi->uuid, sizeof gi->uuid, "%s", f[6]);
                    break;
                }
            }
        }
    }
    fclose(fp);
    for (int i = 0; i < S.ngpu; i++) link_mig(&S.gpu[i]);
    if (S.driver[0] == 0) {
        dbg("driver not loaded (no driver line in %s)", path);
        return NVML_ERROR_DRIVER_NOT_LOADED;
    }
    S.loaded = 1;
    dbg("loaded %d x %s from %s (driver %s)", S.ngpu, S.name, S.dir, S.driver);
    return NVML_SUCCESS;
}

/* --- write-back of MIG changes ------------------------------------------- */

/* SHA-1, for MIG UUIDs identical to gpusim's Go code (hw.MigUUID). */
typedef struct { uint32_t h[5]; uint64_t len; unsigned char buf[64]; size_t n; } sha1_t;
#define ROL(x, c) (((x) << (c)) | ((x) >> (32 - (c))))
static void sha1_block(sha1_t *s, const unsigned char *p) {
    uint32_t w[80], a = s->h[0], b = s->h[1], c = s->h[2], d = s->h[3], e = s->h[4];
    for (int i = 0; i < 16; i++) w[i] = (uint32_t)p[4 * i] << 24 | (uint32_t)p[4 * i + 1] << 16 | (uint32_t)p[4 * i + 2] << 8 | p[4 * i + 3];
    for (int i = 16; i < 80; i++) w[i] = ROL(w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16], 1);
    for (int i = 0; i < 80; i++) {
        uint32_t f, k;
        if (i < 20) { f = (b & c) | (~b & d); k = 0x5A827999; }
        else if (i < 40) { f = b ^ c ^ d; k = 0x6ED9EBA1; }
        else if (i < 60) { f = (b & c) | (b & d) | (c & d); k = 0x8F1BBCDC; }
        else { f = b ^ c ^ d; k = 0xCA62C1D6; }
        uint32_t t = ROL(a, 5) + f + e + k + w[i];
        e = d; d = c; c = ROL(b, 30); b = a; a = t;
    }
    s->h[0] += a; s->h[1] += b; s->h[2] += c; s->h[3] += d; s->h[4] += e;
}
static void sha1(const char *msg, unsigned char out[20]) {
    sha1_t s = {{0x67452301, 0xEFCDAB89, 0x98BADCFE, 0x10325476, 0xC3D2E1F0}, 0, {0}, 0};
    size_t len = strlen(msg);
    const unsigned char *p = (const unsigned char *)msg;
    s.len = (uint64_t)len * 8;
    while (len >= 64) { sha1_block(&s, p); p += 64; len -= 64; }
    unsigned char last[128] = {0};
    memcpy(last, p, len);
    last[len] = 0x80;
    size_t tot = len + 1 + 8 <= 64 ? 64 : 128;
    for (int i = 0; i < 8; i++) last[tot - 1 - i] = (unsigned char)(s.len >> (8 * i));
    sha1_block(&s, last);
    if (tot == 128) sha1_block(&s, last + 64);
    for (int i = 0; i < 5; i++) for (int j = 0; j < 4; j++) out[4 * i + j] = (unsigned char)(s.h[i] >> (24 - 8 * j));
}

static void mig_uuid(const char *gpuUUID, unsigned gi, char *out, size_t n) {
    char msg[256];
    unsigned char h[20];
    snprintf(msg, sizeof msg, "%s/gi/%u", gpuUUID, gi);
    sha1(msg, h);
    snprintf(out, n, "MIG-%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x",
             h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7], h[8], h[9], h[10], h[11], h[12], h[13], h[14], h[15]);
}

/* Persist MIG state: mig.json for gpusim (controller, nvidia-smi, fake
 * operands) and nvml.state for other NVML clients. Caller holds mu. */
static void persist(void) {
    char path[640], tmp[660];
    snprintf(path, sizeof path, "%s/mig.json", S.dir);
    snprintf(tmp, sizeof tmp, "%s.nvml.tmp", path);
    FILE *fp = fopen(tmp, "w");
    if (!fp) { dbg("cannot write %s: %s", tmp, strerror(errno)); return; }
    fprintf(fp, "{\n  \"config\": \"%s\",\n  \"source\": \"nvml\",\n  \"gpus\": {", S.migConfig);
    for (int i = 0; i < S.ngpu; i++) {
        struct nvmlDevice_st *g = &S.gpu[i];
        fprintf(fp, "%s\n    \"%u\": {\"enabled\": %s, \"instances\": [", i ? "," : "", g->index, g->migEnabled ? "true" : "false");
        int first = 1;
        for (int k = 0; k < MAXGI; k++) {
            struct nvmlGpuInstance_st *gi = &g->gis[k];
            if (!gi->used || !gi->ci.used) continue;
            fprintf(fp, "%s{\"uuid\": \"%s\", \"profile\": \"%s\", \"gi\": %u, \"ci\": %u, \"start\": %u}",
                    first ? "" : ", ", gi->uuid, gi->prof->name, gi->id, gi->ci.id, gi->start);
            first = 0;
        }
        fprintf(fp, "]}");
    }
    fprintf(fp, "\n  }\n}\n");
    fclose(fp);
    if (rename(tmp, path) != 0) dbg("rename %s: %s", path, strerror(errno));

    /* rewrite the gpu/mig lines of nvml.state */
    char spath[640], stmp[660], line[1024];
    snprintf(spath, sizeof spath, "%s/nvml.state", S.dir);
    snprintf(stmp, sizeof stmp, "%s.nvml.tmp", spath);
    FILE *in = fopen(spath, "r"), *out = fopen(stmp, "w");
    if (!in || !out) { if (in) fclose(in); if (out) fclose(out); return; }
    while (fgets(line, sizeof line, in)) {
        if (!strncmp(line, "gpu\t", 4) || !strncmp(line, "mig\t", 4)) continue;
        fputs(line, out);
    }
    fclose(in);
    for (int i = 0; i < S.ngpu; i++) {
        struct nvmlDevice_st *g = &S.gpu[i];
        fprintf(out, "gpu\t%u\t%s\t%s\t%s\t%u\t%s\t%d\t%u\t%u\t%u\t%u\n", g->index, g->uuid, g->serial, g->busId,
                g->minor, g->vbios, g->migEnabled, g->memUsedMiB, g->util, g->temp, g->powerW);
    }
    for (int i = 0; i < S.ngpu; i++)
        for (int k = 0; k < MAXGI; k++) {
            struct nvmlGpuInstance_st *gi = &S.gpu[i].gis[k];
            if (gi->used && gi->ci.used)
                fprintf(out, "mig\t%u\t%u\t%u\t%u\t%s\t%s\n", S.gpu[i].index, gi->id, gi->ci.id, gi->start, gi->prof->name, gi->uuid);
        }
    fclose(out);
    rename(stmp, spath);
}

/* ------------------------------------------------------------------------- */
/* helpers                                                                    */

#define CHECK_INIT() do { if (!S.loaded) return NVML_ERROR_UNINITIALIZED; } while (0)
#define CHECK_DEV(d) do { CHECK_INIT(); if (!(d)) return NVML_ERROR_INVALID_ARGUMENT; } while (0)
#define CHECK_PHYS(d) do { CHECK_DEV(d); if ((d)->isMig) return NVML_ERROR_INVALID_ARGUMENT; } while (0)

static nvmlReturn_t copy_str(char *dst, unsigned len, const char *src) {
    if (!dst) return NVML_ERROR_INVALID_ARGUMENT;
    if (strlen(src) + 1 > len) return NVML_ERROR_INSUFFICIENT_SIZE;
    memcpy(dst, src, strlen(src) + 1);
    return NVML_SUCCESS;
}

static struct nvmlDevice_st *phys(nvmlDevice_t d) { return d->isMig ? d->parent : d; }

static unsigned long long dev_mem_mib(nvmlDevice_t d) { return d->isMig ? d->gi->prof->memMiB : S.memMiB; }

static unsigned bus_of(const char *busId) {
    /* 00000000:18:00.0 */
    const char *c = strchr(busId, ':');
    return c ? (unsigned)strtoul(c + 1, NULL, 16) : 0;
}

/* ------------------------------------------------------------------------- */
/* init / system                                                              */

nvmlReturn_t DECLDIR nvmlInitWithFlags(unsigned int flags) {
    (void)flags;
    pthread_mutex_lock(&mu);
    nvmlReturn_t r = NVML_SUCCESS;
    if (refcount == 0 || !S.loaded) {
        S.loaded = 0;
        r = load_state();
    }
    if (r == NVML_SUCCESS) refcount++;
    pthread_mutex_unlock(&mu);
    return r;
}
nvmlReturn_t DECLDIR nvmlInit_v2(void) { return nvmlInitWithFlags(0); }
nvmlReturn_t DECLDIR nvmlInit(void) { return nvmlInitWithFlags(0); }

nvmlReturn_t DECLDIR nvmlShutdown(void) {
    pthread_mutex_lock(&mu);
    if (refcount == 0) { pthread_mutex_unlock(&mu); return NVML_ERROR_UNINITIALIZED; }
    if (--refcount == 0) S.loaded = 0;
    pthread_mutex_unlock(&mu);
    return NVML_SUCCESS;
}

const DECLDIR char *nvmlErrorString(nvmlReturn_t r) {
    switch (r) {
    case NVML_SUCCESS: return "Success";
    case NVML_ERROR_UNINITIALIZED: return "Uninitialized";
    case NVML_ERROR_INVALID_ARGUMENT: return "Invalid Argument";
    case NVML_ERROR_NOT_SUPPORTED: return "Not Supported";
    case NVML_ERROR_NO_PERMISSION: return "Insufficient Permissions";
    case NVML_ERROR_ALREADY_INITIALIZED: return "Already Initialized";
    case NVML_ERROR_NOT_FOUND: return "Not Found";
    case NVML_ERROR_INSUFFICIENT_SIZE: return "Insufficient Size";
    case NVML_ERROR_INSUFFICIENT_POWER: return "Insufficient External Power";
    case NVML_ERROR_DRIVER_NOT_LOADED: return "Driver Not Loaded";
    case NVML_ERROR_TIMEOUT: return "Timeout";
    case NVML_ERROR_IRQ_ISSUE: return "Interrupt Request Issue";
    case NVML_ERROR_LIBRARY_NOT_FOUND: return "NVML Shared Library Not Found";
    case NVML_ERROR_FUNCTION_NOT_FOUND: return "Function Not Found";
    case NVML_ERROR_CORRUPTED_INFOROM: return "Corrupted infoROM";
    case NVML_ERROR_GPU_IS_LOST: return "GPU is lost";
    case NVML_ERROR_RESET_REQUIRED: return "GPU requires restart";
    case NVML_ERROR_OPERATING_SYSTEM: return "The operating system has blocked the request.";
    case NVML_ERROR_LIB_RM_VERSION_MISMATCH: return "RM has detected an NVML/RM version mismatch.";
    case NVML_ERROR_IN_USE: return "In use by another client";
    case NVML_ERROR_MEMORY: return "Insufficient Memory";
    case NVML_ERROR_NO_DATA: return "No data";
    case NVML_ERROR_INSUFFICIENT_RESOURCES: return "Ran out of critical resources, other than memory";
    default: return "Unknown Error";
    }
}

nvmlReturn_t DECLDIR nvmlSystemGetDriverVersion(char *version, unsigned int length) {
    CHECK_INIT();
    return copy_str(version, length, S.driver);
}

nvmlReturn_t DECLDIR nvmlSystemGetNVMLVersion(char *version, unsigned int length) {
    CHECK_INIT();
    char v[80];
    unsigned maj = S.cuda / 1000;
    snprintf(v, sizeof v, "%u.%s", maj, S.driver);
    return copy_str(version, length, v);
}

nvmlReturn_t DECLDIR nvmlSystemGetCudaDriverVersion(int *v) {
    if (!v) return NVML_ERROR_INVALID_ARGUMENT;
    *v = (int)S.cuda;
    return NVML_SUCCESS;
}
nvmlReturn_t DECLDIR nvmlSystemGetCudaDriverVersion_v2(int *v) { return nvmlSystemGetCudaDriverVersion(v); }

nvmlReturn_t DECLDIR nvmlSystemGetProcessName(unsigned int pid, char *name, unsigned int length) {
    (void)pid; (void)name; (void)length;
    return NVML_ERROR_NOT_FOUND;
}

/* ------------------------------------------------------------------------- */
/* enumeration                                                                */

nvmlReturn_t DECLDIR nvmlDeviceGetCount_v2(unsigned int *count) {
    CHECK_INIT();
    if (!count) return NVML_ERROR_INVALID_ARGUMENT;
    *count = S.ngpu;
    return NVML_SUCCESS;
}
nvmlReturn_t DECLDIR nvmlDeviceGetCount(unsigned int *count) { return nvmlDeviceGetCount_v2(count); }

nvmlReturn_t DECLDIR nvmlDeviceGetHandleByIndex_v2(unsigned int index, nvmlDevice_t *device) {
    CHECK_INIT();
    if (!device || index >= (unsigned)S.ngpu) return NVML_ERROR_INVALID_ARGUMENT;
    *device = &S.gpu[index];
    return NVML_SUCCESS;
}
nvmlReturn_t DECLDIR nvmlDeviceGetHandleByIndex(unsigned int index, nvmlDevice_t *device) {
    return nvmlDeviceGetHandleByIndex_v2(index, device);
}

nvmlReturn_t DECLDIR nvmlDeviceGetHandleByUUID(const char *uuid, nvmlDevice_t *device) {
    CHECK_INIT();
    if (!uuid || !device) return NVML_ERROR_INVALID_ARGUMENT;
    for (int i = 0; i < S.ngpu; i++) {
        if (!strcmp(S.gpu[i].uuid, uuid)) { *device = &S.gpu[i]; return NVML_SUCCESS; }
        for (int k = 0; k < MAXGI; k++)
            if (S.gpu[i].gis[k].used && !strcmp(S.gpu[i].gis[k].uuid, uuid)) { *device = S.gpu[i].gis[k].migdev; return NVML_SUCCESS; }
    }
    return NVML_ERROR_NOT_FOUND;
}

nvmlReturn_t DECLDIR nvmlDeviceGetHandleBySerial(const char *serial, nvmlDevice_t *device) {
    CHECK_INIT();
    if (!serial || !device) return NVML_ERROR_INVALID_ARGUMENT;
    for (int i = 0; i < S.ngpu; i++)
        if (!strcmp(S.gpu[i].serial, serial)) { *device = &S.gpu[i]; return NVML_SUCCESS; }
    return NVML_ERROR_NOT_FOUND;
}

static int bus_match(const char *a, const char *b) {
    /* compare ignoring case and the domain width: 0000:18:00.0 == 00000000:18:00.0 */
    const char *ca = strchr(a, ':'), *cb = strchr(b, ':');
    if (!ca || !cb) return 0;
    return strcasecmp(ca, cb) == 0 && strtoul(a, NULL, 16) == strtoul(b, NULL, 16);
}

nvmlReturn_t DECLDIR nvmlDeviceGetHandleByPciBusId_v2(const char *busId, nvmlDevice_t *device) {
    CHECK_INIT();
    if (!busId || !device) return NVML_ERROR_INVALID_ARGUMENT;
    for (int i = 0; i < S.ngpu; i++)
        if (bus_match(S.gpu[i].busId, busId)) { *device = &S.gpu[i]; return NVML_SUCCESS; }
    return NVML_ERROR_NOT_FOUND;
}
nvmlReturn_t DECLDIR nvmlDeviceGetHandleByPciBusId(const char *busId, nvmlDevice_t *device) {
    return nvmlDeviceGetHandleByPciBusId_v2(busId, device);
}

/* ------------------------------------------------------------------------- */
/* identity                                                                   */

nvmlReturn_t DECLDIR nvmlDeviceGetIndex(nvmlDevice_t d, unsigned int *index) {
    CHECK_DEV(d);
    if (!index) return NVML_ERROR_INVALID_ARGUMENT;
    *index = phys(d)->index;
    return NVML_SUCCESS;
}

nvmlReturn_t DECLDIR nvmlDeviceGetMinorNumber(nvmlDevice_t d, unsigned int *minor) {
    CHECK_DEV(d);
    if (!minor) return NVML_ERROR_INVALID_ARGUMENT;
    *minor = phys(d)->minor;
    return NVML_SUCCESS;
}

nvmlReturn_t DECLDIR nvmlDeviceGetUUID(nvmlDevice_t d, char *uuid, unsigned int length) {
    CHECK_DEV(d);
    return copy_str(uuid, length, d->uuid);
}

nvmlReturn_t DECLDIR nvmlDeviceGetName(nvmlDevice_t d, char *name, unsigned int length) {
    CHECK_DEV(d);
    if (d->isMig) {
        char n[160];
        snprintf(n, sizeof n, "%s MIG %s", S.name, d->gi->prof->name);
        return copy_str(name, length, n);
    }
    return copy_str(name, length, S.name);
}

nvmlReturn_t DECLDIR nvmlDeviceGetSerial(nvmlDevice_t d, char *serial, unsigned int length) {
    CHECK_DEV(d);
    return copy_str(serial, length, phys(d)->serial);
}

nvmlReturn_t DECLDIR nvmlDeviceGetBoardPartNumber(nvmlDevice_t d, char *pn, unsigned int length) {
    CHECK_DEV(d);
    return copy_str(pn, length, !strcmp(S.family, "blackwell") ? "692-2G525-0200-000" : "692-2G520-0200-000");
}

nvmlReturn_t DECLDIR nvmlDeviceGetVbiosVersion(nvmlDevice_t d, char *v, unsigned int length) {
    CHECK_DEV(d);
    return copy_str(v, length, phys(d)->vbios);
}

nvmlReturn_t DECLDIR nvmlDeviceGetInforomImageVersion(nvmlDevice_t d, char *v, unsigned int length) {
    CHECK_DEV(d);
    return copy_str(v, length, !strcmp(S.family, "blackwell") ? "G525.0200.00.05" : "G520.0200.00.05");
}

nvmlReturn_t DECLDIR nvmlDeviceGetBrand(nvmlDevice_t d, nvmlBrandType_t *type) {
    CHECK_DEV(d);
    if (!type) return NVML_ERROR_INVALID_ARGUMENT;
    *type = NVML_BRAND_NVIDIA;
    return NVML_SUCCESS;
}

nvmlReturn_t DECLDIR nvmlDeviceGetArchitecture(nvmlDevice_t d, nvmlDeviceArchitecture_t *arch) {
    CHECK_DEV(d);
    if (!arch) return NVML_ERROR_INVALID_ARGUMENT;
    *arch = !strcmp(S.family, "blackwell") ? NVML_DEVICE_ARCH_BLACKWELL : NVML_DEVICE_ARCH_HOPPER;
    return NVML_SUCCESS;
}

nvmlReturn_t DECLDIR nvmlDeviceGetCudaComputeCapability(nvmlDevice_t d, int *major, int *minor) {
    CHECK_DEV(d);
    if (!major || !minor) return NVML_ERROR_INVALID_ARGUMENT;
    *major = S.ccMajor;
    *minor = S.ccMinor;
    return NVML_SUCCESS;
}

static nvmlReturn_t fill_pci(nvmlDevice_t d, nvmlPciInfo_t *pci) {
    CHECK_DEV(d);
    if (!pci) return NVML_ERROR_INVALID_ARGUMENT;
    struct nvmlDevice_st *g = phys(d);
    memset(pci, 0, sizeof *pci);
    snprintf(pci->busId, sizeof pci->busId, "%s", g->busId);
    /* legacy form uses a 4-digit domain */
    const char *c = strchr(g->busId, ':');
    snprintf(pci->busIdLegacy, sizeof pci->busIdLegacy, "0000%s", c ? c : "");
    pci->domain = 0;
    pci->bus = bus_of(g->busId);
    pci->device = 0;
    pci->pciDeviceId = S.pciDeviceId;
    pci->pciSubSystemId = (S.pciDeviceId & 0xFFFF0000u) | 0x10DEu;
    return NVML_SUCCESS;
}
nvmlReturn_t DECLDIR nvmlDeviceGetPciInfo_v3(nvmlDevice_t d, nvmlPciInfo_t *pci) { return fill_pci(d, pci); }
nvmlReturn_t DECLDIR nvmlDeviceGetPciInfo_v2(nvmlDevice_t d, nvmlPciInfo_t *pci) { return fill_pci(d, pci); }
nvmlReturn_t DECLDIR nvmlDeviceGetPciInfo(nvmlDevice_t d, nvmlPciInfo_t *pci) { return fill_pci(d, pci); }

nvmlReturn_t DECLDIR nvmlDeviceGetMaxPcieLinkGeneration(nvmlDevice_t d, unsigned int *v) { CHECK_DEV(d); if (!v) return NVML_ERROR_INVALID_ARGUMENT; *v = !strcmp(S.family, "blackwell") ? 6 : 5; return NVML_SUCCESS; }
nvmlReturn_t DECLDIR nvmlDeviceGetGpuMaxPcieLinkGeneration(nvmlDevice_t d, unsigned int *v) { return nvmlDeviceGetMaxPcieLinkGeneration(d, v); }
nvmlReturn_t DECLDIR nvmlDeviceGetCurrPcieLinkGeneration(nvmlDevice_t d, unsigned int *v) { return nvmlDeviceGetMaxPcieLinkGeneration(d, v); }
nvmlReturn_t DECLDIR nvmlDeviceGetMaxPcieLinkWidth(nvmlDevice_t d, unsigned int *v) { CHECK_DEV(d); if (!v) return NVML_ERROR_INVALID_ARGUMENT; *v = 16; return NVML_SUCCESS; }
nvmlReturn_t DECLDIR nvmlDeviceGetCurrPcieLinkWidth(nvmlDevice_t d, unsigned int *v) { return nvmlDeviceGetMaxPcieLinkWidth(d, v); }

/* ------------------------------------------------------------------------- */
/* memory, utilisation, power, clocks                                         */

nvmlReturn_t DECLDIR nvmlDeviceGetMemoryInfo(nvmlDevice_t d, nvmlMemory_t *m) {
    CHECK_DEV(d);
    if (!m) return NVML_ERROR_INVALID_ARGUMENT;
    unsigned long long total = dev_mem_mib(d) << 20;
    unsigned long long used = d->isMig ? 0 : (unsigned long long)d->memUsedMiB << 20;
    if (used > total) used = total;
    m->total = total;
    m->used = used;
    m->free = total - used;
    return NVML_SUCCESS;
}

nvmlReturn_t DECLDIR nvmlDeviceGetMemoryInfo_v2(nvmlDevice_t d, nvmlMemory_v2_t *m) {
    CHECK_DEV(d);
    if (!m) return NVML_ERROR_INVALID_ARGUMENT;
    nvmlMemory_t v1;
    nvmlDeviceGetMemoryInfo(d, &v1);
    m->total = v1.total;
    m->reserved = 0;
    m->used = v1.used;
    m->free = v1.free;
    return NVML_SUCCESS;
}

nvmlReturn_t DECLDIR nvmlDeviceGetBAR1MemoryInfo(nvmlDevice_t d, nvmlBAR1Memory_t *b) {
    CHECK_DEV(d);
    if (!b) return NVML_ERROR_INVALID_ARGUMENT;
    b->bar1Total = 131072ULL << 20;
    b->bar1Used = 2ULL << 20;
    b->bar1Free = b->bar1Total - b->bar1Used;
    return NVML_SUCCESS;
}

nvmlReturn_t DECLDIR nvmlDeviceGetUtilizationRates(nvmlDevice_t d, nvmlUtilization_t *u) {
    CHECK_DEV(d);
    if (!u) return NVML_ERROR_INVALID_ARGUMENT;
    if (d->isMig) return NVML_ERROR_NOT_SUPPORTED;
    u->gpu = d->util;
    u->memory = d->util / 2;
    return NVML_SUCCESS;
}

nvmlReturn_t DECLDIR nvmlDeviceGetTemperature(nvmlDevice_t d, nvmlTemperatureSensors_t s, unsigned int *t) {
    CHECK_DEV(d);
    if (!t || s != NVML_TEMPERATURE_GPU) return NVML_ERROR_INVALID_ARGUMENT;
    *t = phys(d)->temp ? phys(d)->temp : 32;
    return NVML_SUCCESS;
}

nvmlReturn_t DECLDIR nvmlDeviceGetPowerUsage(nvmlDevice_t d, unsigned int *mw) {
    CHECK_DEV(d);
    if (!mw) return NVML_ERROR_INVALID_ARGUMENT;
    if (d->isMig) return NVML_ERROR_NOT_SUPPORTED;
    *mw = (d->powerW ? d->powerW : S.idleW) * 1000;
    return NVML_SUCCESS;
}

nvmlReturn_t DECLDIR nvmlDeviceGetEnforcedPowerLimit(nvmlDevice_t d, unsigned int *mw) {
    CHECK_DEV(d);
    if (!mw) return NVML_ERROR_INVALID_ARGUMENT;
    *mw = S.tdpW * 1000;
    return NVML_SUCCESS;
}
nvmlReturn_t DECLDIR nvmlDeviceGetPowerManagementLimit(nvmlDevice_t d, unsigned int *mw) { return nvmlDeviceGetEnforcedPowerLimit(d, mw); }
nvmlReturn_t DECLDIR nvmlDeviceGetPowerManagementDefaultLimit(nvmlDevice_t d, unsigned int *mw) { return nvmlDeviceGetEnforcedPowerLimit(d, mw); }

static unsigned clock_of(nvmlClockType_t t, int max) {
    switch (t) {
    case NVML_CLOCK_GRAPHICS:
    case NVML_CLOCK_SM: return max ? S.maxSM : 1755;
    case NVML_CLOCK_MEM: return S.memClock;
    case NVML_CLOCK_VIDEO: return max ? 1755 : 1620;
    default: return 0;
    }
}
nvmlReturn_t DECLDIR nvmlDeviceGetClockInfo(nvmlDevice_t d, nvmlClockType_t t, unsigned int *c) { CHECK_DEV(d); if (!c) return NVML_ERROR_INVALID_ARGUMENT; *c = clock_of(t, 0); return NVML_SUCCESS; }
nvmlReturn_t DECLDIR nvmlDeviceGetMaxClockInfo(nvmlDevice_t d, nvmlClockType_t t, unsigned int *c) { CHECK_DEV(d); if (!c) return NVML_ERROR_INVALID_ARGUMENT; *c = clock_of(t, 1); return NVML_SUCCESS; }
nvmlReturn_t DECLDIR nvmlDeviceGetApplicationsClock(nvmlDevice_t d, nvmlClockType_t t, unsigned int *c) { return nvmlDeviceGetClockInfo(d, t, c); }
nvmlReturn_t DECLDIR nvmlDeviceGetDefaultApplicationsClock(nvmlDevice_t d, nvmlClockType_t t, unsigned int *c) { return nvmlDeviceGetClockInfo(d, t, c); }

nvmlReturn_t DECLDIR nvmlDeviceGetPerformanceState(nvmlDevice_t d, nvmlPstates_t *p) { CHECK_DEV(d); if (!p) return NVML_ERROR_INVALID_ARGUMENT; *p = NVML_PSTATE_0; return NVML_SUCCESS; }
nvmlReturn_t DECLDIR nvmlDeviceGetPersistenceMode(nvmlDevice_t d, nvmlEnableState_t *m) { CHECK_DEV(d); if (!m) return NVML_ERROR_INVALID_ARGUMENT; *m = NVML_FEATURE_ENABLED; return NVML_SUCCESS; }
nvmlReturn_t DECLDIR nvmlDeviceGetComputeMode(nvmlDevice_t d, nvmlComputeMode_t *m) { CHECK_DEV(d); if (!m) return NVML_ERROR_INVALID_ARGUMENT; *m = NVML_COMPUTEMODE_DEFAULT; return NVML_SUCCESS; }
nvmlReturn_t DECLDIR nvmlDeviceGetDisplayMode(nvmlDevice_t d, nvmlEnableState_t *m) { CHECK_DEV(d); if (!m) return NVML_ERROR_INVALID_ARGUMENT; *m = NVML_FEATURE_DISABLED; return NVML_SUCCESS; }
nvmlReturn_t DECLDIR nvmlDeviceGetDisplayActive(nvmlDevice_t d, nvmlEnableState_t *m) { return nvmlDeviceGetDisplayMode(d, m); }
nvmlReturn_t DECLDIR nvmlDeviceGetEccMode(nvmlDevice_t d, nvmlEnableState_t *cur, nvmlEnableState_t *pend) {
    CHECK_DEV(d);
    if (!cur || !pend) return NVML_ERROR_INVALID_ARGUMENT;
    *cur = *pend = NVML_FEATURE_ENABLED;
    return NVML_SUCCESS;
}
nvmlReturn_t DECLDIR nvmlDeviceGetTotalEccErrors(nvmlDevice_t d, nvmlMemoryErrorType_t t, nvmlEccCounterType_t c, unsigned long long *n) {
    (void)t; (void)c;
    CHECK_DEV(d);
    if (!n) return NVML_ERROR_INVALID_ARGUMENT;
    *n = 0;
    return NVML_SUCCESS;
}
nvmlReturn_t DECLDIR nvmlDeviceGetNumGpuCores(nvmlDevice_t d, unsigned int *n) {
    CHECK_DEV(d);
    if (!n) return NVML_ERROR_INVALID_ARGUMENT;
    *n = (d->isMig ? d->gi->prof->sms : S.sms) * 128;
    return NVML_SUCCESS;
}
nvmlReturn_t DECLDIR nvmlDeviceGetMultiGpuBoard(nvmlDevice_t d, unsigned int *m) { CHECK_DEV(d); if (!m) return NVML_ERROR_INVALID_ARGUMENT; *m = 0; return NVML_SUCCESS; }
nvmlReturn_t DECLDIR nvmlDeviceGetBoardId(nvmlDevice_t d, unsigned int *id) { CHECK_DEV(d); if (!id) return NVML_ERROR_INVALID_ARGUMENT; *id = bus_of(phys(d)->busId) << 8; return NVML_SUCCESS; }
nvmlReturn_t DECLDIR nvmlDeviceGetCurrentClocksEventReasons(nvmlDevice_t d, unsigned long long *r) { CHECK_DEV(d); if (!r) return NVML_ERROR_INVALID_ARGUMENT; *r = 0; return NVML_SUCCESS; }
nvmlReturn_t DECLDIR nvmlDeviceGetCurrentClocksThrottleReasons(nvmlDevice_t d, unsigned long long *r) { return nvmlDeviceGetCurrentClocksEventReasons(d, r); }

static nvmlReturn_t no_procs(nvmlDevice_t d, unsigned int *count) {
    CHECK_DEV(d);
    if (!count) return NVML_ERROR_INVALID_ARGUMENT;
    *count = 0;
    return NVML_SUCCESS;
}
nvmlReturn_t DECLDIR nvmlDeviceGetComputeRunningProcesses_v3(nvmlDevice_t d, unsigned int *c, nvmlProcessInfo_t *i) { (void)i; return no_procs(d, c); }
nvmlReturn_t DECLDIR nvmlDeviceGetComputeRunningProcesses_v2(nvmlDevice_t d, unsigned int *c, nvmlProcessInfo_v2_t *i) { (void)i; return no_procs(d, c); }
nvmlReturn_t DECLDIR nvmlDeviceGetComputeRunningProcesses(nvmlDevice_t d, unsigned int *c, nvmlProcessInfo_v1_t *i) { (void)i; return no_procs(d, c); }
nvmlReturn_t DECLDIR nvmlDeviceGetGraphicsRunningProcesses_v3(nvmlDevice_t d, unsigned int *c, nvmlProcessInfo_t *i) { (void)i; return no_procs(d, c); }
nvmlReturn_t DECLDIR nvmlDeviceGetGraphicsRunningProcesses_v2(nvmlDevice_t d, unsigned int *c, nvmlProcessInfo_v2_t *i) { (void)i; return no_procs(d, c); }
nvmlReturn_t DECLDIR nvmlDeviceGetGraphicsRunningProcesses(nvmlDevice_t d, unsigned int *c, nvmlProcessInfo_v1_t *i) { (void)i; return no_procs(d, c); }
nvmlReturn_t DECLDIR nvmlDeviceGetMPSComputeRunningProcesses_v3(nvmlDevice_t d, unsigned int *c, nvmlProcessInfo_t *i) { (void)i; return no_procs(d, c); }
nvmlReturn_t DECLDIR nvmlDeviceGetMPSComputeRunningProcesses_v2(nvmlDevice_t d, unsigned int *c, nvmlProcessInfo_v2_t *i) { (void)i; return no_procs(d, c); }
nvmlReturn_t DECLDIR nvmlDeviceGetMPSComputeRunningProcesses(nvmlDevice_t d, unsigned int *c, nvmlProcessInfo_v1_t *i) { (void)i; return no_procs(d, c); }

/* ------------------------------------------------------------------------- */
/* topology: HGX baseboard, GPUs 0-3 on NUMA node 0 and 4-7 on node 1,        */
/* all connected through NVSwitch                                             */

nvmlReturn_t DECLDIR nvmlDeviceGetTopologyCommonAncestor(nvmlDevice_t a, nvmlDevice_t b, nvmlGpuTopologyLevel_t *lvl) {
    CHECK_DEV(a);
    if (!b || !lvl) return NVML_ERROR_INVALID_ARGUMENT;
    unsigned ia = phys(a)->index, ib = phys(b)->index;
    if (ia == ib) *lvl = NVML_TOPOLOGY_INTERNAL;
    else *lvl = (ia / 4 == ib / 4) ? NVML_TOPOLOGY_NODE : NVML_TOPOLOGY_SYSTEM;
    return NVML_SUCCESS;
}

nvmlReturn_t DECLDIR nvmlDeviceGetP2PStatus(nvmlDevice_t a, nvmlDevice_t b, nvmlGpuP2PCapsIndex_t idx, nvmlGpuP2PStatus_t *st) {
    (void)idx;
    CHECK_DEV(a);
    if (!b || !st) return NVML_ERROR_INVALID_ARGUMENT;
    *st = NVML_P2P_STATUS_OK;
    return NVML_SUCCESS;
}

nvmlReturn_t DECLDIR nvmlDeviceGetNumaNodeId(nvmlDevice_t d, unsigned int *node) {
    CHECK_DEV(d);
    if (!node) return NVML_ERROR_INVALID_ARGUMENT;
    *node = phys(d)->index / 4;
    return NVML_SUCCESS;
}

/* ------------------------------------------------------------------------- */
/* events: XIDs can be injected by appending "<seq>\t<gpuIndex>\t<xid>" lines */
/* to <state dir>/events                                                      */

static long read_events(long after, unsigned *gpu, unsigned long long *xid) {
    char p[640], line[128];
    snprintf(p, sizeof p, "%s/events", S.dir);
    FILE *fp = fopen(p, "r");
    if (!fp) return -1;
    long found = -1, maxSeq = -1;
    while (fgets(line, sizeof line, fp)) {
        long seq;
        unsigned g;
        unsigned long long x;
        if (sscanf(line, "%ld %u %llu", &seq, &g, &x) != 3) continue;
        if (seq > maxSeq) maxSeq = seq;
        if (found < 0 && seq > after) { found = seq; *gpu = g; *xid = x; }
    }
    fclose(fp);
    return gpu && xid && after >= 0 ? found : maxSeq;
}

nvmlReturn_t DECLDIR nvmlEventSetCreate(nvmlEventSet_t *set) {
    CHECK_INIT();
    if (!set) return NVML_ERROR_INVALID_ARGUMENT;
    struct nvmlEventSet_st *s = calloc(1, sizeof *s);
    if (!s) return NVML_ERROR_MEMORY;
    unsigned g;
    unsigned long long x;
    s->lastSeq = read_events(-1, &g, &x);
    if (s->lastSeq < 0) s->lastSeq = 0;
    *set = s;
    return NVML_SUCCESS;
}

nvmlReturn_t DECLDIR nvmlEventSetFree(nvmlEventSet_t set) {
    free(set);
    return NVML_SUCCESS;
}

nvmlReturn_t DECLDIR nvmlDeviceGetSupportedEventTypes(nvmlDevice_t d, unsigned long long *types) {
    CHECK_DEV(d);
    if (!types) return NVML_ERROR_INVALID_ARGUMENT;
    *types = nvmlEventTypeXidCriticalError | nvmlEventTypeSingleBitEccError | nvmlEventTypeDoubleBitEccError;
    return NVML_SUCCESS;
}

nvmlReturn_t DECLDIR nvmlDeviceRegisterEvents(nvmlDevice_t d, unsigned long long types, nvmlEventSet_t set) {
    CHECK_DEV(d);
    if (!set) return NVML_ERROR_INVALID_ARGUMENT;
    unsigned i = phys(d)->index;
    if (i < MAXGPU) set->mask[i] |= types;
    return NVML_SUCCESS;
}

nvmlReturn_t DECLDIR nvmlEventSetWait_v2(nvmlEventSet_t set, nvmlEventData_t *data, unsigned int timeoutms) {
    CHECK_INIT();
    if (!set || !data) return NVML_ERROR_INVALID_ARGUMENT;
    unsigned waited = 0;
    for (;;) {
        unsigned g = 0;
        unsigned long long x = 0;
        long seq = read_events(set->lastSeq, &g, &x);
        if (seq > set->lastSeq) {
            set->lastSeq = seq;
            for (int i = 0; i < S.ngpu; i++) {
                if (S.gpu[i].index != g || !(set->mask[g] & nvmlEventTypeXidCriticalError)) continue;
                memset(data, 0, sizeof *data);
                data->device = &S.gpu[i];
                data->eventType = nvmlEventTypeXidCriticalError;
                data->eventData = x;
                data->gpuInstanceId = 0xFFFFFFFF;
                data->computeInstanceId = 0xFFFFFFFF;
                return NVML_SUCCESS;
            }
            continue;
        }
        if (waited >= timeoutms) return NVML_ERROR_TIMEOUT;
        unsigned step = timeoutms - waited < 500 ? timeoutms - waited : 500;
        struct timespec ts = {step / 1000, (long)(step % 1000) * 1000000L};
        nanosleep(&ts, NULL);
        waited += step;
    }
}
nvmlReturn_t DECLDIR nvmlEventSetWait(nvmlEventSet_t set, nvmlEventData_t *data, unsigned int timeoutms) {
    return nvmlEventSetWait_v2(set, data, timeoutms);
}

/* ------------------------------------------------------------------------- */
/* MIG                                                                        */

nvmlReturn_t DECLDIR nvmlDeviceGetMigMode(nvmlDevice_t d, unsigned int *cur, unsigned int *pend) {
    CHECK_DEV(d);
    if (!cur || !pend) return NVML_ERROR_INVALID_ARGUMENT;
    if (d->isMig) return NVML_ERROR_NOT_SUPPORTED;
    *cur = d->migEnabled;
    *pend = d->migPending;
    return NVML_SUCCESS;
}

nvmlReturn_t DECLDIR nvmlDeviceSetMigMode(nvmlDevice_t d, unsigned int mode, nvmlReturn_t *activation) {
    CHECK_PHYS(d);
    if (!activation || mode > 1) return NVML_ERROR_INVALID_ARGUMENT;
    pthread_mutex_lock(&mu);
    if (!mode) {
        for (int k = 0; k < MAXGI; k++)
            if (d->gis[k].used) { pthread_mutex_unlock(&mu); return NVML_ERROR_IN_USE; }
    }
    /* Simulated GPUs have no running contexts, so the mode applies at once,
     * like on a GPU that was idle and successfully reset. */
    d->migEnabled = d->migPending = mode;
    *activation = NVML_SUCCESS;
    persist();
    pthread_mutex_unlock(&mu);
    return NVML_SUCCESS;
}

nvmlReturn_t DECLDIR nvmlDeviceIsMigDeviceHandle(nvmlDevice_t d, unsigned int *isMig) {
    CHECK_DEV(d);
    if (!isMig) return NVML_ERROR_INVALID_ARGUMENT;
    *isMig = d->isMig;
    return NVML_SUCCESS;
}

nvmlReturn_t DECLDIR nvmlDeviceGetMaxMigDeviceCount(nvmlDevice_t d, unsigned int *count) {
    CHECK_DEV(d);
    if (!count) return NVML_ERROR_INVALID_ARGUMENT;
    *count = d->isMig ? 0 : COMPUTE_SLICES;
    return NVML_SUCCESS;
}

nvmlReturn_t DECLDIR nvmlDeviceGetMigDeviceHandleByIndex(nvmlDevice_t d, unsigned int index, nvmlDevice_t *mig) {
    CHECK_PHYS(d);
    if (!mig) return NVML_ERROR_INVALID_ARGUMENT;
    /* real NVML: no MIG device at this index (also when MIG mode is off) */
    if (!d->migEnabled) return NVML_ERROR_NOT_FOUND;
    unsigned n = 0;
    for (int k = 0; k < MAXGI; k++) {
        if (!d->gis[k].used || !d->gis[k].ci.used) continue;
        if (n++ == index) { *mig = d->gis[k].migdev; return NVML_SUCCESS; }
    }
    return NVML_ERROR_NOT_FOUND;
}

nvmlReturn_t DECLDIR nvmlDeviceGetDeviceHandleFromMigDeviceHandle(nvmlDevice_t mig, nvmlDevice_t *d) {
    CHECK_DEV(mig);
    if (!d || !mig->isMig) return NVML_ERROR_INVALID_ARGUMENT;
    *d = mig->parent;
    return NVML_SUCCESS;
}

nvmlReturn_t DECLDIR nvmlDeviceGetGpuInstanceId(nvmlDevice_t d, unsigned int *id) {
    CHECK_DEV(d);
    if (!id) return NVML_ERROR_INVALID_ARGUMENT;
    if (!d->isMig) return NVML_ERROR_NOT_SUPPORTED;
    *id = d->gi->id;
    return NVML_SUCCESS;
}

nvmlReturn_t DECLDIR nvmlDeviceGetComputeInstanceId(nvmlDevice_t d, unsigned int *id) {
    CHECK_DEV(d);
    if (!id) return NVML_ERROR_INVALID_ARGUMENT;
    if (!d->isMig) return NVML_ERROR_NOT_SUPPORTED;
    *id = d->gi->ci.id;
    return NVML_SUCCESS;
}

nvmlReturn_t DECLDIR nvmlDeviceGetAttributes_v2(nvmlDevice_t d, nvmlDeviceAttributes_t *a) {
    CHECK_DEV(d);
    if (!a) return NVML_ERROR_INVALID_ARGUMENT;
    memset(a, 0, sizeof *a);
    if (d->isMig) {
        prof_t *p = d->gi->prof;
        a->multiprocessorCount = p->sms;
        a->sharedCopyEngineCount = p->ce;
        a->sharedDecoderCount = p->dec;
        a->sharedJpegCount = p->dec;
        a->sharedOfaCount = p->media;
        a->gpuInstanceSliceCount = p->compute;
        a->computeInstanceSliceCount = p->compute;
        a->memorySizeMB = p->memMiB;
    } else {
        a->multiprocessorCount = S.sms;
        a->sharedCopyEngineCount = 8;
        a->sharedDecoderCount = 7;
        a->sharedJpegCount = 7;
        a->sharedOfaCount = 1;
        a->gpuInstanceSliceCount = COMPUTE_SLICES;
        a->computeInstanceSliceCount = COMPUTE_SLICES;
        a->memorySizeMB = S.memMiB;
    }
    return NVML_SUCCESS;
}
nvmlReturn_t DECLDIR nvmlDeviceGetAttributes(nvmlDevice_t d, nvmlDeviceAttributes_t *a) { return nvmlDeviceGetAttributes_v2(d, a); }

static void fill_gi_profile(prof_t *p, unsigned *id, unsigned *slices, unsigned *count, unsigned *sms,
                            unsigned *ce, unsigned *dec, unsigned *enc, unsigned *jpeg, unsigned *ofa,
                            unsigned long long *mem) {
    *id = p->id;
    *slices = p->compute;
    *count = p->max;
    *sms = p->sms;
    *ce = p->ce;
    *dec = p->dec;
    *enc = 0;
    *jpeg = p->dec;
    *ofa = p->media || p->compute == COMPUTE_SLICES ? 1 : 0;
    *mem = p->memMiB;
}

nvmlReturn_t DECLDIR nvmlDeviceGetGpuInstanceProfileInfo(nvmlDevice_t d, unsigned int profile, nvmlGpuInstanceProfileInfo_t *info) {
    CHECK_PHYS(d);
    if (!info) return NVML_ERROR_INVALID_ARGUMENT;
    prof_t *p = prof_by_enum(profile);
    if (!p) return NVML_ERROR_NOT_SUPPORTED;
    memset(info, 0, sizeof *info);
    info->isP2pSupported = 1;
    fill_gi_profile(p, &info->id, &info->sliceCount, &info->instanceCount, &info->multiprocessorCount,
                    &info->copyEngineCount, &info->decoderCount, &info->encoderCount, &info->jpegCount,
                    &info->ofaCount, &info->memorySizeMB);
    return NVML_SUCCESS;
}

nvmlReturn_t DECLDIR nvmlDeviceGetGpuInstanceProfileInfoV(nvmlDevice_t d, unsigned int profile, nvmlGpuInstanceProfileInfo_v2_t *info) {
    CHECK_PHYS(d);
    if (!info) return NVML_ERROR_INVALID_ARGUMENT;
    prof_t *p = prof_by_enum(profile);
    if (!p) return NVML_ERROR_NOT_SUPPORTED;
    unsigned ver = info->version >> 24;
    char name[NVML_DEVICE_NAME_V2_BUFFER_SIZE];
    snprintf(name, sizeof name, "MIG %s", p->name);
    if (ver == 3) {
        nvmlGpuInstanceProfileInfo_v3_t *v3 = (nvmlGpuInstanceProfileInfo_v3_t *)info;
        unsigned version = v3->version;
        memset(v3, 0, sizeof *v3);
        v3->version = version;
        fill_gi_profile(p, &v3->id, &v3->sliceCount, &v3->instanceCount, &v3->multiprocessorCount,
                        &v3->copyEngineCount, &v3->decoderCount, &v3->encoderCount, &v3->jpegCount,
                        &v3->ofaCount, &v3->memorySizeMB);
        snprintf(v3->name, sizeof v3->name, "%s", name);
        v3->capabilities = NVML_GPU_INSTANCE_PROFILE_CAPS_P2P;
        return NVML_SUCCESS;
    }
    if (ver != 2) return NVML_ERROR_ARGUMENT_VERSION_MISMATCH;
    unsigned version = info->version;
    memset(info, 0, sizeof *info);
    info->version = version;
    info->isP2pSupported = 1;
    fill_gi_profile(p, &info->id, &info->sliceCount, &info->instanceCount, &info->multiprocessorCount,
                    &info->copyEngineCount, &info->decoderCount, &info->encoderCount, &info->jpegCount,
                    &info->ofaCount, &info->memorySizeMB);
    snprintf(info->name, sizeof info->name, "%s", name);
    return NVML_SUCCESS;
}

/* Valid memory-slice start positions, as on H100/H200/B200 (7 compute, 8 memory slices). */
static int placements(prof_t *p, unsigned *starts) {
    int n = 0;
    switch (p->memSlices) {
    case 1: for (unsigned s = 0; s < 7; s++) starts[n++] = s; break;
    case 2:
        if (p->compute == 1) { for (unsigned s = 0; s < 8; s += 2) starts[n++] = s; }
        else { for (unsigned s = 0; s < 6; s += 2) starts[n++] = s; }
        break;
    case 4:
        starts[n++] = 0;
        if (p->compute == 3) starts[n++] = 4;
        break;
    default: starts[n++] = 0;
    }
    return n;
}

static int overlaps(struct nvmlDevice_st *g, unsigned start, unsigned size) {
    for (int k = 0; k < MAXGI; k++) {
        struct nvmlGpuInstance_st *gi = &g->gis[k];
        if (!gi->used) continue;
        unsigned s = gi->start, e = gi->start + gi->prof->memSlices;
        if (start < e && s < start + size) return 1;
    }
    return 0;
}

static unsigned used_compute(struct nvmlDevice_st *g) {
    unsigned c = 0;
    for (int k = 0; k < MAXGI; k++)
        if (g->gis[k].used) c += g->gis[k].prof->compute;
    return c;
}

static unsigned count_profile(struct nvmlDevice_st *g, prof_t *p) {
    unsigned c = 0;
    for (int k = 0; k < MAXGI; k++)
        if (g->gis[k].used && g->gis[k].prof == p) c++;
    return c;
}

static int can_place(struct nvmlDevice_st *g, prof_t *p, unsigned start) {
    return !overlaps(g, start, p->memSlices) && used_compute(g) + p->compute <= COMPUTE_SLICES &&
           count_profile(g, p) < p->max;
}

nvmlReturn_t DECLDIR nvmlDeviceGetGpuInstancePossiblePlacements_v2(nvmlDevice_t d, unsigned int profileId,
                                                                   nvmlGpuInstancePlacement_t *pl, unsigned int *count) {
    CHECK_PHYS(d);
    if (!count) return NVML_ERROR_INVALID_ARGUMENT;
    if (!d->migEnabled) return NVML_ERROR_NOT_SUPPORTED;
    prof_t *p = prof_by_id(profileId);
    if (!p) return NVML_ERROR_INVALID_ARGUMENT;
    unsigned starts[8];
    int n = placements(p, starts);
    if (!pl) { *count = n; return NVML_SUCCESS; }
    if (*count < (unsigned)n) { *count = n; return NVML_ERROR_INSUFFICIENT_SIZE; }
    for (int i = 0; i < n; i++) { pl[i].start = starts[i]; pl[i].size = p->memSlices; }
    *count = n;
    return NVML_SUCCESS;
}
nvmlReturn_t DECLDIR nvmlDeviceGetGpuInstancePossiblePlacements(nvmlDevice_t d, unsigned int profileId,
                                                                nvmlGpuInstancePlacement_t *pl, unsigned int *count) {
    return nvmlDeviceGetGpuInstancePossiblePlacements_v2(d, profileId, pl, count);
}

nvmlReturn_t DECLDIR nvmlDeviceGetGpuInstanceRemainingCapacity(nvmlDevice_t d, unsigned int profileId, unsigned int *count) {
    CHECK_PHYS(d);
    if (!count) return NVML_ERROR_INVALID_ARGUMENT;
    if (!d->migEnabled) return NVML_ERROR_NOT_SUPPORTED;
    prof_t *p = prof_by_id(profileId);
    if (!p) return NVML_ERROR_INVALID_ARGUMENT;
    /* greedy: how many more could still be placed */
    struct nvmlDevice_st tmp = *d;
    unsigned starts[8], n = 0;
    int ns = placements(p, starts);
    for (int i = 0; i < ns; i++) {
        if (!can_place(&tmp, p, starts[i])) continue;
        for (int k = 0; k < MAXGI; k++)
            if (!tmp.gis[k].used) { tmp.gis[k].used = 1; tmp.gis[k].prof = p; tmp.gis[k].start = starts[i]; break; }
        n++;
    }
    *count = n;
    return NVML_SUCCESS;
}

static nvmlReturn_t create_gi(nvmlDevice_t d, prof_t *p, int start, nvmlGpuInstance_t *out) {
    if (!d->migEnabled) return NVML_ERROR_NOT_SUPPORTED;
    unsigned starts[8];
    int ns = placements(p, starts), chosen = -1;
    for (int i = 0; i < ns; i++) {
        if (start >= 0 && (unsigned)start != starts[i]) continue;
        if (can_place(d, p, starts[i])) { chosen = starts[i]; break; }
    }
    if (chosen < 0) return start >= 0 ? NVML_ERROR_INVALID_ARGUMENT : NVML_ERROR_INSUFFICIENT_RESOURCES;
    unsigned id = 1;
    for (;; id++) {
        int taken = 0;
        for (int k = 0; k < MAXGI; k++) if (d->gis[k].used && d->gis[k].id == id) taken = 1;
        if (!taken) break;
    }
    for (int k = 0; k < MAXGI; k++) {
        struct nvmlGpuInstance_st *gi = &d->gis[k];
        if (gi->used) continue;
        memset(&gi->ci, 0, sizeof gi->ci);
        gi->ci.gi = gi;
        gi->used = 1;
        gi->id = id;
        gi->start = chosen;
        gi->prof = p;
        mig_uuid(d->uuid, id, gi->uuid, sizeof gi->uuid);
        snprintf(gi->migdev->uuid, sizeof gi->migdev->uuid, "%s", gi->uuid);
        *out = gi;
        return NVML_SUCCESS;
    }
    return NVML_ERROR_INSUFFICIENT_RESOURCES;
}

nvmlReturn_t DECLDIR nvmlDeviceCreateGpuInstance(nvmlDevice_t d, unsigned int profileId, nvmlGpuInstance_t *gi) {
    CHECK_PHYS(d);
    if (!gi) return NVML_ERROR_INVALID_ARGUMENT;
    prof_t *p = prof_by_id(profileId);
    if (!p) return NVML_ERROR_INVALID_ARGUMENT;
    pthread_mutex_lock(&mu);
    nvmlReturn_t r = create_gi(d, p, -1, gi);
    if (r == NVML_SUCCESS) persist();
    pthread_mutex_unlock(&mu);
    return r;
}

nvmlReturn_t DECLDIR nvmlDeviceCreateGpuInstanceWithPlacement(nvmlDevice_t d, unsigned int profileId,
                                                              const nvmlGpuInstancePlacement_t *pl, nvmlGpuInstance_t *gi) {
    CHECK_PHYS(d);
    if (!gi || !pl) return NVML_ERROR_INVALID_ARGUMENT;
    prof_t *p = prof_by_id(profileId);
    if (!p || pl->size != p->memSlices) return NVML_ERROR_INVALID_ARGUMENT;
    pthread_mutex_lock(&mu);
    nvmlReturn_t r = create_gi(d, p, (int)pl->start, gi);
    if (r == NVML_SUCCESS) persist();
    pthread_mutex_unlock(&mu);
    return r;
}

nvmlReturn_t DECLDIR nvmlGpuInstanceDestroy(nvmlGpuInstance_t gi) {
    CHECK_INIT();
    if (!gi || !gi->used) return NVML_ERROR_INVALID_ARGUMENT;
    if (gi->ci.used) return NVML_ERROR_IN_USE;
    pthread_mutex_lock(&mu);
    gi->used = 0;
    persist();
    pthread_mutex_unlock(&mu);
    return NVML_SUCCESS;
}

nvmlReturn_t DECLDIR nvmlDeviceGetGpuInstances(nvmlDevice_t d, unsigned int profileId, nvmlGpuInstance_t *gis, unsigned int *count) {
    CHECK_PHYS(d);
    if (!count) return NVML_ERROR_INVALID_ARGUMENT;
    if (!d->migEnabled) return NVML_ERROR_NOT_SUPPORTED;
    prof_t *p = prof_by_id(profileId);
    if (!p) return NVML_ERROR_INVALID_ARGUMENT;
    unsigned n = 0;
    for (int k = 0; k < MAXGI; k++)
        if (d->gis[k].used && d->gis[k].prof == p) {
            if (gis) gis[n] = &d->gis[k];
            n++;
        }
    *count = n;
    return NVML_SUCCESS;
}

nvmlReturn_t DECLDIR nvmlDeviceGetGpuInstanceById(nvmlDevice_t d, unsigned int id, nvmlGpuInstance_t *gi) {
    CHECK_PHYS(d);
    if (!gi) return NVML_ERROR_INVALID_ARGUMENT;
    if (!d->migEnabled) return NVML_ERROR_NOT_SUPPORTED;
    for (int k = 0; k < MAXGI; k++)
        if (d->gis[k].used && d->gis[k].id == id) { *gi = &d->gis[k]; return NVML_SUCCESS; }
    return NVML_ERROR_NOT_FOUND;
}

nvmlReturn_t DECLDIR nvmlGpuInstanceGetInfo(nvmlGpuInstance_t gi, nvmlGpuInstanceInfo_t *info) {
    CHECK_INIT();
    if (!gi || !info || !gi->used) return NVML_ERROR_INVALID_ARGUMENT;
    info->device = gi->dev;
    info->id = gi->id;
    info->profileId = gi->prof->id;
    info->placement.start = gi->start;
    info->placement.size = gi->prof->memSlices;
    return NVML_SUCCESS;
}

/* Compute instances: one full-size compute instance per GPU instance, which
 * is what the "<n>g.<m>gb" profiles in mig-parted configs create. */
static unsigned ci_enum_for(unsigned compute) {
    switch (compute) {
    case 1: return NVML_COMPUTE_INSTANCE_PROFILE_1_SLICE;
    case 2: return NVML_COMPUTE_INSTANCE_PROFILE_2_SLICE;
    case 3: return NVML_COMPUTE_INSTANCE_PROFILE_3_SLICE;
    case 4: return NVML_COMPUTE_INSTANCE_PROFILE_4_SLICE;
    default: return NVML_COMPUTE_INSTANCE_PROFILE_7_SLICE;
    }
}

nvmlReturn_t DECLDIR nvmlGpuInstanceGetComputeInstanceProfileInfo(nvmlGpuInstance_t gi, unsigned int profile,
                                                                  unsigned int engProfile, nvmlComputeInstanceProfileInfo_t *info) {
    (void)engProfile;
    CHECK_INIT();
    if (!gi || !info || !gi->used) return NVML_ERROR_INVALID_ARGUMENT;
    if (profile != ci_enum_for(gi->prof->compute)) return NVML_ERROR_NOT_SUPPORTED;
    memset(info, 0, sizeof *info);
    info->id = profile;
    info->sliceCount = gi->prof->compute;
    info->instanceCount = 1;
    info->multiprocessorCount = gi->prof->sms;
    info->sharedCopyEngineCount = gi->prof->ce;
    info->sharedDecoderCount = gi->prof->dec;
    info->sharedJpegCount = gi->prof->dec;
    info->sharedOfaCount = gi->prof->media;
    return NVML_SUCCESS;
}

nvmlReturn_t DECLDIR nvmlGpuInstanceGetComputeInstanceProfileInfoV(nvmlGpuInstance_t gi, unsigned int profile,
                                                                   unsigned int engProfile, nvmlComputeInstanceProfileInfo_v2_t *info) {
    CHECK_INIT();
    if (!gi || !info || !gi->used) return NVML_ERROR_INVALID_ARGUMENT;
    nvmlComputeInstanceProfileInfo_t v1;
    nvmlReturn_t r = nvmlGpuInstanceGetComputeInstanceProfileInfo(gi, profile, engProfile, &v1);
    if (r != NVML_SUCCESS) return r;
    unsigned version = info->version, ver = version >> 24;
    if (ver != 2 && ver != 3) return NVML_ERROR_ARGUMENT_VERSION_MISMATCH;
    memset(info, 0, ver == 3 ? sizeof(nvmlComputeInstanceProfileInfo_v3_t) : sizeof *info);
    info->version = version;
    info->id = v1.id;
    info->sliceCount = v1.sliceCount;
    info->instanceCount = v1.instanceCount;
    info->multiprocessorCount = v1.multiprocessorCount;
    info->sharedCopyEngineCount = v1.sharedCopyEngineCount;
    info->sharedDecoderCount = v1.sharedDecoderCount;
    info->sharedJpegCount = v1.sharedJpegCount;
    info->sharedOfaCount = v1.sharedOfaCount;
    snprintf(info->name, sizeof info->name, "MIG %s", gi->prof->name);
    return NVML_SUCCESS;
}

nvmlReturn_t DECLDIR nvmlGpuInstanceGetComputeInstanceRemainingCapacity(nvmlGpuInstance_t gi, unsigned int profile, unsigned int *count) {
    CHECK_INIT();
    if (!gi || !count || !gi->used) return NVML_ERROR_INVALID_ARGUMENT;
    if (profile != ci_enum_for(gi->prof->compute)) return NVML_ERROR_NOT_SUPPORTED;
    *count = gi->ci.used ? 0 : 1;
    return NVML_SUCCESS;
}

nvmlReturn_t DECLDIR nvmlGpuInstanceGetComputeInstancePossiblePlacements(nvmlGpuInstance_t gi, unsigned int profile,
                                                                         nvmlComputeInstancePlacement_t *pl, unsigned int *count) {
    CHECK_INIT();
    if (!gi || !count || !gi->used) return NVML_ERROR_INVALID_ARGUMENT;
    if (profile != ci_enum_for(gi->prof->compute)) return NVML_ERROR_NOT_SUPPORTED;
    if (!pl) { *count = 1; return NVML_SUCCESS; }
    if (*count < 1) { *count = 1; return NVML_ERROR_INSUFFICIENT_SIZE; }
    pl[0].start = 0;
    pl[0].size = gi->prof->compute;
    *count = 1;
    return NVML_SUCCESS;
}

static nvmlReturn_t create_ci(nvmlGpuInstance_t gi, unsigned profile, nvmlComputeInstance_t *ci) {
    if (!gi || !ci || !gi->used) return NVML_ERROR_INVALID_ARGUMENT;
    if (profile != ci_enum_for(gi->prof->compute)) return NVML_ERROR_NOT_SUPPORTED;
    if (gi->ci.used) return NVML_ERROR_INSUFFICIENT_RESOURCES;
    pthread_mutex_lock(&mu);
    gi->ci.used = 1;
    gi->ci.id = 0;
    gi->ci.gi = gi;
    *ci = &gi->ci;
    persist();
    pthread_mutex_unlock(&mu);
    return NVML_SUCCESS;
}

nvmlReturn_t DECLDIR nvmlGpuInstanceCreateComputeInstance(nvmlGpuInstance_t gi, unsigned int profile, nvmlComputeInstance_t *ci) {
    CHECK_INIT();
    return create_ci(gi, profile, ci);
}

nvmlReturn_t DECLDIR nvmlGpuInstanceCreateComputeInstanceWithPlacement(nvmlGpuInstance_t gi, unsigned int profile,
                                                                       const nvmlComputeInstancePlacement_t *pl, nvmlComputeInstance_t *ci) {
    CHECK_INIT();
    if (!pl || pl->start != 0) return NVML_ERROR_INVALID_ARGUMENT;
    return create_ci(gi, profile, ci);
}

nvmlReturn_t DECLDIR nvmlGpuInstanceGetComputeInstances(nvmlGpuInstance_t gi, unsigned int profile,
                                                        nvmlComputeInstance_t *cis, unsigned int *count) {
    CHECK_INIT();
    if (!gi || !count || !gi->used) return NVML_ERROR_INVALID_ARGUMENT;
    unsigned n = 0;
    if (gi->ci.used && profile == ci_enum_for(gi->prof->compute)) {
        if (cis) cis[0] = &gi->ci;
        n = 1;
    }
    *count = n;
    return NVML_SUCCESS;
}

nvmlReturn_t DECLDIR nvmlGpuInstanceGetComputeInstanceById(nvmlGpuInstance_t gi, unsigned int id, nvmlComputeInstance_t *ci) {
    CHECK_INIT();
    if (!gi || !ci || !gi->used) return NVML_ERROR_INVALID_ARGUMENT;
    if (!gi->ci.used || gi->ci.id != id) return NVML_ERROR_NOT_FOUND;
    *ci = &gi->ci;
    return NVML_SUCCESS;
}

nvmlReturn_t DECLDIR nvmlComputeInstanceGetInfo_v2(nvmlComputeInstance_t ci, nvmlComputeInstanceInfo_t *info) {
    CHECK_INIT();
    if (!ci || !info || !ci->used) return NVML_ERROR_INVALID_ARGUMENT;
    info->device = ci->gi->dev;
    info->gpuInstance = ci->gi;
    info->id = ci->id;
    info->profileId = ci_enum_for(ci->gi->prof->compute);
    info->placement.start = 0;
    info->placement.size = ci->gi->prof->compute;
    return NVML_SUCCESS;
}
nvmlReturn_t DECLDIR nvmlComputeInstanceGetInfo(nvmlComputeInstance_t ci, nvmlComputeInstanceInfo_t *info) {
    return nvmlComputeInstanceGetInfo_v2(ci, info);
}

nvmlReturn_t DECLDIR nvmlComputeInstanceDestroy(nvmlComputeInstance_t ci) {
    CHECK_INIT();
    if (!ci || !ci->used) return NVML_ERROR_INVALID_ARGUMENT;
    pthread_mutex_lock(&mu);
    ci->used = 0;
    persist();
    pthread_mutex_unlock(&mu);
    return NVML_SUCCESS;
}
