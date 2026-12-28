/* XGBoost's own speed on one thread, through its C API, so that no Python is measured.
 * Started by versus.py. Arguments: libxgboost.so, model, rows as raw f32, number of columns. */
#include <dlfcn.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

/* From xgboost/c_api.h. The Python package has the library but not the header. */
typedef void *BoosterHandle;
static int (*XGBoosterCreate)(void *const mats[], uint64_t n, BoosterHandle *out);
static int (*XGBoosterLoadModel)(BoosterHandle h, const char *path);
static int (*XGBoosterSetParam)(BoosterHandle h, const char *name, const char *value);
static int (*XGBoosterPredictFromDense)(BoosterHandle h, const char *values, const char *config, void *proxy,
                                        const uint64_t **shape, uint64_t *dim, const float **result);
static const char *(*XGBGetLastError)(void);

#define LOAD(name) if (!(*(void **)&name = dlsym(lib, #name))) return 1

enum { ROWS = 10000 };

static void check(int bad) {
    if (bad) {
        fprintf(stderr, "error: %s\n", XGBGetLastError());
        exit(1);
    }
}

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e9 + t.tv_nsec;
}

/* The best round within 0.3 seconds, but of at least three, `step` rows in each call. */
static void measure(BoosterHandle h, const float *rows, int width, int step, const char *what) {
    const char *config = "{\"type\":0,\"training\":false,\"iteration_begin\":0,\"iteration_end\":0,"
                         "\"strict_shape\":false,\"missing\":NaN,\"cache_id\":0}";
    double best = INFINITY, sum = 0;
    double start = now();
    for (int round = 0; round < 3 || now() - start < 3e8; round++) {
        sum = 0;
        double from = now();
        for (int i = 0; i < ROWS; i += step) {
            char values[160];
            const uint64_t *shape;
            uint64_t dim;
            const float *result;
            snprintf(values, sizeof values, "{\"data\":[%zu,true],\"shape\":[%d,%d],\"typestr\":\"<f4\",\"version\":3}",
                     (size_t)(rows + (size_t)i * width), step, width);
            check(XGBoosterPredictFromDense(h, values, config, NULL, &shape, &dim, &result));
            for (int k = 0; k < step; k++) sum += result[k];
        }
        double took = now() - from;
        if (took < best) best = took;
    }
    printf("XGBoost  %s  %.0f ns per row  (sum %.17g)\n", what, best / ROWS, sum);
}

int main(int argc, char **argv) {
    if (argc != 5) return 2;
    void *lib = dlopen(argv[1], RTLD_NOW);
    if (!lib) {
        fprintf(stderr, "error: %s\n", dlerror());
        return 1;
    }
    LOAD(XGBoosterCreate);
    LOAD(XGBoosterLoadModel);
    LOAD(XGBoosterSetParam);
    LOAD(XGBoosterPredictFromDense);
    LOAD(XGBGetLastError);
    int width = atoi(argv[4]);
    size_t n = (size_t)ROWS * width;
    float *rows = malloc(n * sizeof *rows);
    FILE *f = fopen(argv[3], "rb");
    if (!rows || !f || fread(rows, sizeof *rows, n, f) != n) return 1;
    BoosterHandle h;
    check(XGBoosterCreate(NULL, 0, &h));
    check(XGBoosterLoadModel(h, argv[2]));
    check(XGBoosterSetParam(h, "nthread", "1"));
    measure(h, rows, width, 1, "one row at a time");
    measure(h, rows, width, ROWS, "10,000 rows at once");
    return 0;
}
