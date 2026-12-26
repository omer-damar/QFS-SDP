/*
 * qubo_solver.c - QUBO feature selection solver in C (a port of parts of src/qfs_sdp).
 *
 * Reads a symmetric QUBO matrix Q (n x n) from a text file and finds the binary vector x
 * that minimises x^T Q x, by brute force (n <= 24) or simulated annealing.
 *
 * File format: first line n, then n lines of n numbers.
 * Usage: qubo_solver <file> [bf|sa] [sweeps] [seed]
 *
 * Example project file used to demonstrate measuring C code quality with experiments/measure_code.py.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_N 64

typedef struct {
    int n;
    double q[MAX_N][MAX_N];
} Qubo;

/* Energy x^T Q x of a binary vector. */
static double energy(const Qubo *p, const int *x) {
    double e = 0.0;
    for (int i = 0; i < p->n; i++) {
        if (!x[i]) continue;
        for (int j = 0; j < p->n; j++) {
            if (x[j]) e += p->q[i][j];
        }
    }
    return e;
}

/* Energy change when bit k is flipped (O(n) instead of O(n^2)). */
static double flip_delta(const Qubo *p, const int *x, int k) {
    double s = p->q[k][k];
    for (int j = 0; j < p->n; j++) {
        if (j != k && x[j]) s += p->q[k][j] + p->q[j][k];
    }
    return x[k] ? -s : s;
}

static int read_qubo(const char *path, Qubo *p) {
    FILE *f = fopen(path, "r");
    if (!f) {
        perror("fopen");
        return -1;
    }
    if (fscanf(f, "%d", &p->n) != 1 || p->n < 1 || p->n > MAX_N) {
        fprintf(stderr, "bad size\n");
        fclose(f);
        return -1;
    }
    for (int i = 0; i < p->n; i++) {
        for (int j = 0; j < p->n; j++) {
            if (fscanf(f, "%lf", &p->q[i][j]) != 1) {
                fprintf(stderr, "bad value at %d,%d\n", i, j);
                fclose(f);
                return -1;
            }
        }
    }
    fclose(f);
    return 0;
}

/* Exact minimum over all 2^n vectors; ties keep the smallest code. */
static double brute_force(const Qubo *p, int *best) {
    int x[MAX_N];
    double best_e = INFINITY;
    unsigned long total = 1UL << p->n;
    for (unsigned long code = 0; code < total; code++) {
        for (int i = 0; i < p->n; i++) x[i] = (int)((code >> i) & 1UL);
        double e = energy(p, x);
        if (e < best_e - 1e-12) {
            best_e = e;
            memcpy(best, x, sizeof(int) * (size_t)p->n);
        }
    }
    return best_e;
}

static double uniform01(unsigned int *state) {
    *state = *state * 1103515245u + 12345u; /* LCG, enough for a demo */
    return (double)((*state >> 8) & 0xFFFFFF) / 16777216.0;
}

/* Simulated annealing with a geometric temperature schedule and single-bit flips. */
static double anneal(const Qubo *p, int *best, int sweeps, unsigned int seed) {
    int x[MAX_N];
    double t_hot = 2.0, t_cold = 0.005;
    for (int i = 0; i < p->n; i++) x[i] = uniform01(&seed) < 0.5;
    double e = energy(p, x), best_e = e;
    memcpy(best, x, sizeof(int) * (size_t)p->n);
    for (int s = 0; s < sweeps; s++) {
        double t = t_hot * pow(t_cold / t_hot, (double)s / (sweeps > 1 ? sweeps - 1 : 1));
        for (int k = 0; k < p->n; k++) {
            double d = flip_delta(p, x, k);
            if (d <= 0 || uniform01(&seed) < exp(-d / t)) {
                x[k] = !x[k];
                e += d;
                if (e < best_e) {
                    best_e = e;
                    memcpy(best, x, sizeof(int) * (size_t)p->n);
                }
            }
        }
    }
    return best_e;
}

static void print_solution(const int *x, int n, double e) {
    int k = 0;
    printf("selected:");
    for (int i = 0; i < n; i++) {
        if (x[i]) {
            printf(" %d", i);
            k++;
        }
    }
    printf("\nfeatures: %d  energy: %.6f\n", k, e);
}

int main(int argc, char **argv) {
    static Qubo p;
    int best[MAX_N];
    if (argc < 2) {
        fprintf(stderr, "usage: %s <file> [bf|sa] [sweeps] [seed]\n", argv[0]);
        return 1;
    }
    if (read_qubo(argv[1], &p) != 0) return 1;
    const char *method = argc > 2 ? argv[2] : (p.n <= 20 ? "bf" : "sa");
    int sweeps = argc > 3 ? atoi(argv[3]) : 1000;
    unsigned int seed = argc > 4 ? (unsigned int)atoi(argv[4]) : 42u;
    double e;
    if (strcmp(method, "bf") == 0) {
        if (p.n > 24) {
            fprintf(stderr, "brute force limited to n <= 24\n");
            return 1;
        }
        e = brute_force(&p, best);
    } else if (strcmp(method, "sa") == 0) {
        e = anneal(&p, best, sweeps, seed);
    } else {
        fprintf(stderr, "unknown method %s\n", method);
        return 1;
    }
    print_solution(best, p.n, e);
    return 0;
}
