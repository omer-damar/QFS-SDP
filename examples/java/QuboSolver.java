/*
 * QuboSolver.java - QUBO feature selection solver in Java (a port of examples/c/qubo_solver.c).
 *
 * Reads a symmetric QUBO matrix Q (n x n) from a text file and finds the binary vector x
 * that minimises x^T Q x, by brute force (n <= 24) or simulated annealing.
 *
 * File format: first line n, then n lines of n numbers.
 * Usage: java QuboSolver <file> [bf|sa] [sweeps] [seed]
 *
 * Example project file used to demonstrate measuring Java code quality with
 * experiments/measure_code.py. Written for Java 8.
 */
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Paths;
import java.util.Locale;
import java.util.Random;

public class QuboSolver {

    private final int n;
    private final double[][] q;

    QuboSolver(double[][] q) {
        this.n = q.length;
        this.q = q;
    }

    /** Energy x^T Q x of a binary vector. */
    double energy(boolean[] x) {
        double e = 0.0;
        for (int i = 0; i < n; i++) {
            if (!x[i]) continue;
            for (int j = 0; j < n; j++) {
                if (x[j]) e += q[i][j];
            }
        }
        return e;
    }

    /** Energy change when bit k is flipped (O(n) instead of O(n^2)). */
    double flipDelta(boolean[] x, int k) {
        double s = q[k][k];
        for (int j = 0; j < n; j++) {
            if (j != k && x[j]) s += q[k][j] + q[j][k];
        }
        return x[k] ? -s : s;
    }

    static QuboSolver read(String path) throws IOException {
        String[] tok = new String(Files.readAllBytes(Paths.get(path)), "UTF-8").trim().split("\\s+");
        int size = Integer.parseInt(tok[0]);
        if (size < 1 || size > 64 || tok.length < 1 + size * size) {
            throw new IOException("bad size or missing values");
        }
        double[][] m = new double[size][size];
        for (int i = 0; i < size; i++) {
            for (int j = 0; j < size; j++) {
                m[i][j] = Double.parseDouble(tok[1 + i * size + j]);
            }
        }
        return new QuboSolver(m);
    }

    /** Exact minimum over all 2^n vectors; ties keep the smallest code. */
    double bruteForce(boolean[] best) {
        boolean[] x = new boolean[n];
        double bestE = Double.POSITIVE_INFINITY;
        for (long code = 0; code < (1L << n); code++) {
            for (int i = 0; i < n; i++) x[i] = ((code >> i) & 1L) == 1L;
            double e = energy(x);
            if (e < bestE - 1e-12) {
                bestE = e;
                System.arraycopy(x, 0, best, 0, n);
            }
        }
        return bestE;
    }

    /** Simulated annealing with a geometric temperature schedule and single-bit flips. */
    double anneal(boolean[] best, int sweeps, long seed) {
        Random rng = new Random(seed);
        boolean[] x = new boolean[n];
        double tHot = 2.0, tCold = 0.005;
        for (int i = 0; i < n; i++) x[i] = rng.nextDouble() < 0.5;
        double e = energy(x), bestE = e;
        System.arraycopy(x, 0, best, 0, n);
        for (int s = 0; s < sweeps; s++) {
            double t = tHot * Math.pow(tCold / tHot, (double) s / Math.max(sweeps - 1, 1));
            for (int k = 0; k < n; k++) {
                double d = flipDelta(x, k);
                if (d <= 0 || rng.nextDouble() < Math.exp(-d / t)) {
                    x[k] = !x[k];
                    e += d;
                    if (e < bestE) {
                        bestE = e;
                        System.arraycopy(x, 0, best, 0, n);
                    }
                }
            }
        }
        return bestE;
    }

    static void printSolution(boolean[] x, double e) {
        StringBuilder sb = new StringBuilder("selected:");
        int k = 0;
        for (int i = 0; i < x.length; i++) {
            if (x[i]) {
                sb.append(' ').append(i);
                k++;
            }
        }
        System.out.println(sb);
        // Locale.ROOT: always a decimal point (a Turkish locale would print "-1,500000")
        System.out.printf(Locale.ROOT, "features: %d  energy: %.6f%n", k, e);
    }

    public static void main(String[] args) throws IOException {
        if (args.length < 1) {
            System.err.println("usage: java QuboSolver <file> [bf|sa] [sweeps] [seed]");
            System.exit(1);
        }
        QuboSolver p = read(args[0]);
        String method = args.length > 1 ? args[1] : (p.n <= 20 ? "bf" : "sa");
        int sweeps = args.length > 2 ? Integer.parseInt(args[2]) : 1000;
        long seed = args.length > 3 ? Long.parseLong(args[3]) : 42L;
        boolean[] best = new boolean[p.n];
        double e;
        switch (method) {
            case "bf":
                if (p.n > 24) {
                    System.err.println("brute force limited to n <= 24");
                    System.exit(1);
                }
                e = p.bruteForce(best);
                break;
            case "sa":
                e = p.anneal(best, sweeps, seed);
                break;
            default:
                System.err.println("unknown method " + method);
                System.exit(1);
                return;
        }
        printSolution(best, e);
    }
}
