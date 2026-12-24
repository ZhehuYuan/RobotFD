// Independent CPU reference for three different path distances (not derived from the repository code):
//   dfd   discrete Frechet distance (dynamic programming over vertex pairs)
//   vefd  vertex-edge Frechet distance (the recurrence proved in README.md)
//   vefd_notop  the same recurrence with the top weights left out (a lower bound of vefd)
//   fd    exact continuous Frechet distance (free-space decision procedure + bisection)
// Usage: fdref <path1> <path2> <dims> [radius tolerance]
// With a radius, "fd" is not searched: the decision is evaluated at radius +/- tolerance.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace {
const double INF = std::numeric_limits<double>::infinity();

struct Path {
    int dims;
    std::vector<double> v;
    size_t size() const { return v.size() / dims; }
    const double* operator[](size_t i) const { return &v[i * dims]; }
};

Path load(const std::string& name, int dims) {
    Path p{dims, {}};
    std::ifstream in(name);
    std::string line, tok;
    while (std::getline(in, line)) {
        std::stringstream ss(line);
        std::vector<double> x;
        while (static_cast<int>(x.size()) < dims && std::getline(ss, tok, ',')) x.push_back(std::stod(tok));
        if (static_cast<int>(x.size()) != dims) continue;
        // like the repository's loader: drop consecutive duplicates
        if (!p.v.empty() && std::equal(x.begin(), x.end(), p.v.end() - dims)) continue;
        p.v.insert(p.v.end(), x.begin(), x.end());
    }
    return p;
}

double dist2(const double* a, const double* b, int d) {
    double s = 0;
    for (int k = 0; k < d; ++k) s += (a[k] - b[k]) * (a[k] - b[k]);
    return s;
}

// closest point parameter on segment ab (unclamped), squared distance to the line, squared length
void project(const double* c, const double* a, const double* b, int d, double& t, double& h2, double& len2) {
    double dot = 0;
    len2 = 0;
    for (int k = 0; k < d; ++k) {
        dot += (c[k] - a[k]) * (b[k] - a[k]);
        len2 += (b[k] - a[k]) * (b[k] - a[k]);
    }
    t = dot / len2;
    h2 = 0;
    for (int k = 0; k < d; ++k) {
        const double e = c[k] - (a[k] + t * (b[k] - a[k]));
        h2 += e * e;
    }
}

double segDist2(const double* c, const double* a, const double* b, int d) {
    double t, h2, len2;
    project(c, a, b, d, t, h2, len2);
    if (t <= 0) return dist2(c, a, d);
    if (t >= 1) return dist2(c, b, d);
    return h2;
}

double dfd(const Path& p, const Path& q) {
    std::vector<double> row(q.size(), INF);
    for (size_t i = 0; i < p.size(); ++i) {
        double diag = INF;
        for (size_t j = 0; j < q.size(); ++j) {
            const double up = row[j];
            double best = std::min({up, diag, j ? row[j - 1] : INF});
            if (i == 0 && j == 0) best = 0;
            row[j] = std::max(best, dist2(p[i], q[j], p.dims));
            diag = up;
        }
    }
    return std::sqrt(row.back());
}

double vefd(const Path& p, const Path& q, bool skipTop) {
    const size_t m = p.size(), n = q.size();
    std::vector<double> right(n - 1, INF);
    const double ends = std::max(dist2(p[0], q[0], p.dims), dist2(p[m - 1], q[n - 1], p.dims));
    double top = INF;
    for (size_t i = 0; i + 1 < m; ++i) {
        top = INF;
        for (size_t j = 0; j + 1 < n; ++j) {
            const double in = (i == 0 && j == 0) ? ends : std::min(top, right[j]);
            const double wt = skipTop ? 0.0 : segDist2(q[j + 1], p[i], p[i + 1], p.dims);
            const double wr = segDist2(p[i + 1], q[j], q[j + 1], p.dims);
            top = std::max(wt, in);
            right[j] = std::max(wr, in);
        }
    }
    return std::sqrt(std::min(top, right.back()));
}

struct Span { double lo = 2, hi = -1; bool ok() const { return lo <= hi; } };

Span freeSpan(const double* c, const double* a, const double* b, int d, double r2) {
    double t, h2, len2;
    project(c, a, b, d, t, h2, len2);
    Span s;
    if (h2 > r2) return s;
    const double w = std::sqrt((r2 - h2) / len2);
    if (t + w < 0 || t - w > 1) return s;
    s.lo = std::max(0.0, t - w);
    s.hi = std::min(1.0, t + w);
    // decide the end points by the vertex distances, not by rounding
    if (dist2(c, a, d) <= r2) s.lo = 0;
    if (dist2(c, b, d) <= r2) s.hi = 1;
    return s;
}

bool decide(const Path& p, const Path& q, double r) {
    const size_t m = p.size(), n = q.size();
    const double r2 = r * r;
    const int d = p.dims;
    if (dist2(p[0], q[0], d) > r2 || dist2(p[m - 1], q[n - 1], d) > r2) return false;
    std::vector<Span> left(n - 1);  // reachable part of (vertex p[i]) x (segment q[j])
    bool open = true;
    for (size_t j = 0; j + 1 < n && open; ++j) {
        const Span s = freeSpan(p[0], q[j], q[j + 1], d, r2);
        if (s.ok() && s.lo == 0) left[j] = s;
        open = left[j].ok() && left[j].hi == 1;
    }
    open = true;
    Span bottom;
    for (size_t i = 0; i + 1 < m; ++i) {
        bottom = Span();
        if (open) {
            const Span s = freeSpan(q[0], p[i], p[i + 1], d, r2);
            if (s.ok() && s.lo == 0) bottom = s;
            open = bottom.ok() && bottom.hi == 1;
        }
        for (size_t j = 0; j + 1 < n; ++j) {
            const Span l = left[j], b = bottom;
            Span nr, nt;
            if (l.ok() || b.ok()) {
                nr = freeSpan(p[i + 1], q[j], q[j + 1], d, r2);
                if (!b.ok()) nr.lo = std::max(nr.lo, l.lo);
                nt = freeSpan(q[j + 1], p[i], p[i + 1], d, r2);
                if (!l.ok()) nt.lo = std::max(nt.lo, b.lo);
            }
            left[j] = nr;
            bottom = nt;
        }
    }
    return left.back().ok() && left.back().hi == 1;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc != 4 && argc != 6) {
        std::fprintf(stderr, "usage: fdref path1 path2 dims [radius tolerance]\n");
        return 2;
    }
    const int dims = std::atoi(argv[3]);
    const Path p = load(argv[1], dims), q = load(argv[2], dims);
    if (p.size() < 2 || q.size() < 2) return 2;
    if (argc == 6) {
        const double r = std::atof(argv[4]), tol = std::atof(argv[5]);
        const bool below = decide(p, q, r - tol), above = decide(p, q, r + tol);
        std::printf("{\"m\": %zu, \"n\": %zu, \"below\": %s, \"above\": %s}\n", p.size(), q.size(),
                    below ? "true" : "false", above ? "true" : "false");
        return 0;
    }
    // The command-line tool puts the shorter path first; the order matters for vefd_notop only.
    const Path &a = p.size() > q.size() ? q : p, &b = p.size() > q.size() ? p : q;
    const double ub = dfd(a, b), ve = vefd(a, b, false), v0 = vefd(a, b, true);
    double lo = std::sqrt(std::max(dist2(p[0], q[0], dims), dist2(p[p.size() - 1], q[q.size() - 1], dims)));
    double hi = ub * (1 + 1e-12);
    if (decide(p, q, lo * (1 + 1e-14))) hi = lo;
    while (hi - lo > 1e-9) {
        const double mid = 0.5 * (lo + hi);
        (decide(p, q, mid) ? hi : lo) = mid;
    }
    std::printf("{\"m\": %zu, \"n\": %zu, \"dfd\": %.12f, \"vefd\": %.12f, \"vefd_notop\": %.12f, \"fd\": %.12f}\n",
                p.size(), q.size(), ub, ve, v0, 0.5 * (lo + hi));
    return 0;
}
