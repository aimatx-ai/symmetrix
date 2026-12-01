#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#ifdef _OPENMP
#include <omp.h>
#else
inline int omp_get_max_threads() { return 1; }
inline int omp_get_thread_num() { return 0; }
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "evaluator.hpp"

namespace mace_foundation {

namespace {

// The bins that neighbor_list sorts the atoms into: nb of them along each cell vector, of which an atom searches
// those up to reach away. k has the cell shifts that bring the atoms into the cell, c their bins along each vector,
// and atoms[first[q]] .. atoms[first[q+1] - 1] are the atoms of bin q, as they are numbered.
struct Bins {
    int n;
    const double* x;
    const double* cell;
    const bool* pbc;
    double c2max;
    int nb[3];
    int reach[3];
    std::vector<int> k, c, first, atoms;

    Bins(int n, const double* x, const double* cell, const bool* pbc, double cutoff);
    void search(int i, std::vector<int>& p) const;
};

Bins::Bins(int n, const double* x, const double* cell, const bool* pbc, double cutoff)
    : n(n), x(x), cell(cell), pbc(pbc), c2max(cutoff*cutoff)
{
    using V = std::array<double, 3>;
    auto cross = [](const V& a, const V& b) { return V{a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2],
                                                       a[0]*b[1] - a[1]*b[0]}; };
    auto unit = [](V a) {
        const double s = 1/std::sqrt(a[0]*a[0] + a[1]*a[1] + a[2]*a[2]);
        return V{a[0]*s, a[1]*s, a[2]*s};
    };
    std::array<V, 3> a;
    std::vector<int> missing;
    for (int d = 0; d < 3; ++d) {
        a[d] = {cell[3*d], cell[3*d+1], cell[3*d+2]};
        if (a[d][0] == 0 and a[d][1] == 0 and a[d][2] == 0) {
            if (pbc[d]) throw std::runtime_error("MACEFoundation: a periodic direction without a cell vector");
            missing.push_back(d);
        }
    }
    if (missing.size() == 3) a = {V{1, 0, 0}, V{0, 1, 0}, V{0, 0, 1}};
    else if (missing.size() == 2) {
        const V v = a[3 - missing[0] - missing[1]];
        const int k = std::abs(v[0]) <= std::abs(v[1]) and std::abs(v[0]) <= std::abs(v[2]) ? 0
                    : std::abs(v[1]) <= std::abs(v[2]) ? 1 : 2;
        V e{};
        e[k] = 1;
        a[missing[0]] = unit(cross(v, e));
        a[missing[1]] = unit(cross(v, a[missing[0]]));
    } else if (missing.size() == 1) {
        const int m = missing[0];
        a[m] = unit(cross(a[(m + 1)%3], a[(m + 2)%3]));
    }
    const V c0 = cross(a[1], a[2]);
    const V c1 = cross(a[2], a[0]);
    const V c2 = cross(a[0], a[1]);
    const double det = a[0][0]*c0[0] + a[0][1]*c0[1] + a[0][2]*c0[2];
    if (not (std::abs(det) > 0)) throw std::runtime_error("MACEFoundation: the cell is singular");
    const std::array<V, 3> b = {V{c0[0]/det, c0[1]/det, c0[2]/det}, V{c1[0]/det, c1[1]/det, c1[2]/det},
                                V{c2[0]/det, c2[1]/det, c2[2]/det}};

    std::vector<double> u(3*(size_t)n);
    k.assign(3*(size_t)n, 0);
    for (int i = 0; i < n; ++i)
        for (int d = 0; d < 3; ++d) {
            const double f = x[3*i]*b[d][0] + x[3*i+1]*b[d][1] + x[3*i+2]*b[d][2];
            if (pbc[d]) k[3*i + d] = int(std::floor(f));
            u[3*i + d] = f - k[3*i + d];
        }

    double lo[3];
    double w[3];
    double spacing[3];
    for (int d = 0; d < 3; ++d) {
        spacing[d] = 1/std::sqrt(b[d][0]*b[d][0] + b[d][1]*b[d][1] + b[d][2]*b[d][2]);
        lo[d] = 0;
        double extent = 1;
        if (not pbc[d] and n > 0) {
            lo[d] = u[d];
            double hi = u[d];
            for (int i = 1; i < n; ++i) {
                lo[d] = std::min(lo[d], u[3*i + d]);
                hi = std::max(hi, u[3*i + d]);
            }
            extent = std::max(hi - lo[d], 1e-12);
        }
        w[d] = extent;
        nb[d] = int(std::max(1.0, std::min(1e6, std::floor(extent*spacing[d]/cutoff))));
    }
    while ((long)nb[0]*nb[1]*nb[2] > 4L*n + 64) {
        const int d = nb[0] >= nb[1] and nb[0] >= nb[2] ? 0 : nb[1] >= nb[2] ? 1 : 2;
        nb[d] = (nb[d] + 1)/2;
    }
    for (int d = 0; d < 3; ++d) {
        w[d] /= nb[d];
        const double r = std::ceil(cutoff/(w[d]*spacing[d]));
        reach[d] = pbc[d] ? int(r) : int(std::min<double>(r, nb[d] - 1));
    }

    std::vector<int> bin(n);
    first.assign(nb[0]*nb[1]*nb[2] + 1, 0);
    atoms.resize(n);
    c.resize(3*(size_t)n);
    for (int i = 0; i < n; ++i) {
        for (int d = 0; d < 3; ++d) c[3*i + d] = std::min(nb[d] - 1, std::max(0, int((u[3*i + d] - lo[d])/w[d])));
        bin[i] = (c[3*i]*nb[1] + c[3*i+1])*nb[2] + c[3*i+2];
        ++first[bin[i] + 1];
    }
    for (size_t q = 1; q < first.size(); ++q) first[q] += first[q - 1];
    std::vector<int> fill(first.begin(), first.end() - 1);
    for (int i = 0; i < n; ++i) atoms[fill[bin[i]]++] = i;
}

// The pairs of atom i, five numbers appended to p for each: the other atom, the shift, and the number of the offset
// of bins it was found at, counted over the whole reach. They come offset after offset, and by atom within one.
void Bins::search(int i, std::vector<int>& p) const
{
    int from[3];
    int to[3];
    for (int d = 0; d < 3; ++d) {
        from[d] = pbc[d] ? -reach[d] : std::max(-reach[d], -c[3*i + d]);
        to[d] = pbc[d] ? reach[d] : std::min(reach[d], nb[d] - 1 - c[3*i + d]);
    }
    for (int d0 = from[0]; d0 <= to[0]; ++d0)
        for (int d1 = from[1]; d1 <= to[1]; ++d1)
            for (int d2 = from[2]; d2 <= to[2]; ++d2) {
                const int t[3] = {c[3*i] + d0, c[3*i+1] + d1, c[3*i+2] + d2};
                int s[3];
                int cb[3];
                for (int d = 0; d < 3; ++d) {
                    s[d] = t[d] >= 0 ? t[d]/nb[d] : -((nb[d] - 1 - t[d])/nb[d]);
                    cb[d] = t[d] - s[d]*nb[d];
                }
                const int q = (cb[0]*nb[1] + cb[1])*nb[2] + cb[2];
                const int offset = ((d0 + reach[0])*(2*reach[1] + 1) + d1 + reach[1])*(2*reach[2] + 1) + d2
                                   + reach[2];
                for (int a = first[q]; a < first[q + 1]; ++a) {
                    const int j = atoms[a];
                    const int S[3] = {s[0] + k[3*i] - k[3*j], s[1] + k[3*i+1] - k[3*j+1],
                                      s[2] + k[3*i+2] - k[3*j+2]};
                    if (i == j and S[0] == 0 and S[1] == 0 and S[2] == 0) continue;
                    double r2 = 0;
                    for (int e = 0; e < 3; ++e) {
                        const double D = x[3*j+e] - x[3*i+e] + S[0]*cell[e] + S[1]*cell[3+e] + S[2]*cell[6+e];
                        r2 += D*D;
                    }
                    if (r2 >= c2max) continue;
                    p.insert(p.end(), {j, S[0], S[1], S[2], offset});
                }
            }
}

// The list of the atoms in bins; offset, if given, takes the number of the offset of every pair.
void search_all(const Bins& bins, NeighborList& nl, std::vector<int>* offset)
{
    const int n = bins.n;
    nl.start.assign(n + 1, 0);
    std::vector<std::vector<int>> found(omp_get_max_threads());
#pragma omp parallel
    {
    std::vector<int>& p = found[omp_get_thread_num()];
#pragma omp for schedule(static)
    for (int i = 0; i < n; ++i) {
        const size_t before = p.size();
        bins.search(i, p);
        nl.start[i + 1] = int((p.size() - before)/5);
    }
#pragma omp single
    {
    for (int i = 0; i < n; ++i) nl.start[i + 1] += nl.start[i];
    nl.j.resize(nl.start[n]);
    nl.S.resize(3*(size_t)nl.start[n]);
    if (offset) offset->resize(nl.start[n]);
    }
    size_t o = 0;
    for (int t = 0; t < omp_get_thread_num(); ++t) o += found[t].size()/5;
    for (size_t q = 0; q < p.size()/5; ++q) {
        nl.j[o + q] = p[5*q];
        std::copy_n(p.data() + 5*q + 1, 3, nl.S.data() + 3*(o + q));
        if (offset) (*offset)[o + q] = p[5*q + 4];
    }
    }
}

}  // namespace

void neighbor_list(int n, const double* x, const double* cell, const bool* pbc, double cutoff, NeighborList& nl)
{
    const Bins bins(n, x, cell, pbc, cutoff);
    search_all(bins, nl, nullptr);
}

bool update_neighbor_list(NeighborBase& base, int n, const double* x, const double* cell, const bool* pbc,
                          double cutoff, double keep)
{
    if (not (keep > 0 and keep < cutoff)) keep = cutoff;
    const bool periodic = pbc[0] and pbc[1] and pbc[2];
    const bool alike = base.n >= 0 and base.cutoff == cutoff and base.keep == keep
                       and std::equal(cell, cell + 9, base.cell.begin()) and std::equal(pbc, pbc + 3, base.pbc);
    if (alike and n == base.n and std::memcmp(x, base.x.data(), 3*(size_t)n*sizeof(double)) == 0) return true;

    // the bins and the offsets are those of cutoff, and a pair is one closer than keep: the search of an atom gives
    // its pairs of the list of cutoff that are, in the order of that list
    Bins bins(n, x, cell, pbc, cutoff);
    bins.c2max = keep*keep;
    // from[i]: the atom of base at the position of atom i, or -1 for the fresh ones; to[b]: the atom at the position
    // of atom b of base, or -1. The bins of an atom and its cell shift follow from its position, so a pair of base
    // between two atoms that stay is a pair here, with the same shift and at the same offset.
    std::vector<int> from(n, -1), to;
    int fresh = n;
    if (alike and periodic and std::equal(bins.nb, bins.nb + 3, base.nb)
        and std::equal(bins.reach, bins.reach + 3, base.reach)) {
        to.assign(base.n, -1);
        size_t size = 16;
        while (size < 2*(size_t)base.n) size *= 2;
        std::vector<int> table(size, -1);
        auto slot = [&](const double* p) {
            std::uint64_t w[3];
            std::memcpy(w, p, sizeof(w));
            std::uint64_t h = 0;
            for (int d = 0; d < 3; ++d) {
                h = (h ^ w[d])*0x9E3779B97F4A7C15ull;
                h ^= h >> 29;
            }
            return (size_t)h & (size - 1);
        };
        for (int b = 0; b < base.n; ++b) {
            size_t q = slot(base.x.data() + 3*(size_t)b);
            while (table[q] >= 0) q = (q + 1) & (size - 1);
            table[q] = b;
        }
        for (int i = 0; i < n; ++i)
            for (size_t q = slot(x + 3*(size_t)i); table[q] >= 0; q = (q + 1) & (size - 1)) {
                const int b = table[q];
                if (to[b] >= 0 or std::memcmp(x + 3*(size_t)i, base.x.data() + 3*(size_t)b, 3*sizeof(double)) != 0)
                    continue;
                from[i] = b;
                to[b] = i;
                --fresh;
                break;
            }
    }

    if (to.empty() or 4L*fresh > n) {
        base.n = -1;
        search_all(bins, base.nl, &base.offset);
    } else {
        // The fresh atoms are searched. A pair of one with an atom that stays is a pair of that atom too, with the
        // opposite shift and at the opposite offset: back has these as (atom, offset, other atom, shift), by atom.
        const int offsets = (2*bins.reach[0] + 1)*(2*bins.reach[1] + 1)*(2*bins.reach[2] + 1);
        std::vector<int> p, own(n + 1);
        std::vector<std::array<int, 6>> back;
        for (int i = 0; i < n; ++i) {
            own[i] = int(p.size()/5);
            if (from[i] >= 0) continue;
            bins.search(i, p);
            for (size_t q = own[i]; q < p.size()/5; ++q)
                if (from[p[5*q]] >= 0)
                    back.push_back(std::array<int, 6>{p[5*q], offsets - 1 - p[5*q + 4], i, -p[5*q + 1],
                                                      -p[5*q + 2], -p[5*q + 3]});
        }
        own[n] = int(p.size()/5);
        std::sort(back.begin(), back.end());

        // the list is written to the vectors that the list before that of base left, o pairs of it so far
        NeighborList& nl = base.next;
        std::vector<int>& offset = base.next_offset;
        const size_t pairs = base.nl.j.size() + p.size()/5 + back.size();
        nl.start.assign(n + 1, 0);
        nl.j.resize(pairs);
        nl.S.resize(3*pairs);
        offset.resize(pairs);
        size_t o = 0;
        // a pair of an atom that stays is (offset, other atom, shift): neighbor_list has them in this order
        using Pair = std::array<int, 5>;
        auto put = [&](const Pair& e) {
            offset[o] = e[0];
            nl.j[o] = e[1];
            std::copy_n(e.data() + 2, 3, nl.S.data() + 3*o);
            ++o;
        };
        // the pair c of base, if its other atom stays
        auto stays = [&](int c, Pair& e) {
            const int j = to[base.nl.j[c]];
            if (j < 0) return false;
            const int* S = base.nl.S.data() + 3*(size_t)c;
            e = Pair{base.offset[c], j, S[0], S[1], S[2]};
            return true;
        };
        auto fresh_pair = [&](size_t q) { return Pair{back[q][1], back[q][2], back[q][3], back[q][4], back[q][5]}; };
        std::vector<Pair> list;
        size_t r = 0;
        for (int i = 0; i < n; ++i) {
            if (from[i] < 0) {
                for (int q = own[i]; q < own[i + 1]; ++q, ++o) {
                    nl.j[o] = p[5*(size_t)q];
                    std::copy_n(p.data() + 5*(size_t)q + 1, 3, nl.S.data() + 3*o);
                    offset[o] = p[5*(size_t)q + 4];
                }
            } else {
                const size_t o0 = o;
                const size_t r0 = r;
                size_t r1 = r0;
                while (r1 < back.size() and back[r1][0] == i) ++r1;
                const int c0 = base.nl.start[from[i]];
                const int c1 = base.nl.start[from[i] + 1];
                // the pairs that stay are in order unless the atoms are numbered in another order than in base, and
                // those with the fresh atoms go in between them
                bool ordered = true;
                bool any = false;
                Pair e{}, last{};
                for (int c = c0; c < c1; ++c) {
                    if (not stays(c, e)) continue;
                    if (any and e < last) {
                        ordered = false;
                        break;
                    }
                    for (; r < r1 and fresh_pair(r) < e; ++r) put(fresh_pair(r));
                    put(e);
                    last = e;
                    any = true;
                }
                if (ordered) for (; r < r1; ++r) put(fresh_pair(r));
                else {
                    o = o0;
                    list.clear();
                    for (int c = c0; c < c1; ++c)
                        if (stays(c, e)) list.push_back(e);
                    for (r = r0; r < r1; ++r) list.push_back(fresh_pair(r));
                    std::sort(list.begin(), list.end());
                    for (const Pair& f : list) put(f);
                }
            }
            nl.start[i + 1] = int(o);
        }
        nl.j.resize(o);
        nl.S.resize(3*o);
        offset.resize(o);
        base.n = -1;
        base.nl.start.swap(nl.start);
        base.nl.j.swap(nl.j);
        base.nl.S.swap(nl.S);
        base.offset.swap(offset);
    }
    base.x.assign(x, x + 3*(size_t)n);
    base.cell.assign(cell, cell + 9);
    std::copy_n(pbc, 3, base.pbc);
    std::copy_n(bins.nb, 3, base.nb);
    std::copy_n(bins.reach, 3, base.reach);
    base.cutoff = cutoff;
    base.keep = keep;
    base.n = n;
    return false;
}

void neighbor_lists(int count, const int* first, const double* x, const double* cells, const bool* pbc,
                    double cutoff, NeighborList& nl)
{
    const int base = first[0];
    if (count == 1 and first[1] > base) {
        neighbor_list(first[1] - base, x + 3*(size_t)base, cells, pbc, cutoff, nl);
        return;
    }
    // one structure per thread; each list is what neighbor_list gives for the structure alone
    std::vector<NeighborList> part(count);
    std::string error;
#pragma omp parallel for schedule(dynamic)
    for (int s = 0; s < count; ++s) {
        const int m = first[s + 1] - first[s];
        if (m == 0) {
            part[s].start.assign(1, 0);
            continue;
        }
        try {
            neighbor_list(m, x + 3*(size_t)first[s], cells + 9*s, pbc + 3*s, cutoff, part[s]);
        } catch (const std::exception& e) {
#pragma omp critical
            error = e.what();
        }
    }
    if (not error.empty()) throw std::runtime_error(error);

    size_t pairs = 0;
    for (const NeighborList& p : part) pairs += p.j.size();
    nl.start.assign(first[count] - base + 1, 0);
    nl.j.resize(pairs);
    nl.S.resize(3*pairs);
    size_t o = 0;
    for (int s = 0; s < count; ++s) {
        const NeighborList& p = part[s];
        const int a0 = first[s] - base;
        const int m = first[s + 1] - first[s];
        for (int i = 0; i < m; ++i) nl.start[a0 + i + 1] = int(o) + p.start[i + 1];
        for (size_t q = 0; q < p.j.size(); ++q) nl.j[o + q] = p.j[q] + a0;
        std::copy(p.S.begin(), p.S.end(), nl.S.begin() + 3*o);
        o += p.j.size();
    }
}

void split_neighbor_list(const NeighborList& all, int n, int nid, const int* id, const int* owner, const int* at,
                         NeighborList& nl)
{
    nl.start.assign(n + 1, 0);
#pragma omp parallel for schedule(static)
    for (int a = 0; a < n; ++a) {
        const int* in = at + (size_t)owner[a]*nid;
        int m = 0;
        for (int c = all.start[id[a]]; c < all.start[id[a] + 1]; ++c) m += in[all.j[c]] >= 0;
        nl.start[a + 1] = m;
    }
    for (int a = 0; a < n; ++a) nl.start[a + 1] += nl.start[a];
    nl.j.resize(nl.start[n]);
    nl.S.resize(3*(size_t)nl.start[n]);
    // the pairs of an atom stay in the order of all
#pragma omp parallel for schedule(static)
    for (int a = 0; a < n; ++a) {
        const int* in = at + (size_t)owner[a]*nid;
        size_t o = nl.start[a];
        for (int c = all.start[id[a]]; c < all.start[id[a] + 1]; ++c) {
            const int b = in[all.j[c]];
            if (b < 0) continue;
            nl.j[o] = b;
            std::copy_n(all.S.data() + 3*(size_t)c, 3, nl.S.data() + 3*o);
            ++o;
        }
    }
}

void neighborhood_signatures(const NeighborList& all, const char* use, int n, int nid, const int* id,
                             const int* owner, const int* at, const Sig128* self, const Sig128* pair,
                             const Sig128* inner, Sig128* out)
{
#pragma omp parallel for schedule(static)
    for (int a = 0; a < n; ++a) {
        const int* in = at + (size_t)owner[a]*nid;
        Sig128 sum{0, 0};
        for (int c = all.start[id[a]]; c < all.start[id[a] + 1]; ++c) {
            if (not use[c]) continue;
            const int b = in[all.j[c]];
            if (b < 0) continue;
            const Sig128 t = inner ? sig_join(inner[b], pair[c]) : pair[c];
            sum.a += t.a;
            sum.b += t.b;
        }
        out[a] = sig_join(self[a], sum);
    }
}

void structure_signatures(const NeighborList& all, int count, const int* first, int nid, const int* id,
                          const int* at, const Sig128* sig, Sig128* key1, Sig128* key2, char* plain,
                          CommonSums* kept)
{
    // the signature of a pair that leads, with the shift S, to the atom of signature s
    auto pair_sig = [](const Sig128& s, int S0, int S1, int S2) {
        const unsigned long long t = (unsigned long long)(S0 + (1 << 20))
                                     | ((unsigned long long)(S1 + (1 << 20)) << 21)
                                     | ((unsigned long long)(S2 + (1 << 20)) << 42);
        return sig_join(s, Sig128{t, t});
    };
    // common[i]: every structure has a copy of atom i
    std::vector<char> common(nid, 1);
    for (int s = 0; s < count; ++s)
        for (int i = 0; i < nid; ++i)
            if (at[(size_t)s*nid + i] < 0) common[i] = 0;
    // the sums and the keys of an atom with only the common atoms around it. have[i]: atom i has those that the
    // call before left for its number, which had the same common atoms under the same numbers, and i with the same
    // signature
    CommonSums here;
    CommonSums& sums = kept ? *kept : here;
    int ncommon = 0;
    for (int i = 0; i < nid; ++i) ncommon += common[i] ? 1 : 0;
    const int nold = sums.valid ? int(std::min(sums.sig.size(), sums.common.size())) : 0;
    bool same = sums.valid and ncommon == sums.ncommon;
    for (int i = 0; same and i < nid; ++i)
        if (common[i]) same = i < nold and sums.common[i] and sums.sig[i] == sig[i];
    std::vector<char> have(nid, 0);
    if (same)
        for (int i = 0; i < nid and i < nold; ++i) have[i] = sums.sig[i] == sig[i] ? 1 : 0;
    // nothing is kept until all of it is
    sums.valid = false;
    sums.ncommon = ncommon;
    sums.common = common;
    sums.sig.assign(sig, sig + nid);
    sums.sum1.resize(nid);
    sums.k1.resize(nid);
    sums.sum2.resize(nid);
    sums.k2.resize(nid);
    Sig128* const sum1 = sums.sum1.data();
    Sig128* const k1 = sums.k1.data();
    Sig128* const sum2 = sums.sum2.data();
    Sig128* const k2 = sums.k2.data();
#pragma omp parallel
    {
#pragma omp for schedule(static)
    for (int i = 0; i < nid; ++i) {
        if (have[i]) continue;
        Sig128 sum{0, 0};
        for (int c = all.start[i]; c < all.start[i + 1]; ++c) {
            const int j = all.j[c];
            if (not common[j]) continue;
            const int* S = all.S.data() + 3*(size_t)c;
            const Sig128 t = pair_sig(sig[j], S[0], S[1], S[2]);
            sum.a += t.a;
            sum.b += t.b;
        }
        sum1[i] = sum;
        k1[i] = sig_join(sig[i], sum);
    }
#pragma omp for schedule(static)
    for (int i = 0; i < nid; ++i) {
        if (have[i]) continue;
        Sig128 sum{0, 0};
        for (int c = all.start[i]; c < all.start[i + 1]; ++c) {
            const int j = all.j[c];
            if (not common[j]) continue;
            sum.a += k1[j].a;
            sum.b += k1[j].b;
        }
        sum2[i] = sum;
        k2[i] = sig_join(k1[i], sum);
    }
    // what a structure adds to the two sums of its atoms, where it adds anything
    std::vector<Sig128> add1(nid), add2(nid);
    std::vector<char> mark1(nid, 0), mark2(nid, 0);
    std::vector<int> touched1, touched2;
#pragma omp for schedule(dynamic)
    for (int s = 0; s < count; ++s) {
        const int* in = at + (size_t)s*nid;
        const int a0 = first[s] - first[0];
        const int a1 = first[s + 1] - first[0];
        // an atom that is not common gives its pair to the atoms it has a pair with: theirs has the opposite shift
        for (int a = a0; a < a1; ++a) {
            const int j = id[a];
            if (common[j]) continue;
            for (int c = all.start[j]; c < all.start[j + 1]; ++c) {
                const int i = all.j[c];
                if (in[i] < 0) continue;
                const int* S = all.S.data() + 3*(size_t)c;
                const Sig128 t = pair_sig(sig[j], -S[0], -S[1], -S[2]);
                if (not mark1[i]) {
                    mark1[i] = 1;
                    add1[i] = Sig128{0, 0};
                    touched1.push_back(i);
                }
                add1[i].a += t.a;
                add1[i].b += t.b;
            }
        }
        for (int a = a0; a < a1; ++a) {
            const int i = id[a];
            key1[a] = mark1[i] ? sig_join(sig[i], Sig128{sum1[i].a + add1[i].a, sum1[i].b + add1[i].b}) : k1[i];
        }
        // an atom whose key1 is not the one the sums have for it gives the difference to those atoms
        for (int a = a0; a < a1; ++a) {
            const int j = id[a];
            if (common[j] and not mark1[j]) continue;
            Sig128 d = key1[a];
            if (common[j]) {
                d.a -= k1[j].a;
                d.b -= k1[j].b;
            }
            for (int c = all.start[j]; c < all.start[j + 1]; ++c) {
                const int i = all.j[c];
                if (in[i] < 0) continue;
                if (not mark2[i]) {
                    mark2[i] = 1;
                    add2[i] = Sig128{0, 0};
                    touched2.push_back(i);
                }
                add2[i].a += d.a;
                add2[i].b += d.b;
            }
        }
        for (int a = a0; a < a1; ++a) {
            const int i = id[a];
            if (mark2[i]) key2[a] = sig_join(key1[a], Sig128{sum2[i].a + add2[i].a, sum2[i].b + add2[i].b});
            else key2[a] = mark1[i] ? sig_join(key1[a], sum2[i]) : k2[i];
            plain[a] = char((mark1[i] ? 0 : 1) | (mark1[i] or mark2[i] ? 0 : 2));
        }
        for (const int i : touched1) mark1[i] = 0;
        for (const int i : touched2) mark2[i] = 0;
        touched1.clear();
        touched2.clear();
    }
    }
    sums.valid = true;
}

}  // namespace mace_foundation

namespace py = pybind11;

template <class T> using Array = py::array_t<T, py::array::c_style | py::array::forcecast>;

PYBIND11_MODULE(_mace_foundation, m)
{
    py::class_<Evaluator>(m, "MACEFoundation")
        .def(py::init([](const std::string& file, const std::string& device, const std::string& dtype,
                         double skin) -> std::unique_ptr<Evaluator> {
                 if (dtype != "float64" and dtype != "float32" and dtype != "float32-mixed")
                     throw std::invalid_argument("dtype must be 'float64', 'float32' or 'float32-mixed', "
                                                 "not '" + dtype + "'");
                 if (device == "cpu") {
                     if (dtype == "float32-mixed")
                         throw std::invalid_argument("dtype must be 'float64' or 'float32' on the CPU");
                     return mace_foundation_cpu(file, dtype, skin);
                 }
                 if (device != "cuda")
                     throw std::invalid_argument("device must be 'cpu' or 'cuda', not '" + device + "'");
#ifdef MACE_FOUNDATION_CUDA
                 return mace_foundation_cuda(file, dtype, skin);
#else
                 throw std::runtime_error("symmetrix was built without CUDA");
#endif
             }),
             py::arg("model_file"), py::arg("device") = "cuda", py::arg("dtype") = "float64", py::arg("skin") = 1.0)
        .def("compute",
             [](Evaluator& self, Array<double> x, Array<int> numbers, Array<double> cell,
                Array<bool> pbc, bool energies) {
            const int n = int(numbers.size());
            if (x.size() != 3*n or cell.size() != 9 or pbc.size() != 3)
                throw std::invalid_argument("expected x[n][3], numbers[n], cell[3][3], pbc[3]");
            Array<double> forces({n, 3});
            Array<double> virial(6);
            Array<double> e(energies ? n : 0);
            double energy;
            {
                py::gil_scoped_release release;
                energy = self.compute(n, x.data(), numbers.data(), cell.data(), pbc.data(), forces.mutable_data(),
                                      virial.mutable_data(),
                                      energies ? e.mutable_data() : nullptr);
            }
            return py::make_tuple(energy, forces, virial, energies ? py::object(e) : py::none());
        }, py::arg("x"), py::arg("numbers"), py::arg("cell"), py::arg("pbc"), py::arg("energies") = false)
        .def("compute_energies",
             [](Evaluator& self, Array<double> x, Array<int> numbers, Array<double> cells, Array<int> first,
                Array<bool> pbc) {
            const int n = int(numbers.size());
            const int nsys = int(first.size()) - 1;
            if (nsys < 0 or x.size() != 3*n or cells.size() != 9*nsys or pbc.size() != 3*nsys)
                throw std::invalid_argument("expected x[n][3], numbers[n], cells[s][3][3], first[s+1], pbc[s][3]");
            const int* f = first.data();
            bool ordered = f[0] == 0 and f[nsys] == n;
            for (int s = 0; s < nsys; ++s) ordered = ordered and f[s] <= f[s + 1];
            if (not ordered) throw std::invalid_argument("first must rise from 0 to the number of atoms");
            Array<double> energy(nsys);
            Array<bool> refused(nsys);
            {
                py::gil_scoped_release release;
                self.compute_energies(nsys, f, x.data(), numbers.data(), cells.data(), pbc.data(),
                                      energy.mutable_data(), refused.mutable_data());
            }
            return py::make_tuple(energy, refused);
        }, py::arg("x"), py::arg("numbers"), py::arg("cells"), py::arg("first"), py::arg("pbc"))
        .def("compute_batch",
             [](Evaluator& self, Array<double> x, Array<int> numbers, Array<double> cells, Array<int> first,
                Array<bool> pbc) {
            const int n = int(numbers.size());
            const int nsys = int(first.size()) - 1;
            if (nsys < 0 or x.size() != 3*n or cells.size() != 9*nsys or pbc.size() != 3*nsys)
                throw std::invalid_argument("expected x[n][3], numbers[n], cells[s][3][3], first[s+1], pbc[s][3]");
            const int* f = first.data();
            bool ordered = f[0] == 0 and f[nsys] == n;
            for (int s = 0; s < nsys; ++s) ordered = ordered and f[s] <= f[s + 1];
            if (not ordered) throw std::invalid_argument("first must rise from 0 to the number of atoms");
            Array<double> energy(nsys);
            Array<double> forces({n, 3});
            Array<double> virial({nsys, 6});
            Array<bool> refused(nsys);
            {
                py::gil_scoped_release release;
                self.compute_batch(nsys, f, x.data(), numbers.data(), cells.data(), pbc.data(),
                                   energy.mutable_data(), forces.mutable_data(), virial.mutable_data(),
                                   refused.mutable_data());
            }
            return py::make_tuple(energy, forces, virial, refused);
        }, py::arg("x"), py::arg("numbers"), py::arg("cells"), py::arg("first"), py::arg("pbc"))
        .def("compute_batch_device",
             [](Evaluator& self, Array<double> x, Array<int> numbers, Array<double> cells, Array<int> first,
                Array<bool> pbc, Array<double> volumes, std::uintptr_t energy, std::uintptr_t forces,
                std::uintptr_t stress, std::uintptr_t stream, bool single) {
            const int n = int(numbers.size());
            const int nsys = int(first.size()) - 1;
            if (nsys < 0 or x.size() != 3*n or cells.size() != 9*nsys or pbc.size() != 3*nsys
                or volumes.size() != nsys)
                throw std::invalid_argument(
                    "expected x[n][3], numbers[n], cells[s][3][3], first[s+1], pbc[s][3], volumes[s]");
            const int* f = first.data();
            bool ordered = f[0] == 0 and f[nsys] == n;
            for (int s = 0; s < nsys; ++s) ordered = ordered and f[s] <= f[s + 1];
            if (not ordered) throw std::invalid_argument("first must rise from 0 to the number of atoms");
            py::gil_scoped_release release;
            return self.compute_batch_device(nsys, f, x.data(), numbers.data(), cells.data(), pbc.data(),
                                             volumes.data(), reinterpret_cast<void*>(energy),
                                             reinterpret_cast<void*>(forces), reinterpret_cast<void*>(stress),
                                             single, reinterpret_cast<void*>(stream));
        }, py::arg("x"), py::arg("numbers"), py::arg("cells"), py::arg("first"), py::arg("pbc"), py::arg("volumes"),
           py::arg("energy"), py::arg("forces"), py::arg("stress"), py::arg("stream"), py::arg("single"));

    m.def("neighbor_list", [](Array<double> x, Array<double> cell, Array<bool> pbc, double cutoff) {
        const int n = int(x.size()/3);
        mace_foundation::NeighborList nl;
        mace_foundation::neighbor_list(n, x.data(), cell.data(), pbc.data(), cutoff, nl);
        const long p = long(nl.j.size());
        Array<int> i(p);
        Array<int> j(p);
        Array<int> S({p, 3L});
        for (int a = 0; a < n; ++a)
            for (int q = nl.start[a]; q < nl.start[a + 1]; ++q) i.mutable_data()[q] = a;
        std::copy(nl.j.begin(), nl.j.end(), j.mutable_data());
        std::copy(nl.S.begin(), nl.S.end(), S.mutable_data());
        return py::make_tuple(i, j, S);
    });
}
