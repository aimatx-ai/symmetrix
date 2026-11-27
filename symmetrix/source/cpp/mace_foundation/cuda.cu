
#include "evaluator.hpp"
#include "mace_foundation_cuda.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace mace_foundation;

namespace {

constexpr unsigned ERR_SHORT = 4;
// most nodes of several structures in one launch (a structure alone may have more): the buffers of a node take
// about half a megabyte in the widest preset
constexpr int BATCH_NODES = 4096;
// energies_of_similar keeps features of the first layer on the device, in at most this many bytes and slots, and
// energies of atoms on the host, at most this many in each of two generations
constexpr size_t POOL_BYTES = size_t(1) << 28;
constexpr int POOL_SLOTS = 1 << 16;
constexpr size_t KEPT_ENERGIES = size_t(1) << 19;
// after this many launches in a row that found no kept energy for an atom with other atoms than the common ones
// around it, energies_of_similar looks up, and keeps, the energy of only one such atom in KEEP_SAMPLE
constexpr int IDLE_LAUNCHES = 16;
constexpr long KEEP_SAMPLE = 64;
// a table of signatures with this many places or more is not in the cache as a whole: the place of a signature is
// asked for this many signatures before it is read
constexpr size_t FAR_PLACES = size_t(1) << 15;
constexpr int AHEAD = 8;
// energies_of_similar keeps a second list of pairs and chooses between the two by this many bits for the positions
constexpr size_t BASE_BITS = size_t(1) << 14;

// The energies energies_of_similar keeps for signatures: a table of places, of which an energy takes the one its
// signature gives or the next free one after it. At most three places in four are taken.
struct SigEnergies {
    struct Entry { Sig128 key; double value; bool used; };
    std::vector<Entry> table;
    size_t count = 0;

    size_t size() const { return count; }
    // asks for the place find(k) reads first, so that it is there when find(k) comes
    void prefetch(const Sig128& k) const
    {
        if (table.size() >= FAR_PLACES) __builtin_prefetch(table.data() + ((size_t)(k.a ^ k.b) & (table.size() - 1)));
    }
    void clear()
    {
        table.clear();
        count = 0;
    }
    void swap(SigEnergies& other)
    {
        table.swap(other.table);
        std::swap(count, other.count);
    }
    // the energy kept for k, or nullptr
    const double* find(const Sig128& k) const
    {
        if (table.empty()) return nullptr;
        const size_t mask = table.size() - 1;
        for (size_t q = (size_t)(k.a ^ k.b) & mask;; q = (q + 1) & mask) {
            const Entry& e = table[q];
            if (not e.used) return nullptr;
            if (e.key == k) return &e.value;
        }
    }
    // keeps v for k, unless an energy is kept for k already
    void emplace(const Sig128& k, double v)
    {
        if (4*(count + 1) > 3*table.size()) grow();
        const size_t mask = table.size() - 1;
        for (size_t q = (size_t)(k.a ^ k.b) & mask;; q = (q + 1) & mask) {
            Entry& e = table[q];
            if (not e.used) {
                e = Entry{k, v, true};
                ++count;
                return;
            }
            if (e.key == k) return;
        }
    }
    // twice the places, a power of two of them, with every energy at its place among them
    void grow()
    {
        std::vector<Entry> old(std::max<size_t>(1024, 2*table.size()), Entry{Sig128{0, 0}, 0.0, false});
        old.swap(table);
        const size_t mask = table.size() - 1;
        for (const Entry& e : old) {
            if (not e.used) continue;
            size_t q = (size_t)(e.key.a ^ e.key.b) & mask;
            while (table[q].used) q = (q + 1) & mask;
            table[q] = e;
        }
    }
};

// The slots energies_of_similar has for signatures, at most POOL_SLOTS of them: a table like that of SigEnergies,
// with two places for every slot there can be. A place without a slot has -1.
struct SigSlots {
    struct Entry { Sig128 key; int value; };
    std::vector<Entry> table;

    void clear() { std::fill(table.begin(), table.end(), Entry{Sig128{0, 0}, -1}); }
    void prefetch(const Sig128& k) const
    {
        if (not table.empty()) __builtin_prefetch(table.data() + ((size_t)(k.a ^ k.b) & (table.size() - 1)));
    }
    // the slot of k, or -1
    int find(const Sig128& k) const
    {
        if (table.empty()) return -1;
        const size_t mask = table.size() - 1;
        for (size_t q = (size_t)(k.a ^ k.b) & mask;; q = (q + 1) & mask) {
            const Entry& e = table[q];
            if (e.value < 0) return -1;
            if (e.key == k) return e.value;
        }
    }
    // gives k the slot v, unless k has one already
    void emplace(const Sig128& k, int v)
    {
        if (table.empty()) table.assign(2*(size_t)POOL_SLOTS, Entry{Sig128{0, 0}, -1});
        const size_t mask = table.size() - 1;
        for (size_t q = (size_t)(k.a ^ k.b) & mask;; q = (q + 1) & mask) {
            Entry& e = table[q];
            if (e.value < 0) {
                e = Entry{k, v};
                return;
            }
            if (e.key == k) return;
        }
    }
};

// uid, at and so are set where the atoms are copies of fewer distinct ones and first, j and S are the candidate pairs
// of those: atom i is the copy of uid[i], and at[so[i] + u] is the copy of u in the structure of i, or -1
struct Atoms {
    const double *x, *cell;
    const int *first, *j, *S;
    double* f;
    const int *uid = nullptr, *at = nullptr, *so = nullptr;
};

// the atom that the candidate pair c of atom i leads to, or -1 if the structure of i has no such atom
__device__ __forceinline__ int partner(const Atoms& A, int i, int c) {
    return A.at ? A.at[A.so[i] + A.j[c]] : A.j[c];
}

__device__ __forceinline__ void displacement(const Atoms& A, int i, int j, int c, double& dx, double& dy,
                                             double& dz) {
    const int* s = A.S + 3*c;
    dx = A.x[3*j] - A.x[3*i] + s[0]*A.cell[0] + s[1]*A.cell[3] + s[2]*A.cell[6];
    dy = A.x[3*j+1] - A.x[3*i+1] + s[0]*A.cell[1] + s[1]*A.cell[4] + s[2]*A.cell[7];
    dz = A.x[3*j+2] - A.x[3*i+2] + s[0]*A.cell[2] + s[1]*A.cell[5] + s[2]*A.cell[8];
}

template <class real> __global__ void k_count(Model<real> M, Graph<real> G, Atoms A) {
    extern __shared__ int shared[];
    const int n = (blockIdx.x*blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    int* cnt = shared + (threadIdx.x >> 5)*M.T;
    if (n >= G.N) return;
    for (int b = lane; b < M.T; b += 32) cnt[b] = 0;
    __syncwarp();
    const int i = G.atom[n];
    const int u = A.uid ? A.uid[i] : i;
    for (int c = A.first[u] + lane; c < A.first[u+1]; c += 32) {
        const int j = partner(A, i, c);
        if (j < 0) continue;
        double dx, dy, dz;
        displacement(A, i, j, c, dx, dy, dz);
        if (dx*dx + dy*dy + dz*dz < M.r_cut2) atomicAdd(&cnt[G.elem_all[j]], 1);
    }
    __syncwarp();
    int total = 0;
    for (int b = lane; b < M.T; b += 32) {
        G.seg[n*(M.T + 1) + 1 + b] = cnt[b];
        total += cnt[b];
    }
    for (int o = 16; o > 0; o >>= 1) total += __shfl_xor_sync(~0u, total, o);
    if (lane == 0) G.count[n] = total;
}

template <class real> __global__ void k_fill(Model<real> M, Graph<real> G, Atoms A) {
    extern __shared__ int shared[];
    const int n = (blockIdx.x*blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    int* off = shared + (threadIdx.x >> 5)*M.T;
    if (n >= G.N) return;
    const int T = M.T;
    const int a = G.elem[n];
    const int i = G.atom[n];
    const int u = A.uid ? A.uid[i] : i;
    int* seg = G.seg + n*(T + 1);
    if (lane == 0) {
        int o = G.start[n];
        for (int b = 0; b < T; ++b) {
            const int c = seg[b + 1];
            seg[b] = off[b] = o;
            o += c;
        }
        seg[T] = o;
    }
    __syncwarp();
    real s0 = 0;
    for (int jj0 = A.first[u]; jj0 < A.first[u+1]; jj0 += 32) {
        const int jj = jj0 + lane;
        int j = -1;
        int b = -1;
        double dx = 0;
        double dy = 0;
        double dz = 0;
        double r2 = 0;
        if (jj < A.first[u+1]) j = partner(A, i, jj);
        if (j >= 0) {
            displacement(A, i, j, jj, dx, dy, dz);
            r2 = dx*dx + dy*dy + dz*dz;
            if (r2 < M.r_cut2) b = G.elem_all[j];
        }
        const unsigned peers = match_any(b);
        if (b >= 0) {
            const int e = off[b] + __popc(peers & ((1u << lane) - 1));
            const double r = sqrt(r2);
            const double t = (r - M.r_min)*M.inv_h;
            const int knot = min(max((int)t, 0), M.K - 1);
            const int p = M.ordered ? a*T + b : pair_index(a, b, T);
            const real x = real(t - knot - 0.5);
            *reinterpret_cast<Vec4<real>*>(G.geometry + 4*e) = {real(dz/r), real(dx/r), real(dy/r), real(r)};
            G.neigh_indices[e] = j;
            G.row_pair[e] = make_int2(G.row_of_atom[j], p);
            if (r < M.r_min) atomicOr(G.err, ERR_SHORT);
            const long blk = ((long)p*M.K + knot)*4;
            if (M.A0_splines) s0 += cubic(M.A0_splines + blk, 1, 0, x);
        }
        __syncwarp();
        if (b >= 0 and lane == __ffs(peers) - 1) off[b] += __popc(peers);
        __syncwarp();
    }
    s0 = warp_sum(s0);
    if (lane == 0) G.s0[n] = 1 + s0;
}

template <class real> __global__ void k_forces(Model<real> M, Graph<real> G, Atoms A) {
    const int n = (blockIdx.x*blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (n >= G.N) return;
    const real q0 = M.A0_splines ? G.dot0[n] : 0;
    const real q1 = M.A1_splines ? G.dot1[n] : 0;
    double fx = 0;
    double fy = 0;
    double fz = 0;
    for (int e = G.start[n] + lane; e < G.start[n+1]; e += 32) {
        real* fe = G.edge_forces + 3*e;
        if (q0 != 0 or q1 != 0) {
            const Edge<real> q = edge(M, G, e);
            const real* blk = nullptr;
            real v, d0 = 0, d1 = 0;
            const long b = ((long)q.pair*M.K + q.knot)*4;
            if (M.A0_splines) {
                blk = M.A0_splines + b;
                cubic(blk, 1, 0, q.t, v, d0);
            }
            if (M.A1_splines) {
                blk = M.A1_splines + b;
                cubic(blk, 1, 0, q.t, v, d1);
            }
            const real s = (q0*d0 + q1*d1)*M.inv_h;
            fe[0] += s*q.y;
            fe[1] += s*q.z;
            fe[2] += s*q.x;
        }
        const int j = G.neigh_indices[e];
        atomicAdd(A.f + 3*j, (double)fe[0]); atomicAdd(A.f + 3*j + 1, (double)fe[1]); atomicAdd(A.f + 3*j + 2,
                (double)fe[2]);
        fx += fe[0];
        fy += fe[1];
        fz += fe[2];
    }
    fx = warp_sum(fx);
    fy = warp_sum(fy);
    fz = warp_sum(fz);
    if (lane == 0) {
        const int i = G.atom[n];
        atomicAdd(A.f + 3*i, -fx);
        atomicAdd(A.f + 3*i + 1, -fy);
        atomicAdd(A.f + 3*i + 2, -fz);
    }
}

// slot to[q] of pool, which has the num_LM rows of a slot one after the other, takes those of node q of src (the rows
// of NS nodes)
template <class real>
__global__ void k_keep(const real* src, int NS, real* pool, const int* to, int n, int num_LM, int width) {
    const long i = (long)blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= (long)n*width) return;
    const int q = int(i/width);
    const int k = int(i%width);
    for (int lm = 0; lm < num_LM; ++lm) pool[((long)to[q]*num_LM + lm)*width + k] = src[row(lm, q, NS)*width + k];
}

// node q of dst (the rows of ND nodes) takes the num_LM rows of slot from[q] of pool
template <class real>
__global__ void k_take(const real* pool, real* dst, int ND, const int* from, int n, int num_LM, int width) {
    const long i = (long)blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= (long)n*width) return;
    const int q = int(i/width);
    const int k = int(i%width);
    for (int lm = 0; lm < num_LM; ++lm) dst[row(lm, q, ND)*width + k] = pool[((long)from[q]*num_LM + lm)*width + k];
}

template <class Precision, bool mixed>
struct MACEFoundationCUDA : Evaluator {
    MACEFoundationCUDA(const std::string& file, double skin);
    ~MACEFoundationCUDA() override;
    double compute(int n, const double* x, const int* numbers, const double* cell, const bool* pbc,
                   double* forces, double* virial, double* energies) override;
    void compute_energies(int nsys, const int* first, const double* x, const int* numbers, const double* cells,
                          const bool* pbc, double* energy, bool* refused) override;
    bool energies_of_batch(int, const int*, const double*, const int*, const double*, const bool*, double*);
    int energies_of_similar(int, const int*, const double*, const std::vector<int>&, const double*, const bool*,
                            double*);
    std::vector<int> elements(int, const int*) const;
    void upload_graph(const std::vector<int>&, const NeighborList&);
    template <class Sh> double compute_shape(int, const double*, const double*, double*, double*, double*);
    template <class Sh> void forward_shape(int, const double*, const double*);
    template <class Sh> void forward_shared(int, int, int, int, const double*, const double*);
    template <class Sh>
    void compute_node_energies_forces(const Model<Precision>&, const Graph<Precision>&, const Atoms&, bool);
    template <class Sh> void passes(const Model<Precision>&, const Graph<Precision>&, const Atoms&);
    void compute_edges(const Model<Precision>&, const Graph<Precision>&, const Atoms&);
    void compute_forces(const Model<Precision>&, const Graph<Precision>&, const Atoms&);

    MACEFoundationCuda<Precision, mixed> mace;
    double skin;
    int natoms = -1;
    std::vector<double> x0, cell0;
    std::vector<int> numbers0;
    std::array<bool, 3> pbc0{};
    NeighborList nl;
    // compute(): the candidate pairs, which are kept and brought up to date when the list is built again
    NeighborBase base_full;
    std::vector<int> nodes;
    std::vector<double> node_energy;
    Buffer<double> xd, celld, fd, eatom;
    Buffer<int> nl_first, nl_j, nl_S;
    // energies_of_similar: the pairs of the distinct atoms that can be an edge, which are kept and brought up to
    // date from one launch to the next; the launches in a row that found no kept energy (see IDLE_LAUNCHES); the
    // maps from the atoms to the distinct ones, the nodes of the second layer, the slots that the rows of the
    // features go to and come from. The pairs are kept twice, for launches that alternate between two sets of
    // structures: base_bits has, for each, the bits set for the positions of its atoms, and base_last is the one
    // the launch before brought up to date.
    NeighborBase base_all[2];
    std::vector<std::uint64_t> base_bits[2];
    int base_last = 0;
    // and what the signatures of the distinct atoms take from the atoms that every structure has, which are mostly
    // those of the launch before
    CommonSums sums_all;
    // the keys of the atoms of the launch before, which had the distinct atoms key_id for them and its structures
    // from the atoms key_first on: a launch of the same atoms in the same structures has the same keys
    std::vector<Sig128> key1, key2;
    std::vector<char> plain;
    std::vector<int> key_id, key_first;
    int idle = 0;
    Buffer<int> atom_id, atom_at, atom_so, atom_v, elem_v, slot_to, row_from;
    // and what it keeps between launches: the features of the first layer in pool_used of pool_cap slots on the
    // device, slots having the slot for the signature of an atom with the atoms it can have an edge to, and energies
    // of atoms for the signature that has the atoms these can have an edge to as well. A signature of the older
    // energies that comes again moves to the newer ones; the older are dropped when the newer are many.
    Buffer<Precision> pool_H1, pool_M0;
    int pool_cap = 0, pool_used = 0;
    SigSlots slots;
    SigEnergies energies_new, energies_old;
    cudaGraphExec_t graph = nullptr;
    std::vector<const void*> captured, seen;
};

template <class Precision, bool mixed>
MACEFoundationCUDA<Precision, mixed>::MACEFoundationCUDA(const std::string& file, double skin) : mace(file,
        "MACEFoundation: "), skin(skin)
{
}

template <class Precision, bool mixed>
MACEFoundationCUDA<Precision, mixed>::~MACEFoundationCUDA()
{
    if (graph) cudaGraphExecDestroy(graph);
}

template <class Precision, bool mixed>
double MACEFoundationCUDA<Precision, mixed>::compute(int n, const double* x, const int* numbers,
                                                     const double* cell, const bool* pbc,
                                                 double* forces, double* virial, double* energies) {
    std::fill(virial, virial + 6, 0.0);
    if (n == 0) return 0;
    bool rebuild = n != natoms or not std::equal(numbers, numbers + n, numbers0.begin()) or not std::equal(cell,
            cell + 9, cell0.begin())
                   or not std::equal(pbc, pbc + 3, pbc0.begin());
    for (int i = 0; not rebuild and i < n; ++i) {
        const double dx = x[3*i] - x0[3*i];
        const double dy = x[3*i+1] - x0[3*i+1];
        const double dz = x[3*i+2] - x0[3*i+2];
        rebuild = 4*(dx*dx + dy*dy + dz*dz) > skin*skin;
    }
    if (rebuild) {
        natoms = -1;
        const std::vector<int> el = elements(n, numbers);
        // where most atoms are where the list before had them (a structure with a few atoms more or fewer), only
        // the others are searched: the list is the one neighbor_list gives, pair for pair
        update_neighbor_list(base_full, n, x, cell, pbc, mace.r_cut + skin);
        upload_graph(el, base_full.nl);

        natoms = n;
        x0.assign(x, x + 3*(size_t)n);
        cell0.assign(cell, cell + 9);
        numbers0.assign(numbers, numbers + n);
        pbc0 = {pbc[0], pbc[1], pbc[2]};
    }
    double energy = 0;
    with_preset(mace.num_channels, mace.L_max, mace.num_channels_node, [&](auto s) {
        energy = this->template compute_shape<decltype(s)>(n, x, cell, forces, virial, energies);
    });
    return energy;
}

template <class Precision, bool mixed>
std::vector<int> MACEFoundationCUDA<Precision, mixed>::elements(int n, const int* numbers) const
{
    // of[z]: the element with atomic number z, the first one as std::find gives it, or -1
    int of[128];
    std::fill(of, of + 128, -1);
    for (size_t t = mace.atomic_numbers.size(); t-- > 0;) {
        const int z = mace.atomic_numbers[t];
        if (z >= 0 and z < 128) of[z] = int(t);
    }
    std::vector<int> el(n);
    for (int i = 0; i < n; ++i) {
        const int z = numbers[i];
        if (z >= 0 and z < 128 and of[z] >= 0) {
            el[i] = of[z];
            continue;
        }
        const auto it = std::find(mace.atomic_numbers.begin(), mace.atomic_numbers.end(), numbers[i]);
        if (it == mace.atomic_numbers.end())
            throw std::runtime_error("MACEFoundation: atomic number " + std::to_string(numbers[i])
                                     + " is not an element of the model");
        el[i] = int(it - mace.atomic_numbers.begin());
    }
    return el;
}

// the graph of the atoms with elements el and the candidate pairs nl: nodes by element, buffers, uploads
template <class Precision, bool mixed>
void MACEFoundationCUDA<Precision, mixed>::upload_graph(const std::vector<int>& el, const NeighborList& nl)
{
    const int n = int(el.size());
    const int T = mace.num_elements;
    nodes.clear();
    mace.segments.clear();
    for (int t = 0; t < T; ++t) {
        const int first = int(nodes.size());
        for (int i = 0; i < n; ++i) if (el[i] == t) nodes.push_back(i);
        if (int(nodes.size()) > first) mace.segments.push_back({first, int(nodes.size()), t});
    }
    mace.N = n;
    mace.NR = n;
    std::vector<int> node_elem(mace.N);
    std::vector<int> rows(n);
    for (int k = 0; k < mace.N; ++k) {
        node_elem[k] = el[nodes[k]];
        rows[nodes[k]] = k;
    }
    // one wait for all the uploads
    mace.atom_of_node.queue(nodes, mace.stream);
    mace.elem.queue(node_elem, mace.stream);
    mace.row_of_atom.queue(rows, mace.stream);
    mace.elem_all.queue(el, mace.stream);
    nl_first.queue(nl.start, mace.stream);
    nl_j.queue(nl.j, mace.stream);
    nl_S.queue(nl.S, mace.stream);
    CHECK(cudaStreamSynchronize(mace.stream));
    xd.reserve(3*(size_t)n);
    fd.reserve(3*(size_t)n);
    eatom.reserve(n);
    celld.reserve(9);

    mace.reserve(std::max<long>(nl.j.size(), 1));
    CHECK(cudaStreamSynchronize(mace.stream));
}

template <class Precision, bool mixed>
void MACEFoundationCUDA<Precision, mixed>::compute_energies(int nsys, const int* first, const double* x,
                                                              const int* numbers, const double* cells,
                                                              const bool* pbc, double* energy, bool* refused)
{
    // the graph on the device is that of the last launch here: compute() builds its own again
    natoms = -1;
    for (int s0 = 0; s0 < nsys;) {
        // one launch takes the structures that follow with the same cell, which the edge kernels read once
        int s1 = s0 + 1;
        while (s1 < nsys and first[s1 + 1] - first[s0] <= BATCH_NODES
               and std::equal(cells + 9*s0, cells + 9*s0 + 9, cells + 9*s1)) ++s1;
        if (energies_of_batch(s1 - s0, first + s0, x, numbers, cells + 9*s0, pbc + 3*s0, energy + s0))
            std::fill(refused + s0, refused + s1, false);
        else
            // a pair closer than r_min is flagged for the launch, not for its structure
            for (int s = s0; s < s1; ++s)
                refused[s] = s1 - s0 == 1
                             or not energies_of_batch(1, first + s, x, numbers, cells + 9*s, pbc + 3*s, energy + s);
        s0 = s1;
    }
}

// energies of count structures with one cell, as one graph without a pair between two of them; false, and no
// energies, if a pair is closer than the model's r_min
template <class Precision, bool mixed>
bool MACEFoundationCUDA<Precision, mixed>::energies_of_batch(int count, const int* first, const double* x,
                                                               const int* numbers, const double* cells,
                                                               const bool* pbc, double* energy)
{
    const int base = first[0];
    const int n = first[count] - base;
    std::fill(energy, energy + count, 0.0);
    if (n == 0) return true;
    const std::vector<int> el = elements(n, numbers + base);
    if (count > 1) {
        const int done = energies_of_similar(count, first, x, el, cells, pbc, energy);
        if (done >= 0) return done == 1;
    }
    // the candidate pairs of compute(), so that a structure has its edges in the same order here and there
    neighbor_lists(count, first, x, cells, pbc, mace.r_cut + skin, nl);
    upload_graph(el, nl);
    node_energy.resize(n);
    with_preset(mace.num_channels, mace.L_max, mace.num_channels_node, [&](auto s) {
        this->template forward_shape<decltype(s)>(n, x + 3*(size_t)base, cells);
    });
    if (*mace.err & ERR_SHORT) {
        *mace.err = 0;
        return false;
    }
    std::vector<int> owner(n);
    for (int s = 0; s < count; ++s)
        std::fill(owner.begin() + (first[s] - base), owner.begin() + (first[s + 1] - base), s);
    for (int k = 0; k < n; ++k) energy[owner[nodes[k]]] += node_energy[k];
    return true;
}

// energies_of_batch for structures that are mostly the same atoms (equal position and element), as the trials of a
// Monte Carlo round are. The pairs are searched once, among the distinct atoms, and a layer computes an atom once
// for all the structures in which nothing differs as far as the layer sees: the features of the first layer depend
// on the atoms within r_cut, the energy of an atom on those features of itself and of the atoms within r_cut.
// What a layer computed is kept for the launches that follow, under a signature of all that it depended on.
// el0 has the elements of the atoms. 1: the energies were added to energy; 0: a pair is closer than the model's
// r_min; -1: the structures are not like that, and nothing was done.
template <class Precision, bool mixed>
int MACEFoundationCUDA<Precision, mixed>::energies_of_similar(int count, const int* first, const double* x,
                                                               const std::vector<int>& el0, const double* cells,
                                                               const bool* pbc, double* energy)
{
    const int base = first[0];
    const int n = first[count] - base;
    x += 3*(size_t)base;
    for (int s = 0; s < count; ++s)
        if (first[s + 1] == first[s] or not std::equal(pbc, pbc + 3, pbc + 3*s)) return -1;

    // the distinct atoms, numbered as they come: id[a] is that of atom a, atom_of[i] the first atom that is i
    // table has the first atom of every distinct one, at the place its position and element give or after it
    std::vector<int> id(n), atom_of;
    size_t places = 64;
    while (places < 2*(size_t)n) places *= 2;
    std::vector<int> table(places, -1);
    // An atom that is the atom of the first structure at the same place in it, as the atoms that the structures
    // share mostly are, is the distinct atom of that one, which is what the table gives for it.
    const int n0 = first[1] - base;
    for (int a = 0, s = 0; a < n; ++a) {
        while (a >= first[s + 1] - base) ++s;
        const int a0 = a - (first[s] - base);
        if (s > 0 and a0 < n0 and el0[a] == el0[a0]
            and std::memcmp(x + 3*(size_t)a, x + 3*(size_t)a0, 3*sizeof(double)) == 0) {
            id[a] = id[a0];
            continue;
        }
        std::uint64_t w[3];
        std::memcpy(w, x + 3*(size_t)a, sizeof(w));
        std::uint64_t h = (std::uint64_t)el0[a];
        for (int d = 0; d < 3; ++d) {
            h = (h ^ w[d])*0x9E3779B97F4A7C15ull;
            h ^= h >> 29;
        }
        for (size_t q = (size_t)h & (places - 1);; q = (q + 1) & (places - 1)) {
            const int r = table[q];
            if (r < 0) {
                table[q] = a;
                id[a] = int(atom_of.size());
                atom_of.push_back(a);
                break;
            }
            if (el0[a] == el0[r] and std::memcmp(x + 3*(size_t)a, x + 3*(size_t)r, 3*sizeof(double)) == 0) {
                id[a] = id[r];
                break;
            }
        }
    }
    const int nid = int(atom_of.size());
    if (5L*nid > 4L*n or (long)(count + 1)*nid > (1L << 24)) return -1;

    // at[s*nid + i]: the atom of structure s that is i, or -1
    std::vector<int> at((size_t)count*nid, -1);
    std::vector<int> owner(n), reach(n);
    for (int s = 0; s < count; ++s)
        for (int a = first[s] - base; a < first[s + 1] - base; ++a) {
            int& slot = at[(size_t)s*nid + id[a]];
            // twice in one structure
            if (slot >= 0) return -1;
            slot = a;
            owner[a] = s;
            reach[a] = s*nid;
        }

    // the candidate pairs are those of the distinct atoms: on the device an atom takes the pairs of its distinct atom
    // whose other atom its structure has. A structure has the pairs it has alone, the cutoff being that of
    // compute(), in an order that may differ. Most distinct atoms are those of the launch before, so the list is
    // not searched again: it is the one of that launch with the pairs of the atoms that left taken out and those of
    // the atoms that came put in, which is the list a search of all the atoms gives, pair for pair.
    std::vector<double> xu(3*(size_t)nid);
    for (int i = 0; i < nid; ++i) std::copy_n(x + 3*(size_t)atom_of[i], 3, xu.begin() + 3*(size_t)i);
    // Where the launches alternate between two sets of structures (two groups of Monte Carlo replicas, each with its
    // own molecules), the launch before has other atoms than the one before it: two lists are kept, and the one
    // brought up to date is that of the launch before unless the other has more of these atoms, as far as a bit for
    // every position tells. Which of the two it is changes the atoms that are searched, not the list.
    std::vector<std::uint32_t> bit(nid);
    for (int i = 0; i < nid; ++i) {
        std::uint64_t w[3];
        std::memcpy(w, xu.data() + 3*(size_t)i, sizeof(w));
        std::uint64_t h = 0;
        for (int d = 0; d < 3; ++d) {
            h = (h ^ w[d])*0x9E3779B97F4A7C15ull;
            h ^= h >> 29;
        }
        bit[i] = std::uint32_t(h & (BASE_BITS - 1));
    }
    // how many of these atoms list b seems to have, or -1 if it has none. A list that is not that of these atoms
    // one for one gives way to one that was never made, so that both come into use.
    auto held = [&](int b) {
        if (base_all[b].n < 0 or base_bits[b].size() != BASE_BITS/64) return -1;
        int m = 0;
        for (int i = 0; i < nid; ++i) m += int((base_bits[b][bit[i] >> 6] >> (bit[i] & 63)) & 1);
        return m;
    };
    int use = base_last;
    if (base_all[use].n >= 0) {
        const int m = held(use);
        if (base_all[use].n != nid or m < nid) {
            const int other = 1 - use;
            if (base_all[other].n < 0 or held(other) > m) use = other;
        }
    }
    // Of that list, only the pairs that can be an edge are kept, in its order: they are all that is read from here
    // on, on the device too, which tests the pairs again, and the margin is for the rounding of the distance there.
    const bool same = update_neighbor_list(base_all[use], nid, xu.data(), cells, pbc, mace.r_cut + skin,
                                           mace.r_cut + 1e-4);
    if (not same) {
        base_bits[use].assign(BASE_BITS/64, 0);
        for (int i = 0; i < nid; ++i) base_bits[use][bit[i] >> 6] |= std::uint64_t(1) << (bit[i] & 63);
    }
    base_last = use;
    const NeighborList& nl_all = base_all[use].nl;

    // key1[a] is the signature of atom a with the atoms it can have an edge to in its structure, key2[a] that of
    // key1[a] with the key1 of those atoms: the first layer gives one set of features to the atoms with one key1,
    // in whichever structure and launch, and the model one energy to the atoms with one key2. An atom is signed by
    // its element and position, a pair by its other atom and its shift, and all of them by the cell.
    Sig128 seed{0x243F6A8885A308D3ull, 0x13198A2E03707344ull};
    {
        unsigned long long w[9];
        std::memcpy(w, cells, sizeof(w));
        for (int d = 0; d < 9; ++d) seed = sig_join(seed, {w[d], w[d]});
        const unsigned long long p = pbc[0] + 2*pbc[1] + 4*pbc[2];
        seed = sig_join(seed, {p, p});
    }
    std::vector<Sig128> sig_atom(nid);
    for (int i = 0; i < nid; ++i) {
        unsigned long long w[3];
        std::memcpy(w, xu.data() + 3*(size_t)i, sizeof(w));
        const unsigned long long t = el0[atom_of[i]];
        sig_atom[i] = sig_join(seed, {t, t});
        for (int d = 0; d < 3; ++d) sig_atom[i] = sig_join(sig_atom[i], {w[d], w[d]});
    }
    // Most atoms have only the atoms that every structure has around them, and one key for all their copies:
    // plain[a] says so of key1[a] (bit 0) and of key2[a] (bit 1), and such atoms go by their distinct atom below.
    // The keys follow from the list, the signatures of the distinct atoms and the atoms of every structure: where
    // the launch before had the same of all three, they are the ones it left.
    bool again = same and sums_all.valid and sums_all.sig.size() == sig_atom.size() and key_id == id
                 and int(key_first.size()) == count + 1;
    for (int s = 0; again and s <= count; ++s) again = key_first[s] == first[s] - base;
    for (int i = 0; again and i < nid; ++i) again = sums_all.sig[i] == sig_atom[i];
    if (not again) {
        // nothing is kept until all of it is
        key_id.clear();
        key1.resize(n);
        key2.resize(n);
        plain.resize(n);
        structure_signatures(nl_all, count, first, nid, id.data(), at.data(), sig_atom.data(), key1.data(),
                             key2.data(), plain.data(), &sums_all);
        key_first.resize(count + 1);
        for (int s = 0; s <= count; ++s) key_first[s] = first[s] - base;
        key_id = id;
    }

    // the nodes of the second layer: one atom for every key2 whose energy is not kept. node_v[a] is the node that
    // gives the energy of atom a, or -1 with the energy in kept[a], and keep[q] whether the energy of node q is to
    // be kept. The first atom with the plain key2 of its distinct atom stands for the others. The atoms without one
    // are looked up, and their energies kept, for as long as that finds any: after IDLE_LAUNCHES launches in a row
    // without one found (a cell that the surroundings of a moved atom fill), only one in KEEP_SAMPLE is.
    const bool cold = idle >= IDLE_LAUNCHES;
    long asked = 0;
    long found = 0;
    long passed = 0;
    std::vector<int> node_v(n, -1), atoms_v, plain_first(nid, -1);
    std::vector<double> kept(n, 0.0);
    std::vector<char> keep;
    SigIndex index(n);
    for (int a = 0; a < n; ++a) {
        if (not cold and a + AHEAD < n) {
            energies_new.prefetch(key2[a + AHEAD]);
            energies_old.prefetch(key2[a + AHEAD]);
        }
        const bool plain2 = (plain[a] & 2) != 0;
        if (plain2) {
            int& b = plain_first[id[a]];
            if (b >= 0) {
                node_v[a] = node_v[b];
                kept[a] = kept[b];
                continue;
            }
            b = a;
        }
        const bool ask = plain2 or not cold or passed++ % KEEP_SAMPLE == 0;
        if (ask) {
            const double* e = energies_new.find(key2[a]);
            if (not e) {
                e = energies_old.find(key2[a]);
                if (e) energies_new.emplace(key2[a], *e);
            }
            if (not plain2) {
                ++asked;
                if (e) ++found;
            }
            if (e) {
                kept[a] = *e;
                continue;
            }
        }
        const int next = int(atoms_v.size());
        const int q = plain2 ? next : index.emplace(key2[a], next).first;
        if (q == next) {
            atoms_v.push_back(a);
            keep.push_back(ask);
        }
        node_v[a] = q;
    }
    const int N2 = int(atoms_v.size());
    if (N2 == 0) {
        // every energy is kept: nothing is set up, and nothing launched
        if (found > 0) idle = 0;
        else if (asked > 0 and idle < IDLE_LAUNCHES) ++idle;
        for (int a = 0; a < n; ++a) energy[owner[a]] += kept[a];
        return 1;
    }

    // these nodes read their own features and those of the atoms they can have an edge to: class_of[a] is the class
    // of such an atom a, one for every key1, and stands[f] the atom that stands for class f. E2 bounds their edges.
    // unread[s] counts the atoms of structure s that have no class yet.
    std::vector<int> class_of(n, -1), stands, plain_class(nid, -1), unread(count);
    for (int s = 0; s < count; ++s) unread[s] = first[s + 1] - first[s];
    SigIndex classes(n);
    auto read = [&](int b) {
        if (class_of[b] >= 0) return;
        --unread[owner[b]];
        if (plain[b] & 1) {
            // the first atom with the plain key1 of its distinct atom stands for the others
            int& f = plain_class[id[b]];
            if (f < 0) {
                f = int(stands.size());
                stands.push_back(b);
            }
            class_of[b] = f;
            return;
        }
        const auto seen = classes.emplace(key1[b], int(stands.size()));
        if (seen.second) stands.push_back(b);
        class_of[b] = seen.first;
    };
    long E1 = 0;
    long E2 = 0;
    for (int q = 0; q < N2; ++q) {
        const int a = atoms_v[q];
        E2 += nl_all.start[id[a] + 1] - nl_all.start[id[a]];
        // a structure whose atoms all have their class has nothing left to read: where the nodes are most of its
        // atoms, that is so after the first few of them
        if (unread[owner[a]] == 0) continue;
        const int* in = at.data() + (size_t)owner[a]*nid;
        read(a);
        for (int c = nl_all.start[id[a]]; c < nl_all.start[id[a] + 1]; ++c)
            if (in[nl_all.j[c]] >= 0) read(in[nl_all.j[c]]);
    }
    const int NF = int(stands.size());

    if (pool_cap == 0)
        with_preset(mace.num_channels, mace.L_max, mace.num_channels_node, [&](auto s) {
            using Sh = decltype(s);
            const size_t h1 = (size_t)Sh::num_LM*Sh::C;
            const size_t m0 = (size_t)Sh::CN;
            const size_t fit = POOL_BYTES/((h1 + m0)*sizeof(Precision));
            const size_t cap = std::min<size_t>(std::max<size_t>(fit, BATCH_NODES), POOL_SLOTS);
            pool_H1.reserve(cap*h1);
            pool_M0.reserve(cap*m0);
            pool_cap = int(cap);
        });
    // slot_of[f]: the slot with the features of class f. The classes without one are the nodes of the first layer
    // and take the next free slots; when these run out, all slots are given up and every class is computed.
    std::vector<int> slot_of(NF, -1);
    int N1 = 0;
    for (int f = 0; f < NF; ++f) {
        if (f + AHEAD < NF) slots.prefetch(key1[stands[f + AHEAD]]);
        slot_of[f] = slots.find(key1[stands[f]]);
        if (slot_of[f] < 0) ++N1;
    }
    if (pool_used + N1 > pool_cap) {
        slots.clear();
        pool_used = 0;
        std::fill(slot_of.begin(), slot_of.end(), -1);
        N1 = NF;
    }
    if (N1 > pool_cap) return -1;
    // the nodes of the first layer by element, as upload_graph has them; to[k] is the slot of node k
    const int T = mace.num_elements;
    std::vector<int> begin(T + 1, 0);
    for (int f = 0; f < NF; ++f)
        if (slot_of[f] < 0) ++begin[el0[stands[f]] + 1];
    mace.segments.clear();
    for (int t = 0; t < T; ++t) {
        begin[t + 1] += begin[t];
        if (begin[t + 1] > begin[t]) mace.segments.push_back({begin[t], begin[t + 1], t});
    }
    std::vector<int> atoms_u(N1), elems_u(N1), to(N1), elems_v(N2);
    for (int f = 0; f < NF; ++f) {
        if (slot_of[f] >= 0) continue;
        const int a = stands[f];
        const int k = begin[el0[a]]++;
        atoms_u[k] = a;
        elems_u[k] = el0[a];
        to[k] = slot_of[f] = pool_used + k;
        E1 += nl_all.start[id[a] + 1] - nl_all.start[id[a]];
    }
    // the second layer has the features in the rows of its N2 nodes and, after them, in one row for every class,
    // which the edges point to; from[r] is the slot whose features row r takes
    std::vector<int> rows(n, 0), from(N2 + NF);
    for (int a = 0; a < n; ++a)
        if (class_of[a] >= 0) rows[a] = N2 + class_of[a];
    for (int q = 0; q < N2; ++q) {
        elems_v[q] = el0[atoms_v[q]];
        from[q] = slot_of[class_of[atoms_v[q]]];
    }
    for (int f = 0; f < NF; ++f) from[N2 + f] = slot_of[f];

    // nothing is launched if every energy is kept
    if (N2 > 0) {
        // one wait for all the uploads
        mace.atom_of_node.queue(atoms_u, mace.stream);
        mace.elem.queue(elems_u, mace.stream);
        slot_to.queue(to, mace.stream);
        atom_v.queue(atoms_v, mace.stream);
        elem_v.queue(elems_v, mace.stream);
        row_from.queue(from, mace.stream);
        mace.row_of_atom.queue(rows, mace.stream);
        mace.elem_all.queue(el0, mace.stream);
        atom_id.queue(id, mace.stream);
        atom_at.queue(at, mace.stream);
        atom_so.queue(reach, mace.stream);
        nl_first.queue(nl_all.start, mace.stream);
        nl_j.queue(nl_all.j, mace.stream);
        nl_S.queue(nl_all.S, mace.stream);
        CHECK(cudaStreamSynchronize(mace.stream));
        xd.reserve(3*(size_t)n);
        fd.reserve(3*(size_t)n);
        celld.reserve(9);
        // buffers for the larger of the two sets of nodes, and the rows of the second layer for the features
        mace.N = std::max(N1, N2);
        mace.NR = N2 + NF;
        mace.reserve(std::max<long>(std::max(E1, E2), 1));
        CHECK(cudaStreamSynchronize(mace.stream));

        node_energy.resize(N2);
        with_preset(mace.num_channels, mace.L_max, mace.num_channels_node, [&](auto s) {
            this->template forward_shared<decltype(s)>(N1, N2, N2 + NF, n, x, cells);
        });
        if (*mace.err & ERR_SHORT) {
            *mace.err = 0;
            return 0;
        }
        // kept from here on, and nothing of a launch that had a pair closer than r_min: an atom of such a pair has
        // no energy kept, is a node of the second layer in every launch and raises the flag there
        for (int f = 0; f < NF; ++f)
            if (slot_of[f] >= pool_used) slots.emplace(key1[stands[f]], slot_of[f]);
        pool_used += N1;
        for (int q = 0; q < N2; ++q)
            if (keep[q]) energies_new.emplace(key2[atoms_v[q]], node_energy[q]);
        if (energies_new.size() > KEPT_ENERGIES) {
            energies_old.swap(energies_new);
            energies_new.clear();
        }
    }
    if (found > 0) idle = 0;
    else if (asked > 0 and idle < IDLE_LAUNCHES) ++idle;
    for (int a = 0; a < n; ++a) energy[owner[a]] += node_v[a] >= 0 ? node_energy[node_v[a]] : kept[a];
    return 1;
}

template <class Precision, bool mixed>
template <class Sh>
void MACEFoundationCUDA<Precision, mixed>::forward_shape(int n, const double* x, const double* cell)
{
    CHECK(cudaMemcpyAsync(xd, x, 3*(size_t)n*sizeof(double), cudaMemcpyHostToDevice, mace.stream));
    CHECK(cudaMemcpyAsync(celld, cell, 9*sizeof(double), cudaMemcpyHostToDevice, mace.stream));

    const Model<Precision> M = mace.model();
    const Graph<Precision> G = mace.graph();
    const Atoms A{xd, celld, nl_first, nl_j, nl_S, fd};

    // E_i is complete after the readouts: the reverse passes, the forces and the virial are left out
    compute_edges(M, G, A);
    mace.template compute_first_layer<Sh>(M, G);
    mace.template compute_second_layer<Sh>(M, G);
    mace.template compute_readouts<Sh>(M, G);
    CHECK(cudaMemcpyAsync(node_energy.data(), mace.node_energies, (size_t)n*sizeof(double), cudaMemcpyDeviceToHost,
                          mace.stream));
    CHECK(cudaStreamSynchronize(mace.stream));
}

// forward_shape with the layers on their own nodes, as energies_of_similar has set them up: the first layer on N1
// nodes, whose features go to their slots, the second layer and the readouts on N2 nodes that take the features in
// their NR rows from the slots; n atoms at x
template <class Precision, bool mixed>
template <class Sh>
void MACEFoundationCUDA<Precision, mixed>::forward_shared(int N1, int N2, int NR, int n, const double* x,
                                                          const double* cell)
{
    CHECK(cudaMemcpyAsync(xd, x, 3*(size_t)n*sizeof(double), cudaMemcpyHostToDevice, mace.stream));
    CHECK(cudaMemcpyAsync(celld, cell, 9*sizeof(double), cudaMemcpyHostToDevice, mace.stream));

    const Model<Precision> M = mace.model();
    const Atoms A{xd, celld, nl_first, nl_j, nl_S, fd, atom_id, atom_at, atom_so};

    // the launches take their sizes from mace.N, mace.NR and mace.segments
    if (N1 > 0) {
        mace.N = N1;
        mace.NR = N1;
        const Graph<Precision> G1 = mace.graph();
        compute_edges(M, G1, A);
        mace.template compute_first_layer<Sh>(M, G1);
        k_keep<<<blocks((long)N1*Sh::C, 256), 256, 0, mace.stream>>>(G1.H1, N1, pool_H1.p, slot_to.p, N1,
                                                                     Sh::num_LM, Sh::C);
        // the readouts take M0 for l = 0 only
        k_keep<<<blocks((long)N1*Sh::CN, 256), 256, 0, mace.stream>>>(G1.M0, N1, pool_M0.p, slot_to.p, N1, 1, Sh::CN);
    }

    // M0 and H1 of the second layer's nodes go to the buffers of their adjoints, which no forward pass reads
    mace.N = N2;
    mace.NR = NR;
    Graph<Precision> G2 = mace.graph();
    G2.atom = atom_v;
    G2.elem = elem_v;
    G2.H1 = mace.H1_adj;
    G2.H1_adj = mace.H1;
    G2.M0 = mace.M0_adj;
    G2.M0_adj = mace.M0;
    k_take<<<blocks((long)NR*Sh::C, 256), 256, 0, mace.stream>>>(pool_H1.p, G2.H1, NR, row_from.p, NR, Sh::num_LM,
                                                                 Sh::C);
    k_take<<<blocks((long)N2*Sh::CN, 256), 256, 0, mace.stream>>>(pool_M0.p, G2.M0, N2, row_from.p, N2, 1, Sh::CN);
    compute_edges(M, G2, A);
    mace.template compute_second_layer<Sh>(M, G2);
    mace.template compute_readouts<Sh>(M, G2);
    CHECK(cudaMemcpyAsync(node_energy.data(), mace.node_energies, (size_t)N2*sizeof(double), cudaMemcpyDeviceToHost,
                          mace.stream));
    CHECK(cudaStreamSynchronize(mace.stream));
}

template <class Precision, bool mixed>
template <class Sh>
double MACEFoundationCUDA<Precision, mixed>::compute_shape(int n, const double* x, const double* cell, double* forces,
                                                           double* virial, double* energies)
{
    CHECK(cudaMemcpyAsync(xd, x, 3*(size_t)n*sizeof(double), cudaMemcpyHostToDevice, mace.stream));
    CHECK(cudaMemcpyAsync(celld, cell, 9*sizeof(double), cudaMemcpyHostToDevice, mace.stream));

    const Model<Precision> M = mace.model();
    const Graph<Precision> G = mace.graph();
    const Atoms A{xd, celld, nl_first, nl_j, nl_S, fd};

    std::vector<const void*> key = {(const void*)(long)mace.N, A.x, A.cell, A.first, A.j, A.S, A.f,
        G.atom, G.elem, G.row_of_atom, G.count, G.start, G.seg, G.elem_all, G.geometry, G.neigh_indices, G.row_pair,
        G.edge_forces, G.Phi0, G.A0, G.M0, G.H1,
        G.Phi1, G.A1, G.H1_adj, G.A1_adj, G.dPhi1, G.M0_adj, G.A0_adj, G.Phi0_adj, G.s0, G.s1, G.dot0, G.dot1,
        G.node_energies, mace.scan_storage.p, G.X0, G.X1, G.Tg, G.T_adj, G.X_adj, G.B1, G.B1_adj, G.M0s_adj,
        G.M1, G.M1_adj};
    for (const auto& [b, e, t] : mace.segments)
        key.insert(key.end(), {(const void*)(long)b, (const void*)(long)e, (const void*)(long)t});
    // a graph is instantiated for a key that comes a second time in a row; the first time (other atoms, moved
    // buffers) the passes are launched as they are
    const bool capture = key != captured and key == seen;
    if (capture or key == captured) compute_node_energies_forces<Sh>(M, G, A, capture);
    else passes<Sh>(M, G, A);
    if (capture) captured = key;
    seen = key;

    CHECK(cudaMemsetAsync(mace.outputs, 0, 7*sizeof(double), mace.stream));
    k_outputs<<<blocks(mace.N, WARPS), 32*WARPS, 0, mace.stream>>>(G, energies ? eatom.p : nullptr, mace.outputs);
    double out[7];
    CHECK(cudaMemcpyAsync(out, mace.outputs, sizeof(out), cudaMemcpyDeviceToHost, mace.stream));
    CHECK(cudaMemcpyAsync(forces, A.f, 3*(size_t)n*sizeof(double), cudaMemcpyDeviceToHost, mace.stream));
    if (energies)
        CHECK(cudaMemcpyAsync(energies, eatom, (size_t)n*sizeof(double), cudaMemcpyDeviceToHost, mace.stream));
    CHECK(cudaStreamSynchronize(mace.stream));
    if (*mace.err & ERR_SHORT) {
        *mace.err = 0;
        throw std::runtime_error("MACEFoundation: a pair is closer than the model's r_min");
    }
    std::copy(out + 1, out + 7, virial);
    return out[0];
}

template <class Precision, bool mixed>
template <class Sh>
void MACEFoundationCUDA<Precision, mixed>::compute_node_energies_forces(
    const Model<Precision>& M, const Graph<Precision>& G, const Atoms& A, bool capture)
{
    // E = \sum_i E_i,  \mathbf{r}_{ij} = \mathbf{x}_j - \mathbf{x}_i,  \mathbf{F}_{ij} = -\partial E / \partial \mathbf{r}_{ij},  \bar{X} = \partial E / \partial X
    if (capture) {
        if (graph) CHECK(cudaGraphExecDestroy(graph));
        cudaGraph_t g;
        CHECK(cudaStreamBeginCapture(mace.stream, cudaStreamCaptureModeThreadLocal));
        passes<Sh>(M, G, A);
        CHECK(cudaStreamEndCapture(mace.stream, &g));
        CHECK(cudaGraphInstantiate(&graph, g, 0));
        CHECK(cudaGraphDestroy(g));
    }
    CHECK(cudaGraphLaunch(graph, mace.stream));
}

template <class Precision, bool mixed>
template <class Sh>
void MACEFoundationCUDA<Precision, mixed>::passes(const Model<Precision>& M, const Graph<Precision>& G,
                                                  const Atoms& A)
{
    compute_edges(M, G, A);
    mace.template compute_first_layer<Sh>(M, G);
    mace.template compute_second_layer<Sh>(M, G);
    mace.template compute_readouts<Sh>(M, G);
    mace.template reverse_second_layer<Sh>(M, G);
    mace.template reverse_first_layer<Sh>(M, G);
    compute_forces(M, G, A);
}

template <class Precision, bool mixed>
void MACEFoundationCUDA<Precision, mixed>::compute_edges(const Model<Precision>& M,
                                                         const Graph<Precision>& G, const Atoms& A)
{
    // neighbor list
    // A0 scaling
    // s^{(0)}_i = 1 + \sum_j \rho^{(0)}_{a_ia_j}(r_{ij}),  \tilde{A}^{(0)}_{i,klm} = A^{(0)}_{i,klm} / s^{(0)}_i
    const size_t shared = WARPS*mace.num_elements*sizeof(int);
    k_count<<<blocks(mace.N, WARPS), 32*WARPS, shared, mace.stream>>>(M, G, A);
    size_t bytes = mace.scan_bytes;
    CHECK(cub::DeviceScan::ExclusiveSum(mace.scan_storage.p, bytes, G.count, G.start, mace.N + 1, mace.stream));
    k_fill<<<blocks(mace.N, WARPS), 32*WARPS, shared, mace.stream>>>(M, G, A);
}

template <class Precision, bool mixed>
void MACEFoundationCUDA<Precision, mixed>::compute_forces(const Model<Precision>& M,
                                                          const Graph<Precision>& G, const Atoms& A)
{
    // A1 scaling
    // \mathbf{F}_{ij} += \partial_r \rho^{(1)}_{a_ia_j}(r_{ij}) \hat{\mathbf{r}}_{ij} d^{(1)}_i
    // A0 scaling
    // \mathbf{F}_{ij} += \partial_r \rho^{(0)}_{a_ia_j}(r_{ij}) \hat{\mathbf{r}}_{ij} d^{(0)}_i
    // forces
    CHECK(cudaMemsetAsync(A.f, 0, 3*(size_t)mace.N*sizeof(double), mace.stream));
    k_forces<<<blocks(mace.N, WARPS), 32*WARPS, 0, mace.stream>>>(M, G, A);
}

}  // namespace

std::unique_ptr<Evaluator> mace_foundation_cuda(const std::string& file, const std::string& dtype, double skin)
{
    if (dtype == "float32-mixed") return std::make_unique<MACEFoundationCUDA<float, true>>(file, skin);
    if (dtype == "float32") return std::make_unique<MACEFoundationCUDA<float, false>>(file, skin);
    return std::make_unique<MACEFoundationCUDA<double, false>>(file, skin);
}
