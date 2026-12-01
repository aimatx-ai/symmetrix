#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <utility>
#include <vector>

struct Evaluator {
    virtual ~Evaluator() = default;
    virtual double compute(int n, const double* x, const int* numbers, const double* cell, const bool* pbc,
                           double* forces, double* virial, double* energies) = 0;
    // Energies of nsys structures and nothing else. Structure s has the atoms first[s] .. first[s+1] - 1 of x and
    // numbers, the cell cells + 9*s and the flags pbc + 3*s. refused[s] is set, and energy[s] has no meaning, when
    // a pair of s is closer than the model's r_min. Here one compute() per structure, which throws for such a pair.
    virtual void compute_energies(int nsys, const int* first, const double* x, const int* numbers,
                                  const double* cells, const bool* pbc, double* energy, bool* refused)
    {
        std::vector<double> forces;
        double virial[6];
        for (int s = 0; s < nsys; ++s) {
            const int n = first[s + 1] - first[s];
            forces.resize(3*(size_t)n);
            energy[s] = compute(n, x + 3*(size_t)first[s], numbers + first[s], cells + 9*s, pbc + 3*s,
                                forces.data(), virial, nullptr);
            refused[s] = false;
        }
    }
    // Energy, forces and virial of nsys structures, given as for compute_energies: energy[s] and the six numbers at
    // virial + 6*s are what compute() gives for structure s alone, and forces has three numbers for every atom of x.
    // refused[s] is set, and nothing of s has a meaning, when s was not computed because a pair is closer than the
    // model's r_min, in s or in a structure computed with it. Here one compute() per structure, which throws for
    // such a pair.
    virtual void compute_batch(int nsys, const int* first, const double* x, const int* numbers, const double* cells,
                               const bool* pbc, double* energy, double* forces, double* virial, bool* refused)
    {
        for (int s = 0; s < nsys; ++s) {
            energy[s] = compute(first[s + 1] - first[s], x + 3*(size_t)first[s], numbers + first[s], cells + 9*s,
                                pbc + 3*s, forces + 3*(size_t)first[s], virial + 6*s, nullptr);
            refused[s] = false;
        }
    }
    // compute_batch with the results left on the device, for a GPU evaluator: the energies [nsys], forces [n][3]
    // and 3x3 stresses [nsys][3][3] (-virial/volume, volumes[s] the volume of structure s, zero for a structure
    // that is not periodic in all directions), in float when single and in double otherwise, are written to the
    // device memory at energy, forces and stress, after the work queued on the CUDA stream stream so far, and the
    // work queued on that stream from the return on waits for them. 1 if so; 0 if a pair is closer than the model's
    // r_min (nothing is written: compute_batch says which structure); -1 if the call is not served this way (the
    // caller uses compute_batch). Here never served.
    virtual int compute_batch_device(int nsys, const int* first, const double* x, const int* numbers,
                                     const double* cells, const bool* pbc, const double* volumes, void* energy,
                                     void* forces, void* stress, bool single, void* stream)
    {
        return -1;
    }
};

std::unique_ptr<Evaluator> mace_foundation_cpu(const std::string& file, const std::string& dtype, double skin);
std::unique_ptr<Evaluator> mace_foundation_cuda(const std::string& file, const std::string& dtype, double skin);

namespace mace_foundation {

struct NeighborList { std::vector<int> start, j, S; };
void neighbor_list(int n, const double* x, const double* cell, const bool* pbc, double cutoff, NeighborList& nl);
// The lists of count structures as one: structure s has the atoms first[s] .. first[s+1] - 1 of x, the cell
// cells + 9*s and the flags pbc + 3*s. Atoms are numbered from first[0], and no pair joins two structures.
void neighbor_lists(int count, const int* first, const double* x, const double* cells, const bool* pbc,
                    double cutoff, NeighborList& nl);
// The lists of n atoms that are copies of the nid atoms of the list all: atom a is the copy of atom id[a] in
// structure owner[a], and at[owner[a]*nid + i] is the copy of atom i in that structure, or -1. A pair of all is kept
// where both of its atoms have a copy in the structure, so no pair joins two structures.
void split_neighbor_list(const NeighborList& all, int n, int nid, const int* id, const int* owner, const int* at,
                         NeighborList& nl);

// A list kept from one call to the next, for sets of atoms of which most stay where they are: nl is the list of the
// n atoms at x, and offset has, for every pair, the number of the offset of bins at which neighbor_list finds it.
// next and next_offset are the vectors that the list of the next call is written to.
struct NeighborBase {
    int n = -1;
    double cutoff = 0;
    double keep = 0;
    bool pbc[3] = {false, false, false};
    int nb[3] = {0, 0, 0};
    int reach[3] = {0, 0, 0};
    std::vector<double> x, cell;
    NeighborList nl;
    std::vector<int> offset;
    NeighborList next;
    std::vector<int> next_offset;
};
// Makes base.nl what neighbor_list gives for the n atoms at x, every pair of it and in the same order. In a cell
// periodic in all directions, the atoms that base has at the same position (bit for bit) keep their pairs with each
// other, and only the others are searched; all are when more than a quarter are new, or when the cell, the cutoff
// or the bins are not those of base. Returns whether the atoms are those of base one for one, with base.nl left as
// it is. With keep between 0 and cutoff, base.nl has only the pairs of that list that are closer than keep, in the
// order they have there.
bool update_neighbor_list(NeighborBase& base, int n, const double* x, const double* cell, const bool* pbc,
                          double cutoff, double keep = 0);


// A signature of 128 bits, to tell apart what the atoms of several structures have around them.
struct Sig128 { unsigned long long a, b; };
inline bool operator==(const Sig128& x, const Sig128& y) { return x.a == y.a and x.b == y.b; }
inline bool operator<(const Sig128& x, const Sig128& y) { return x.a != y.a ? x.a < y.a : x.b < y.b; }
// The signature of x followed by y; the two halves are mixed by different functions.
inline Sig128 sig_join(const Sig128& x, const Sig128& y)
{
    unsigned long long a = (x.a ^ y.a)*0x9E3779B97F4A7C15ull;
    a = (a ^ (a >> 32))*0xD6E8FEB86659FD93ull;
    unsigned long long b = (x.b + ((y.b << 31) | (y.b >> 33)))*0xC2B2AE3D27D4EB4Full;
    b = (b ^ (b >> 29))*0x94D049BB133111EBull;
    return {a ^ (a >> 32), b ^ (b >> 31)};
}
// For n atoms that are copies of the nid atoms of the list all (id, owner and at as in split_neighbor_list), the
// signature out[a] of what atom a has around it in its structure: self[a] joined with the sum, over the pairs c of
// its atom in all that have use[c] set and whose other atom has a copy b in the structure, of pair[c], or of
// inner[b] joined with pair[c] if inner is given. The sum does not depend on the order of the pairs.
void neighborhood_signatures(const NeighborList& all, const char* use, int n, int nid, const int* id,
                             const int* owner, const int* at, const Sig128* self, const Sig128* pair,
                             const Sig128* inner, Sig128* out);
// The same for the atoms of count structures, without a visit to every pair of every atom: structure s has the atoms
// first[s] - first[0] .. first[s+1] - first[0] - 1, and at[s*nid + i] is its copy of atom i, or -1. all must have
// every pair from both of its atoms, with opposite shifts. key1[a] is sig[id[a]] joined with the sum, over the pairs
// of the atom of a whose other atom has a copy in the structure, of the sig of that atom joined with the shift;
// key2[a] is key1[a] joined with the sum of the key1 of those copies. What the atoms that every structure has give
// to the sums is added up once for every atom of all, and a structure adds what its other atoms give and what they
// change. plain[a] has bit 0 set if key1[a] is the one its atom has with only the atoms of every structure around
// it, and bit 1 if key2[a] is: such keys are the same for all the copies of an atom.
// What is added up once for every atom of all can be kept from one call to the next in sums, for calls whose lists
// have one cutoff: the atoms that every structure had, the signatures, and for every atom the two sums with the keys
// they give. These sums are over the atoms that every structure has alone, and the pairs of two atoms follow from
// where the two are: if those atoms are the ones of the call before, under the same numbers, an atom that the call
// before had under the same number with the same signature has the sums it had there, and only the others are
// added up. sig must then tell the atoms, the cell and its periodic directions apart.
struct CommonSums {
    bool valid = false;
    int ncommon = 0;
    std::vector<char> common;
    std::vector<Sig128> sig, sum1, k1, sum2, k2;
};
void structure_signatures(const NeighborList& all, int count, const int* first, int nid, const int* id,
                          const int* at, const Sig128* sig, Sig128* key1, Sig128* key2, char* plain,
                          CommonSums* sums = nullptr);

// The numbers given to signatures, for at most as many of them as it was made for. Its table is made when the
// first signature comes.
struct SigIndex {
    std::vector<Sig128> key;
    std::vector<int> value;
    size_t mask;
    explicit SigIndex(size_t most)
    {
        size_t size = 64;
        while (size < 2*most) size *= 2;
        mask = size - 1;
    }
    // the number of k, which is v if k had none, and whether it had none
    std::pair<int, bool> emplace(const Sig128& k, int v)
    {
        if (value.empty()) {
            key.resize(mask + 1);
            value.assign(mask + 1, -1);
        }
        for (size_t q = (size_t)(k.a ^ k.b) & mask;; q = (q + 1) & mask) {
            if (value[q] < 0) {
                key[q] = k;
                value[q] = v;
                return {v, true};
            }
            if (key[q] == k) return {value[q], false};
        }
    }
};

}  // namespace mace_foundation
