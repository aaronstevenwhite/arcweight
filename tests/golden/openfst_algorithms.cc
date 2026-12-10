// Prints OpenFst's shortest distances of a machine with full precision, for
// tests/golden/openfst_algorithms.py (pywrapfst returns distances as weight
// strings of nine significant digits, which loses the bits of a log64 sum).
//
// Usage: openfst_algorithms <standard|log64> <delta> <path>
// where <path> is a binary vector FST of that arc type. Output, two lines:
//     dist <d(0)> <d(1)> ...
//     rdist <d(0)> <d(1)> ...
// the forward and the reverse shortest distances of every state, each
// printed with 17 significant digits (`inf` for the semiring zero).

#include <fst/fstlib.h>

#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

namespace {

template <class Arc>
void Print(const char *name, const std::vector<typename Arc::Weight> &d,
           size_t n) {
  std::printf("%s", name);
  for (size_t s = 0; s < n; ++s) {
    const auto w = s < d.size() ? d[s] : Arc::Weight::Zero();
    std::printf(" %.17g", static_cast<double>(w.Value()));
  }
  std::printf("\n");
}

template <class Arc>
int Run(const char *path, float delta) {
  std::unique_ptr<fst::VectorFst<Arc>> f(fst::VectorFst<Arc>::Read(path));
  if (!f) return 1;
  const size_t n = f->NumStates();
  std::vector<typename Arc::Weight> forward;
  std::vector<typename Arc::Weight> reverse;
  fst::ShortestDistance(*f, &forward, false, delta);
  fst::ShortestDistance(*f, &reverse, true, delta);
  Print<Arc>("dist", forward, n);
  Print<Arc>("rdist", reverse, n);
  return 0;
}

}  // namespace

int main(int argc, char **argv) {
  if (argc != 4) return 2;
  const std::string type = argv[1];
  const float delta = std::strtof(argv[2], nullptr);
  if (type == "standard") return Run<fst::StdArc>(argv[3], delta);
  if (type == "log64") return Run<fst::Log64Arc>(argv[3], delta);
  return 2;
}
