// Composes the cases that tests/golden/openfst_special.py writes to standard
// input with OpenFst's SigmaMatcher, RhoMatcher, or PhiMatcher (over a
// SortedMatcher) under the sequence filter, in the log semiring, and writes
// each case back with OpenFst's composition (every state reachable from the
// start, not trimmed) appended.
//
// Input, one record per line:
//     case <id> <sigma|rho|phi> <label> <left|right> <auto|always|never> <phi_loop>
//     machine <left|right> <num_states> <start>
//     final <state> <weight>
//     arc <src> <ilabel> <olabel> <weight> <dst>
//     end
// Output: the same records, and before `end`
//     result <num_states> <start> <error>
//     rfinal <state> <weight>
//     rarc <src> <ilabel> <olabel> <weight> <dst>

#include <fst/fstlib.h>

#include <cstdio>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

using fst::LogArc;
using Arc = LogArc;
using Weight = Arc::Weight;
using Fst = fst::Fst<Arc>;
using VFst = fst::VectorFst<Arc>;
using Sorted = fst::SortedMatcher<Fst>;

struct Case {
  std::string head;
  std::string kind;
  int64_t label = 0;
  bool right = true;
  fst::MatcherRewriteMode rewrite = fst::MATCHER_REWRITE_AUTO;
  bool phi_loop = true;
  std::vector<std::string> lines;
  VFst machines[2];
};

template <class M>
VFst ComposeWith(const VFst &a, const VFst &b, M *m1, M *m2, bool *error) {
  fst::ComposeFstOptions<Arc, M> opts;
  opts.gc_limit = 0;
  opts.matcher1 = m1;
  opts.matcher2 = m2;
  fst::ComposeFst<Arc> c(a, b, opts);
  VFst out(c);
  *error = c.Properties(fst::kError, false) != 0 ||
           out.Properties(fst::kError, false) != 0;
  return out;
}

VFst Compose(const Case &k, bool *error) {
  VFst a = k.machines[0];
  VFst b = k.machines[1];
  // The matched machine must be sorted on the shared tape.
  if (k.right) {
    fst::ArcSort(&b, fst::ILabelCompare<Arc>());
  } else {
    fst::ArcSort(&a, fst::OLabelCompare<Arc>());
  }
  const auto t1 = k.right ? fst::MATCH_NONE : fst::MATCH_OUTPUT;
  const auto t2 = k.right ? fst::MATCH_INPUT : fst::MATCH_NONE;
  const int64_t l1 = k.right ? fst::kNoLabel : k.label;
  const int64_t l2 = k.right ? k.label : fst::kNoLabel;
  if (k.kind == "sigma") {
    using M = fst::SigmaMatcher<Sorted>;
    return ComposeWith(a, b, new M(a, t1, l1, k.rewrite),
                       new M(b, t2, l2, k.rewrite), error);
  }
  if (k.kind == "rho") {
    using M = fst::RhoMatcher<Sorted>;
    return ComposeWith(a, b, new M(a, t1, l1, k.rewrite),
                       new M(b, t2, l2, k.rewrite), error);
  }
  using M = fst::PhiMatcher<Sorted>;
  return ComposeWith(a, b, new M(a, t1, l1, k.phi_loop, k.rewrite),
                     new M(b, t2, l2, k.phi_loop, k.rewrite), error);
}

void Emit(const Case &k) {
  bool error = false;
  VFst c = Compose(k, &error);
  std::cout << k.head << "\n";
  for (const auto &l : k.lines) std::cout << l << "\n";
  std::cout << "result " << c.NumStates() << " " << c.Start() << " "
            << (error ? 1 : 0) << "\n";
  char buf[64];
  for (int s = 0; s < c.NumStates(); ++s) {
    const Weight f = c.Final(s);
    if (f != Weight::Zero()) {
      std::snprintf(buf, sizeof buf, "%.17g", f.Value());
      std::cout << "rfinal " << s << " " << buf << "\n";
    }
    for (fst::ArcIterator<VFst> it(c, s); !it.Done(); it.Next()) {
      const Arc &a = it.Value();
      std::snprintf(buf, sizeof buf, "%.17g", a.weight.Value());
      std::cout << "rarc " << s << " " << a.ilabel << " " << a.olabel << " "
                << buf << " " << a.nextstate << "\n";
    }
  }
  std::cout << "end\n";
}

}  // namespace

int main() {
  std::string line;
  Case k;
  int current = -1;
  while (std::getline(std::cin, line)) {
    std::istringstream in(line);
    std::string tag;
    in >> tag;
    if (tag == "case") {
      k = Case();
      k.head = line;
      std::string id, side, rewrite;
      int loop = 1;
      in >> id >> k.kind >> k.label >> side >> rewrite >> loop;
      k.right = side == "right";
      k.rewrite = rewrite == "always"  ? fst::MATCHER_REWRITE_ALWAYS
                  : rewrite == "never" ? fst::MATCHER_REWRITE_NEVER
                                       : fst::MATCHER_REWRITE_AUTO;
      k.phi_loop = loop != 0;
      continue;
    }
    if (tag == "end") {
      Emit(k);
      continue;
    }
    k.lines.push_back(line);
    if (tag == "machine") {
      std::string which;
      int n = 0, start = 0;
      in >> which >> n >> start;
      current = which == "left" ? 0 : 1;
      for (int s = 0; s < n; ++s) k.machines[current].AddState();
      k.machines[current].SetStart(start);
    } else if (tag == "final") {
      int s;
      double w;
      in >> s >> w;
      k.machines[current].SetFinal(s, Weight(w));
    } else if (tag == "arc") {
      int s, d;
      int64_t i, o;
      double w;
      in >> s >> i >> o >> w >> d;
      k.machines[current].AddArc(s, Arc(i, o, Weight(w), d));
    }
  }
  return 0;
}
