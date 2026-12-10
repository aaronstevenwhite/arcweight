//! Differential tests of the shared algorithms against OpenFst, read from
//! the golden file `tests/golden/openfst_algorithms.txt` (written by
//! `openfst_algorithms.py` through pynini).

use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap};

use arcweight::algorithms::distance::Direction;
use arcweight::algorithms::{
    ArcSortType, PRUNE_DELTA, PathSet, ProjectTape, PruneConfig, PushConfig, ReweightType,
    ShortestDistanceOptions, ShortestPathConfig, arc_sort, arc_sum, arc_unique, closure,
    closure_plus, concat, connect, determinize, difference, encode, intersect, invert, minimize,
    minimize_hopcroft, project, prune, push, push_labels, push_labels_to_final,
    remove_epsilons_with, reverse, reweight, shortest_distance_with, shortest_path, synchronize,
    topsort, union,
};
use arcweight::prelude::*;
use ordered_float::OrderedFloat;

const GOLDEN: &str = include_str!("../golden/openfst_algorithms.txt");

/// A machine as the golden file writes it: weights as `f64`, the start as
/// `None` for no start state.
#[derive(Clone, Debug, Default, PartialEq)]
struct Raw {
    num_states: usize,
    start: Option<usize>,
    finals: Vec<(usize, f64)>,
    arcs: Vec<(usize, u32, u32, f64, usize)>,
}

#[derive(Debug, Default)]
struct Case {
    algorithm: String,
    id: usize,
    semiring: String,
    params: Vec<String>,
    machines: BTreeMap<String, Raw>,
    flags: BTreeMap<String, i64>,
    /// OpenFst's encoding table: label to `(ilabel, olabel, weight)`.
    codes: BTreeMap<u32, (i64, i64, f64)>,
    /// OpenFst's best paths: weight, the state at which the path ends (or
    /// -1), and the indices of its arcs or the labels it reads.
    paths: Vec<(f64, i64, Vec<i64>)>,
}

impl Case {
    fn machine(&self, role: &str) -> &Raw {
        self.machines
            .get(role)
            .unwrap_or_else(|| panic!("case {} {} has no {role}", self.algorithm, self.id))
    }

    fn label(&self) -> String {
        format!(
            "{} {} {} {:?}",
            self.algorithm, self.id, self.semiring, self.params
        )
    }
}

fn parse() -> Vec<Case> {
    let mut cases = Vec::new();
    let mut cur = Case::default();
    let mut role = String::new();
    for line in GOLDEN.lines() {
        let f: Vec<&str> = line.split_whitespace().collect();
        let n = |i: usize| f[i].parse::<usize>().expect("an index");
        let w = |i: usize| f[i].parse::<f64>().expect("a weight");
        match f[0] {
            "case" => {
                cur.algorithm = f[1].to_string();
                cur.id = n(2);
                cur.semiring = f[3].to_string();
                cur.params = f[4..].iter().map(|s| s.to_string()).collect();
            }
            "machine" => {
                role = f[1].to_string();
                let start = f[3].parse::<i64>().expect("a start");
                cur.machines.insert(
                    role.clone(),
                    Raw {
                        num_states: n(2),
                        start: usize::try_from(start).ok(),
                        ..Raw::default()
                    },
                );
            }
            "final" => {
                let m = cur.machines.get_mut(&role).expect("a machine");
                m.finals.push((n(1), w(2)));
            }
            "arc" => {
                let m = cur.machines.get_mut(&role).expect("a machine");
                m.arcs.push((n(1), n(2) as u32, n(3) as u32, w(4), n(5)));
            }
            "path" => {
                let items = f[3..].iter().map(|x| x.parse().expect("an item")).collect();
                cur.paths
                    .push((w(1), f[2].parse().expect("an end state"), items));
            }
            "code" => {
                let label = |i: usize| f[i].parse::<i64>().expect("a label");
                cur.codes.insert(n(1) as u32, (label(2), label(3), w(4)));
            }
            "flag" => {
                cur.flags
                    .insert(f[1].to_string(), f[2].parse().expect("a flag"));
            }
            "end" => cases.push(std::mem::take(&mut cur)),
            other => panic!("unknown record {other}"),
        }
    }
    cases
}

fn cases(algorithm: &str) -> Vec<Case> {
    let found: Vec<Case> = parse()
        .into_iter()
        .filter(|c| c.algorithm == algorithm)
        .collect();
    assert!(!found.is_empty(), "no {algorithm} cases in the golden file");
    found
}

/// The weights of the two semirings the golden file uses, as `f64`.
trait GoldenWeight: Semiring + Copy {
    fn from_f64(v: f64) -> Self;
    fn to_f64(&self) -> f64;
}

impl GoldenWeight for TropicalWeight {
    fn from_f64(v: f64) -> Self {
        TropicalWeight::new(v as f32)
    }
    fn to_f64(&self) -> f64 {
        f64::from(*self.value())
    }
}

impl GoldenWeight for LogWeight {
    fn from_f64(v: f64) -> Self {
        LogWeight::new(v)
    }
    fn to_f64(&self) -> f64 {
        *self.value()
    }
}

fn build<W: GoldenWeight>(raw: &Raw) -> VectorFst<W> {
    let mut m = VectorFst::<W>::new();
    for _ in 0..raw.num_states {
        m.add_state();
    }
    if let Some(s) = raw.start {
        m.set_start(s as StateId);
    }
    for &(s, w) in &raw.finals {
        m.set_final(s as StateId, W::from_f64(w));
    }
    for &(s, i, o, w, d) in &raw.arcs {
        m.add_arc(s as StateId, Arc::new(i, o, W::from_f64(w), d as StateId));
    }
    m
}

fn raw<W: GoldenWeight, F: Fst<W>>(m: &F) -> Raw {
    let mut out = Raw {
        num_states: m.num_states(),
        start: m.start().map(|s| s as usize),
        ..Raw::default()
    };
    for s in 0..m.num_states() as StateId {
        if let Some(w) = m.final_weight(s) {
            if !Semiring::is_zero(w) {
                out.finals.push((s as usize, w.to_f64()));
            }
        }
        for a in m.arcs(s) {
            out.arcs.push((
                s as usize,
                a.ilabel,
                a.olabel,
                a.weight.to_f64(),
                a.nextstate as usize,
            ));
        }
    }
    out
}

/// How closely two weights must agree.
#[derive(Clone, Copy, Debug)]
enum Tolerance {
    /// Bit for bit (tropical machines with integer weights, where every sum
    /// and minimum is exact).
    Exact,
    /// Within `1e-9` relative to the larger magnitude, or absolutely when
    /// both are within `1e-9` of zero. Log-semiring sums are rounded, and
    /// ArcWeight and OpenFst add them in different orders, so two exact
    /// computations of one weight may differ in the last few bits; `1e-9`
    /// is about four million times the `f64` rounding error of one sum.
    LogSums,
    /// Within the given absolute bound: OpenFst's weighted determinization
    /// rounds every weight of a subset to a multiple of its `delta`
    /// (`Quantize`, `fst/determinize.h`), so each weight of its result may
    /// be off by up to `delta / 2` for each subset along the path.
    Quantized(f64),
}

impl Tolerance {
    fn of(semiring: &str) -> Self {
        match semiring {
            "tropical" => Tolerance::Exact,
            "log" => Tolerance::LogSums,
            other => panic!("unknown semiring {other}"),
        }
    }

    fn agree(self, a: f64, b: f64) -> bool {
        match self {
            Tolerance::Exact => a == b || (a.is_nan() && b.is_nan()),
            Tolerance::LogSums => {
                if a == b {
                    return true;
                }
                if !a.is_finite() || !b.is_finite() {
                    return false;
                }
                (a - b).abs() <= 1e-9 * a.abs().max(b.abs()).max(1.0)
            }
            Tolerance::Quantized(bound) => a == b || (a - b).abs() <= bound,
        }
    }
}

/// Whether `a` and `b` are the same machine: the same states in the same
/// order, the same final weights, and the same arcs leaving each state in
/// the same order.
fn identical(a: &Raw, b: &Raw, tol: Tolerance) -> bool {
    a.num_states == b.num_states
        && a.start == b.start
        && a.finals.len() == b.finals.len()
        && a.arcs.len() == b.arcs.len()
        && a.finals
            .iter()
            .zip(&b.finals)
            .all(|(x, y)| x.0 == y.0 && tol.agree(x.1, y.1))
        && a.arcs.iter().zip(&b.arcs).all(|(x, y)| {
            x.0 == y.0 && x.1 == y.1 && x.2 == y.2 && x.4 == y.4 && tol.agree(x.3, y.3)
        })
}

/// The arcs leaving each state of a machine, as `(ilabel, olabel, weight,
/// next)`.
type Out = Vec<Vec<(u32, u32, f64, usize)>>;

/// Whether `a` and `b` are the same machine up to a renumbering of the
/// states and an order of the arcs leaving each state: a bijection of the
/// states, found by search from the start states, that maps the start, the
/// final weights and the arcs (with their weights) of each onto the other's.
/// States neither machine reaches from its start are compared by count only.
fn isomorphic_raw(a: &Raw, b: &Raw, tol: Tolerance) -> bool {
    if a.num_states != b.num_states
        || a.arcs.len() != b.arcs.len()
        || a.finals.len() != b.finals.len()
    {
        return false;
    }
    let (Some(sa), Some(sb)) = (a.start, b.start) else {
        return a.start.is_none() && b.start.is_none();
    };
    let iso = Iso {
        out: [outgoing(a), outgoing(b)],
        finals: [final_weights(a), final_weights(b)],
        tol,
    };
    let mut map = [
        vec![usize::MAX; a.num_states],
        vec![usize::MAX; b.num_states],
    ];
    iso.extend(&mut map, vec![(sa, sb)])
}

fn outgoing(m: &Raw) -> Out {
    let mut v = vec![Vec::new(); m.num_states];
    for &(s, i, o, w, d) in &m.arcs {
        v[s].push((i, o, w, d));
    }
    v
}

fn final_weights(m: &Raw) -> Vec<Option<f64>> {
    let mut v = vec![None; m.num_states];
    for &(s, w) in &m.finals {
        v[s] = Some(w);
    }
    v
}

/// A backtracking search for an isomorphism.
struct Iso {
    out: [Out; 2],
    finals: [Vec<Option<f64>>; 2],
    tol: Tolerance,
}

impl Iso {
    /// Extends the partial bijection `map` (each machine's states to the
    /// other's) to every pair of `pending`, and from them to every state
    /// reached; restores `map` when it cannot.
    fn extend(&self, map: &mut [Vec<usize>; 2], mut pending: Vec<(usize, usize)>) -> bool {
        let Some((p, q)) = pending.pop() else {
            return true;
        };
        if map[0][p] != usize::MAX || map[1][q] != usize::MAX {
            return map[0][p] == q && map[1][q] == p && self.extend(map, pending);
        }
        let agree = match (self.finals[0][p], self.finals[1][q]) {
            (None, None) => true,
            (Some(x), Some(y)) => self.tol.agree(x, y),
            _ => false,
        };
        if !agree || self.out[0][p].len() != self.out[1][q].len() {
            return false;
        }
        map[0][p] = q;
        map[1][q] = p;
        let mut used = vec![false; self.out[1][q].len()];
        if self.match_arcs(map, &pending, p, q, 0, &mut used, &mut Vec::new()) {
            return true;
        }
        map[0][p] = usize::MAX;
        map[1][q] = usize::MAX;
        false
    }

    /// Matches arc `k` onward of state `p` with the unused arcs of state `q`,
    /// collecting the pairs of targets, then extends the bijection to them.
    #[allow(
        clippy::too_many_arguments,
        reason = "the state of a backtracking search"
    )]
    fn match_arcs(
        &self,
        map: &mut [Vec<usize>; 2],
        pending: &[(usize, usize)],
        p: usize,
        q: usize,
        k: usize,
        used: &mut [bool],
        targets: &mut Vec<(usize, usize)>,
    ) -> bool {
        if k == self.out[0][p].len() {
            let saved = map.clone();
            let mut next = pending.to_vec();
            next.extend(targets.iter().copied());
            if self.extend(map, next) {
                return true;
            }
            *map = saved;
            return false;
        }
        let (i, o, w, d) = self.out[0][p][k];
        for j in 0..self.out[1][q].len() {
            let (i2, o2, w2, d2) = self.out[1][q][j];
            let bound = (map[0][d] == usize::MAX || map[0][d] == d2)
                && (map[1][d2] == usize::MAX || map[1][d2] == d);
            if used[j] || i != i2 || o != o2 || !bound || !self.tol.agree(w, w2) {
                continue;
            }
            used[j] = true;
            targets.push((d, d2));
            if self.match_arcs(map, pending, p, q, k + 1, used, targets) {
                return true;
            }
            targets.pop();
            used[j] = false;
        }
        false
    }
}

/// The tropical relation of a machine restricted to pairs of strings of at
/// most `bound` symbols each: the least cost of each pair, by a
/// shortest-first search over (state, input, output) with non-negative
/// costs, so that epsilon cycles end the search too.
fn tropical_relation(m: &Raw, bound: usize) -> BTreeMap<(Vec<u32>, Vec<u32>), f64> {
    let mut rel = BTreeMap::new();
    let Some(start) = m.start else {
        return rel;
    };
    assert!(
        m.arcs.iter().all(|a| a.3 >= 0.0),
        "tropical_relation needs non-negative costs"
    );
    let out = outgoing(m);
    let finals = final_weights(m);
    type Key = (usize, Vec<u32>, Vec<u32>);
    let mut settled: BTreeMap<Key, f64> = BTreeMap::new();
    let mut heap = BinaryHeap::new();
    heap.push(Reverse((
        OrderedFloat(0.0),
        start,
        Vec::<u32>::new(),
        Vec::<u32>::new(),
    )));
    while let Some(Reverse((OrderedFloat(c), s, i, o))) = heap.pop() {
        let key = (s, i.clone(), o.clone());
        if settled.contains_key(&key) {
            continue;
        }
        settled.insert(key, c);
        if let Some(f) = finals[s] {
            let e = rel.entry((i.clone(), o.clone())).or_insert(f64::INFINITY);
            if c + f < *e {
                *e = c + f;
            }
        }
        for &(il, ol, w, d) in &out[s] {
            let mut ni = i.clone();
            let mut no = o.clone();
            if il != 0 {
                ni.push(il);
            }
            if ol != 0 {
                no.push(ol);
            }
            if ni.len() > bound || no.len() > bound {
                continue;
            }
            if !settled.contains_key(&(d, ni.clone(), no.clone())) {
                heap.push(Reverse((OrderedFloat(c + w), d, ni, no)));
            }
        }
    }
    rel.retain(|_, w| w.is_finite());
    rel
}

/// The log relation of an acyclic machine: the log sum of the weights of the
/// paths of each pair of strings, by enumeration. `None` when the machine
/// has a cycle reachable from its start.
fn log_relation(m: &Raw) -> Option<BTreeMap<(Vec<u32>, Vec<u32>), f64>> {
    let mut rel = BTreeMap::new();
    let Some(start) = m.start else {
        return Some(rel);
    };
    let out = outgoing(m);
    let finals = final_weights(m);
    let mut stack = vec![(start, Vec::new(), Vec::new(), 0.0, 0usize)];
    while let Some((s, i, o, c, depth)) = stack.pop() {
        if depth > m.num_states {
            return None;
        }
        if let Some(f) = finals[s] {
            let e = rel.entry((i.clone(), o.clone())).or_insert(f64::INFINITY);
            *e = log_plus(*e, c + f);
        }
        for &(il, ol, w, d) in &out[s] {
            let mut ni = i.clone();
            let mut no = o.clone();
            if il != 0 {
                ni.push(il);
            }
            if ol != 0 {
                no.push(ol);
            }
            stack.push((d, ni, no, c + w, depth + 1));
        }
    }
    rel.retain(|_, w| w.is_finite());
    Some(rel)
}

/// $`-\ln(e^{-a} + e^{-b})`$.
fn log_plus(a: f64, b: f64) -> f64 {
    if a == f64::INFINITY {
        return b;
    }
    if b == f64::INFINITY {
        return a;
    }
    a.min(b) - (-(a - b).abs()).exp().ln_1p()
}

/// Whether two log relations have the same pairs with weights within
/// [`Tolerance::LogSums`].
fn same_log_relation(a: &Raw, b: &Raw, tol: Tolerance) -> bool {
    match (log_relation(a), log_relation(b)) {
        (Some(x), Some(y)) => {
            x.len() == y.len()
                && x.iter()
                    .zip(&y)
                    .all(|((k1, w1), (k2, w2))| k1 == k2 && tol.agree(*w1, *w2))
        }
        _ => false,
    }
}

/// The bound of [`tropical_relation`] in these tests: every pair of strings
/// of at most four symbols over the three labels of the generator.
const BOUND: usize = 4;

/// The levels of agreement with OpenFst's result, strongest first.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Agreement {
    /// The same machine, state for state and arc for arc.
    Identical,
    /// The same states, start and final weights, and at each state the same
    /// arcs in another order.
    SameArcs,
    /// The same machine up to a renumbering of the states and an order of
    /// the arcs of each state.
    Isomorphic,
    /// The same weighted relation: every pair of strings of at most
    /// [`BOUND`] symbols each in the tropical semiring, every pair in the
    /// log semiring (whose machines here are acyclic).
    SameRelation,
    Different,
}

/// Whether `a` and `b` have the same states, start and final weights, and
/// the same arcs at each state in any order.
fn same_arcs(a: &Raw, b: &Raw, tol: Tolerance) -> bool {
    let sorted = |m: &Raw| {
        let mut arcs = m.arcs.clone();
        arcs.sort_by(|x, y| {
            (x.0, x.1, x.2, x.4)
                .cmp(&(y.0, y.1, y.2, y.4))
                .then(x.3.total_cmp(&y.3))
        });
        Raw { arcs, ..m.clone() }
    };
    identical(&sorted(a), &sorted(b), tol)
}

fn same_relation(a: &Raw, b: &Raw, tol: Tolerance) -> bool {
    match tol {
        Tolerance::Exact => tropical_relation(a, BOUND) == tropical_relation(b, BOUND),
        Tolerance::LogSums | Tolerance::Quantized(_) => same_log_relation(a, b, tol),
    }
}

fn agreement(ours: &Raw, theirs: &Raw, tol: Tolerance) -> Agreement {
    if identical(ours, theirs, tol) {
        Agreement::Identical
    } else if same_arcs(ours, theirs, tol) {
        Agreement::SameArcs
    } else if isomorphic_raw(ours, theirs, tol) {
        Agreement::Isomorphic
    } else if same_relation(ours, theirs, tol) {
        Agreement::SameRelation
    } else {
        Agreement::Different
    }
}

/// One comparison of a case: our result for `role`, and OpenFst's (both
/// brought to the same normal form where the comparison needs one), which
/// must agree at least at `level` within `tol`.
struct Expect {
    role: &'static str,
    ours: Raw,
    theirs: Raw,
    level: Agreement,
    tol: Tolerance,
}

impl Expect {
    /// Our result for `role` against OpenFst's as recorded, in the case's
    /// tolerance.
    fn new(case: &Case, role: &'static str, ours: Raw, level: Agreement) -> Self {
        Expect {
            role,
            ours,
            theirs: case.machine(role).clone(),
            level,
            tol: Tolerance::of(&case.semiring),
        }
    }
}

/// Runs `compare` on every case of `algorithm` and checks each comparison
/// it returns; reports every one that falls short, and how many cases
/// reached each level.
fn check(algorithm: &str, compare: impl Fn(&Case) -> Vec<Expect>) {
    let mut failures = Vec::new();
    let mut seen = BTreeMap::<Agreement, usize>::new();
    for case in cases(algorithm) {
        for e in compare(&case) {
            let got = agreement(&e.ours, &e.theirs, e.tol);
            *seen.entry(got).or_default() += 1;
            if got > e.level {
                failures.push(format!(
                    "{} {}: {got:?}, not {:?}\n  input {:?}\n  ours {:?}\n  openfst {:?}",
                    case.label(),
                    e.role,
                    e.level,
                    case.machine("in"),
                    e.ours,
                    e.theirs
                ));
            }
        }
    }
    let shown = if std::env::var_os("OPENFST_ALGORITHMS_ALL").is_some() {
        failures.len()
    } else {
        4
    };
    assert!(
        failures.is_empty(),
        "{} of the {algorithm} comparisons fall short ({seen:?}):\n{}",
        failures.len(),
        failures
            .iter()
            .take(shown)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n")
    );
}

/// The machine trimmed as OpenFst's `Connect`: the states both reached from
/// the start and reaching a final state, in their order, with the arcs
/// between them.
fn trim(m: &Raw) -> Raw {
    let out = outgoing(m);
    let mut reached = vec![false; m.num_states];
    let mut stack: Vec<usize> = m.start.into_iter().collect();
    while let Some(s) = stack.pop() {
        if !std::mem::replace(&mut reached[s], true) {
            stack.extend(out[s].iter().map(|a| a.3));
        }
    }
    let mut into = vec![Vec::new(); m.num_states];
    for a in &m.arcs {
        into[a.4].push(a.0);
    }
    let mut useful = vec![false; m.num_states];
    let mut stack: Vec<usize> = m.finals.iter().map(|f| f.0).collect();
    while let Some(s) = stack.pop() {
        if !std::mem::replace(&mut useful[s], true) {
            stack.extend(into[s].iter().copied());
        }
    }
    let mut renumber = vec![None; m.num_states];
    let mut n = 0;
    for s in 0..m.num_states {
        if reached[s] && useful[s] {
            renumber[s] = Some(n);
            n += 1;
        }
    }
    let Some(start) = m.start.and_then(|s| renumber[s]) else {
        return Raw::default();
    };
    Raw {
        num_states: n,
        start: Some(start),
        finals: m
            .finals
            .iter()
            .filter_map(|&(s, w)| renumber[s].map(|t| (t, w)))
            .collect(),
        arcs: m
            .arcs
            .iter()
            .filter_map(|&(s, i, o, w, d)| Some((renumber[s]?, i, o, w, renumber[d]?)))
            .collect(),
    }
}

fn tropical(raw: &Raw) -> VectorFst<TropicalWeight> {
    build(raw)
}

fn log(raw: &Raw) -> VectorFst<LogWeight> {
    build(raw)
}

/// Applies `f` to the input in the case's semiring and reads the result.
macro_rules! in_semiring {
    ($case:expr, $f:expr) => {
        match $case.semiring.as_str() {
            "tropical" => {
                let m = tropical($case.machine("in"));
                raw::<TropicalWeight, _>(&$f(&m))
            }
            _ => {
                let m = log($case.machine("in"));
                raw::<LogWeight, _>(&$f(&m))
            }
        }
    };
}

/// Weighted determinization (acceptors without epsilons, acyclic). In the
/// tropical semiring, OpenFst's machine up to the numbering of its states.
/// In the log semiring, OpenFst's relation within its quantization of the
/// subset weights (`delta` 1e-6, at most one rounding of `delta / 2` per
/// state of a path, of which there are at most as many as input states):
/// the machines differ, because OpenFst divides each subset by the sum of
/// its weights and ArcWeight by their minimum.
#[test]
fn determinize_matches_openfst() {
    check("determinize", |c| {
        let ours = in_semiring!(c, |m| determinize::<_, _, VectorFst<_>>(m)
            .expect("determinize"));
        let mut e = Expect::new(c, "out", ours, Agreement::Isomorphic);
        if c.semiring == "log" {
            e.level = Agreement::SameRelation;
            e.tol = Tolerance::Quantized(c.machine("in").num_states as f64 * 0.5e-6);
        }
        vec![e]
    });
}

/// The machine pushed toward the start, which makes minimal deterministic
/// machines of one relation unique up to the numbering of their states.
fn pushed(m: &Raw) -> Raw {
    let config = PushConfig {
        push_to_initial: true,
        ..PushConfig::default()
    };
    raw::<TropicalWeight, _>(&push::<_, _, VectorFst<_>>(&tropical(m), config).expect("push"))
}

/// Minimization of deterministic acceptors (OpenFst's `determinize`, then
/// `connect`, of random acceptors). Unweighted, OpenFst's machine up to the
/// numbering of its states. Weighted, OpenFst pushes the weights toward the
/// start before it merges states, and neither ArcWeight form does, so both
/// results are pushed the same way before the comparison: minimal
/// deterministic machines of one relation, pushed, are unique up to the
/// numbering of their states.
fn minimize_against_openfst(c: &Case, ours: Raw) -> Vec<Expect> {
    let mut e = Expect::new(c, "out", ours, Agreement::Isomorphic);
    if c.params[0] == "1" {
        e.ours = pushed(&e.ours);
        e.theirs = pushed(&e.theirs);
    }
    vec![e]
}

#[test]
fn minimize_matches_openfst() {
    check("minimize", |c| {
        let m = tropical(c.machine("in"));
        let ours = minimize::<_, _, VectorFst<_>>(&m).expect("minimize");
        minimize_against_openfst(c, raw::<TropicalWeight, _>(&ours))
    });
}

/// Hopcroft's minimization of unweighted deterministic acceptors: OpenFst's
/// machine up to the numbering of its states. The restriction to unweighted
/// cases is temporary: on weighted acceptors `minimize_hopcroft` refines the
/// states by their weights as they stand, without pushing them first, and
/// can return a machine larger than the minimal one. When it pushes first,
/// the weighted cases return here and the test drops `_unweighted`.
#[test]
fn minimize_hopcroft_matches_openfst_unweighted() {
    check("minimize", |c| {
        if c.params[0] != "0" {
            return Vec::new();
        }
        let m = tropical(c.machine("in"));
        let ours = minimize_hopcroft::<_, _, VectorFst<_>>(&m).expect("minimize_hopcroft");
        minimize_against_openfst(c, raw::<TropicalWeight, _>(&ours))
    });
}

fn push_config(to_initial: bool, labels: bool, delta: f64) -> PushConfig {
    PushConfig {
        push_to_initial: to_initial,
        push_labels: labels,
        delta,
        ..PushConfig::default()
    }
}

/// Weight pushing, toward the start and toward the final states: OpenFst's
/// machine, state for state, once both are trimmed. On a state that is on
/// no accepting path OpenFst reweights or keeps the arcs and final weight,
/// and ArcWeight removes them.
#[test]
fn push_weights_matches_openfst() {
    check("push_weights", |c| {
        let delta = if c.semiring == "tropical" {
            PRUNE_DELTA
        } else {
            1e-6
        };
        let run = |to_initial| {
            in_semiring!(c, |m| push::<_, _, VectorFst<_>>(
                m,
                push_config(to_initial, false, delta)
            )
            .expect("push"))
        };
        [("out_initial", true), ("out_final", false)]
            .into_iter()
            .map(|(role, to_initial)| {
                let mut e = Expect::new(c, role, trim(&run(to_initial)), Agreement::Identical);
                e.theirs = trim(&e.theirs);
                e
            })
            .collect()
    });
}

/// Output label pushing toward the start state (OpenFst's `Push` with
/// `kPushLabels` and `REWEIGHT_TO_INITIAL`) and toward the final states
/// (`REWEIGHT_TO_FINAL`), compared as trimmed machines. Where a string
/// pushed onto an arc or a final weight has more than one label, ArcWeight
/// emits it on a chain through new states and OpenFst emits its first label
/// and carries the rest onto the arcs of a copy of the next state. Only
/// there may the two differ in their numbers of states (toward the start
/// state, only by ArcWeight's having more), and there they must have the
/// same relation wherever ArcWeight builds a chain (a copy of a state can
/// take as many states as a chain, on a cycle). Elsewhere they are the
/// same machine up to the numbering of its states. A guard requires that
/// labels move in enough cases: toward the final states both with and
/// without chains, and toward the start state at all (there a moved label
/// nearly always leaves a string of two labels on some arc, since the start
/// state's arcs emit their own label and the prefix of their target).
#[test]
fn push_labels_matches_openfst() {
    // per direction, the cases whose labels move without and with chains
    let moved = std::cell::Cell::new([[0usize; 2]; 2]);
    check("push_labels", |c| {
        let m = tropical(c.machine("in"));
        let n = m.num_states();
        let input = trim(&raw::<TropicalWeight, _>(&m));
        let directions: [(&str, VectorFst<TropicalWeight>); 2] = [
            ("out_initial", push_labels(&m).expect("push_labels")),
            (
                "out_final",
                push_labels_to_final(&m).expect("push_labels_to_final"),
            ),
        ];
        directions
            .into_iter()
            .enumerate()
            .map(|(d, (role, ours))| {
                // the states inside ArcWeight's chains: new states that are
                // not final and that an arc enters (a new start state, which
                // no arc enters, is not one)
                let entered: std::collections::HashSet<StateId> = ours
                    .states()
                    .flat_map(|q| ours.arcs(q).map(|a| a.nextstate))
                    .collect();
                let chains = (n as StateId..ours.num_states() as StateId)
                    .any(|q| ours.final_weight(q).is_none() && entered.contains(&q));
                let ours = trim(&raw::<TropicalWeight, _>(&ours));
                let mut e = Expect::new(c, role, ours, Agreement::Isomorphic);
                e.theirs = trim(&e.theirs);
                let counts_differ = e.ours.num_states != e.theirs.num_states;
                assert!(
                    chains || !counts_differ,
                    "{} {role}: different numbers of states without chains",
                    c.label()
                );
                if role == "out_initial" && counts_differ {
                    assert!(
                        e.ours.num_states > e.theirs.num_states,
                        "{}: ArcWeight's chains only add states",
                        c.label()
                    );
                }
                // a copy of a state can take as many states as a chain, so a
                // chain alone sets the level
                if chains {
                    e.level = Agreement::SameRelation;
                }
                if e.ours.arcs != input.arcs || e.ours.finals != input.finals {
                    let mut k = moved.get();
                    k[d][usize::from(chains)] += 1;
                    moved.set(k);
                }
                e
            })
            .collect()
    });
    let [initial, last] = moved.get();
    assert!(
        last[0] >= 20 && last[1] >= 20 && initial[0] + initial[1] >= 20,
        "labels moved toward the start in {initial:?} cases and toward the final states in \
         {last:?} cases, without and with chains"
    );
}

/// Epsilon removal: OpenFst's machine up to the numbering of its states
/// and the order of its arcs, once ours is trimmed and its parallel arcs
/// with equal labels are summed (OpenFst's `RmEpsilon` trims its result,
/// sums the arcs of a state that share labels and destination, and emits
/// them in its own order).
#[test]
fn rmepsilon_matches_openfst() {
    check("rmepsilon", |c| {
        let options = ShortestDistanceOptions {
            delta: 1e-6,
            ..ShortestDistanceOptions::default()
        };
        let ours = in_semiring!(c, |m| {
            let mut out =
                remove_epsilons_with::<_, _, VectorFst<_>>(m, &options).expect("rmepsilon");
            arc_sum(&mut out).expect("arc_sum");
            out
        });
        vec![Expect::new(c, "out", trim(&ours), Agreement::Isomorphic)]
    });
}

/// Pruning by weight and by state count: OpenFst's machine, state for state.
#[test]
fn prune_matches_openfst() {
    check("prune", |c| {
        let m = tropical(c.machine("in"));
        let config = PruneConfig {
            weight_threshold: match c.params[0].as_str() {
                "none" => None,
                t => Some(TropicalWeight::new(t.parse().expect("a threshold"))),
            },
            state_threshold: usize::try_from(c.params[1].parse::<i64>().expect("nstate")).ok(),
            ..PruneConfig::default()
        };
        let ours = prune::<_, _, VectorFst<_>>(&m, config).expect("prune");
        vec![Expect::new(
            c,
            "out",
            raw::<TropicalWeight, _>(&ours),
            Agreement::Identical,
        )]
    });
}

#[test]
fn connect_matches_openfst() {
    check("connect", |c| {
        let m = tropical(c.machine("in"));
        let ours = connect::<_, _, VectorFst<_>>(&m).expect("connect");
        vec![Expect::new(
            c,
            "out",
            raw::<TropicalWeight, _>(&ours),
            Agreement::Identical,
        )]
    });
}

/// Topological sorting of acyclic machines whose states are numbered at
/// random: a topological order (every arc goes to a later state), and
/// OpenFst's machine up to the numbering of its states (topological orders
/// are not unique, and the two libraries choose different ones).
#[test]
fn topsort_matches_openfst() {
    check("topsort", |c| {
        let m = tropical(c.machine("in"));
        let ours = raw::<TropicalWeight, _>(&topsort::<_, _, VectorFst<_>>(&m).expect("topsort"));
        assert!(
            ours.arcs.iter().all(|a| a.0 < a.4),
            "{}: not a topological order: {ours:?}",
            c.label()
        );
        vec![Expect::new(c, "out", ours, Agreement::Isomorphic)]
    });
}

/// Reversal, inversion, projection and concatenation give OpenFst's
/// machine state for state. Closure gives it up to the numbering of the
/// states (OpenFst adds the new start state last, ArcWeight first). Union
/// gives its relation: OpenFst joins the second machine at the first one's
/// start state when no arc enters it, and ArcWeight always adds a new start
/// state.
#[test]
fn rational_operations_match_openfst() {
    check("rational", |c| {
        let a = tropical(c.machine("in"));
        let b = tropical(c.machine("in2"));
        type V = VectorFst<TropicalWeight>;
        let r = |m: &V| raw::<TropicalWeight, _>(m);
        let e = |role, ours, level| Expect::new(c, role, ours, level);
        use Agreement::{Identical, Isomorphic, SameRelation};
        vec![
            e(
                "out_reverse",
                r(&reverse::<_, _, V>(&a).expect("reverse")),
                Identical,
            ),
            e(
                "out_invert",
                r(&invert::<_, _, V>(&a).expect("invert")),
                Identical,
            ),
            e(
                "out_project_input",
                r(&project::<_, _, V>(&a, ProjectTape::Input).expect("project")),
                Identical,
            ),
            e(
                "out_project_output",
                r(&project::<_, _, V>(&a, ProjectTape::Output).expect("project")),
                Identical,
            ),
            e(
                "out_union",
                r(&union::<_, _, _, V>(&a, &b).expect("union")),
                SameRelation,
            ),
            e(
                "out_concat",
                r(&concat::<_, _, _, V>(&a, &b).expect("concat")),
                Identical,
            ),
            e(
                "out_closure",
                r(&closure::<_, _, V>(&a).expect("closure")),
                Isomorphic,
            ),
            e(
                "out_closure_plus",
                r(&closure_plus::<_, _, V>(&a).expect("closure_plus")),
                Isomorphic,
            ),
        ]
    });
}

/// Arc sorting by input and by output label gives OpenFst's machine, arc
/// for arc; summing and deduplicating parallel arcs give its arcs at each
/// state (OpenFst also sorts them, ArcWeight keeps their order).
#[test]
fn arc_sorts_and_maps_match_openfst() {
    check("arcsort", |c| {
        let m = tropical(c.machine("in"));
        let sorted = |t| {
            let mut x = m.clone();
            arc_sort(&mut x, t).expect("arc_sort");
            raw::<TropicalWeight, _>(&x)
        };
        let mut summed = m.clone();
        arc_sum(&mut summed).expect("arc_sum");
        let mut unique = m.clone();
        arc_unique(&mut unique).expect("arc_unique");
        vec![
            Expect::new(
                c,
                "out_ilabel",
                sorted(ArcSortType::ByInputOutput),
                Agreement::Identical,
            ),
            Expect::new(
                c,
                "out_olabel",
                sorted(ArcSortType::ByOutputInput),
                Agreement::Identical,
            ),
            Expect::new(
                c,
                "out_arc_sum",
                raw::<TropicalWeight, _>(&summed),
                Agreement::SameArcs,
            ),
            Expect::new(
                c,
                "out_arc_unique",
                raw::<TropicalWeight, _>(&unique),
                Agreement::SameArcs,
            ),
        ]
    });
}

/// The distances as the golden file writes them: a machine of final
/// weights, one state per input state.
fn distances_raw(d: &[f64], n: usize) -> Raw {
    Raw {
        num_states: n,
        start: None,
        finals: d
            .iter()
            .enumerate()
            .filter(|(_, w)| w.is_finite())
            .map(|(s, &w)| (s, w))
            .collect(),
        arcs: Vec::new(),
    }
}

/// Forward and reverse shortest distances: OpenFst's, state by state.
#[test]
fn shortest_distance_matches_openfst() {
    check("shortest_distance", |c| {
        let n = c.machine("in").num_states;
        let delta = if c.semiring == "tropical" {
            PRUNE_DELTA
        } else {
            1e-6
        };
        let run = |direction| {
            let options = ShortestDistanceOptions {
                direction,
                delta,
                ..ShortestDistanceOptions::default()
            };
            let d: Vec<f64> = match c.semiring.as_str() {
                "tropical" => shortest_distance_with(&tropical(c.machine("in")), &options)
                    .expect("distance")
                    .iter()
                    .map(GoldenWeight::to_f64)
                    .collect(),
                _ => shortest_distance_with(&log(c.machine("in")), &options)
                    .expect("distance")
                    .iter()
                    .map(GoldenWeight::to_f64)
                    .collect(),
            };
            distances_raw(&d, n)
        };
        vec![
            Expect::new(c, "dist", run(Direction::Forward), Agreement::Identical),
            Expect::new(c, "rdist", run(Direction::Reverse), Agreement::Identical),
        ]
    });
}

/// Synchronization, compared as trimmed machines up to the numbering of
/// the states (ArcWeight trims its result; OpenFst keeps the states that
/// reach no final state).
#[test]
fn synchronize_matches_openfst() {
    check("synchronize", |c| {
        let m = tropical(c.machine("in"));
        let ours = synchronize::<_, _, VectorFst<_>>(&m).expect("synchronize");
        let mut e = Expect::new(
            c,
            "out",
            trim(&raw::<TropicalWeight, _>(&ours)),
            Agreement::Isomorphic,
        );
        e.theirs = trim(&e.theirs);
        vec![e]
    });
}

/// Intersection, trimmed as OpenFst's `Intersect(connect=true)`: its
/// machine up to the numbering of the states and the order of the arcs.
#[test]
fn intersect_matches_openfst() {
    check("intersect", |c| {
        let a = tropical(c.machine("in"));
        let b = tropical(c.machine("in2"));
        let out: VectorFst<TropicalWeight> = intersect(&a, &b).expect("intersect");
        let out: VectorFst<TropicalWeight> = connect(&out).expect("connect");
        vec![Expect::new(
            c,
            "out",
            raw::<TropicalWeight, _>(&out),
            Agreement::Isomorphic,
        )]
    });
}

/// Difference with an unweighted deterministic machine, trimmed as
/// OpenFst's `Difference(connect=true)`: its machine, state for state.
#[test]
fn difference_matches_openfst() {
    check("difference", |c| {
        let a = tropical(c.machine("in"));
        let b = tropical(c.machine("in2"));
        let out: VectorFst<TropicalWeight> = difference(&a, &b).expect("difference");
        let out: VectorFst<TropicalWeight> = connect(&out).expect("connect");
        vec![Expect::new(
            c,
            "out",
            raw::<TropicalWeight, _>(&out),
            Agreement::Identical,
        )]
    });
}

/// Reweighting by the reverse shortest distances, toward the start and
/// toward the final states: OpenFst's machine, state for state.
#[test]
fn reweight_matches_openfst() {
    check("reweight", |c| {
        let m = tropical(c.machine("in"));
        let mut potentials = vec![TropicalWeight::zero(); m.num_states()];
        for &(s, w) in &c.machine("rdist").finals {
            potentials[s] = TropicalWeight::from_f64(w);
        }
        let r = |t| raw::<TropicalWeight, _>(&reweight(&m, &potentials, t).expect("reweight"));
        vec![
            Expect::new(
                c,
                "out_initial",
                r(ReweightType::ToInitial),
                Agreement::Identical,
            ),
            Expect::new(
                c,
                "out_final",
                r(ReweightType::ToFinal),
                Agreement::Identical,
            ),
        ]
    });
}

/// An encoded machine read back through its table: each arc's label stands
/// for `(ilabel, olabel, weight)`; an arc whose triple `is_final` says
/// carries a final weight becomes that final weight of its source, and the
/// state the encoding added for those arcs (any state past the input's
/// `num_states`) is dropped.
fn read_back(
    encoded: &Raw,
    num_states: usize,
    triple: impl Fn(u32) -> (i64, i64, f64),
    is_final: impl Fn((i64, i64, f64), usize) -> bool,
) -> Raw {
    let mut finals: BTreeMap<usize, f64> = encoded
        .finals
        .iter()
        .copied()
        .filter(|f| f.0 < num_states)
        .collect();
    let mut arcs = Vec::new();
    for &(s, i, o, w, d) in &encoded.arcs {
        assert_eq!(
            (i, w),
            (o, 0.0),
            "an encoded arc is an unweighted acceptor arc"
        );
        let t = triple(i);
        if is_final(t, d) {
            assert!(
                finals.insert(s, t.2).is_none(),
                "state {s} has two final weights"
            );
        } else {
            arcs.push((s, t.0 as u32, t.1 as u32, t.2, d));
        }
    }
    Raw {
        num_states,
        start: encoded.start,
        finals: finals.into_iter().collect(),
        arcs,
    }
}

/// Encoding labels and weights: read back through each library's table,
/// our encoded machine and OpenFst's are the input, state for state and arc
/// for arc, and each table gives every distinct arc triple its own label.
/// The encoded machines themselves differ in two conventions: OpenFst moves
/// every final weight to an arc into a new final state, ArcWeight every
/// final weight but one; and the two number their labels in different
/// orders.
#[test]
fn encode_matches_openfst() {
    check("encode", |c| {
        let input = c.machine("in");
        let n = input.num_states;
        let m = tropical(input);
        let (encoded, table) = encode(&m).expect("encode");
        let ours = raw::<TropicalWeight, _>(&encoded);
        let our_triple = |l: u32| {
            let (i, o, w) = table.decode(l).expect("a code of the table");
            (i64::from(i), i64::from(o), f64::from(*w.value()))
        };
        let their_triple = |l: u32| c.codes[&l];
        let distinct = |codes: Vec<(i64, i64, f64)>| {
            let mut keys: Vec<_> = codes.iter().map(|t| (t.0, t.1, t.2.to_bits())).collect();
            keys.sort_unstable();
            keys.dedup();
            keys.len() == codes.len()
        };
        assert!(
            distinct((1..=table.size() as u32).map(our_triple).collect()),
            "{}: two labels of our table stand for one triple",
            c.label()
        );
        assert!(
            distinct(c.codes.values().copied().collect()),
            "{}: two labels of OpenFst's table stand for one triple",
            c.label()
        );
        let mut ours = read_back(&ours, n, our_triple, |t, d| (t.0, t.1) == (0, 0) && d >= n);
        let theirs = read_back(c.machine("out_labels_weights"), n, their_triple, |t, _| {
            (t.0, t.1) == (-1, -1)
        });
        assert!(
            identical(&ours, input, Tolerance::Exact),
            "{}: ours does not read back to the input: {ours:?}",
            c.label()
        );
        ours.num_states = theirs.num_states;
        vec![Expect {
            role: "out_labels_weights",
            ours,
            theirs,
            level: Agreement::Identical,
            tol: Tolerance::Exact,
        }]
    });
}

/// The comparisons tell the levels apart: on OpenFst's results, reordering
/// a state's arcs leaves the same arcs, renumbering states leaves an
/// isomorphic machine, splitting an arc's weight across a new state leaves
/// the relation, and changing one weight leaves none of these.
#[test]
fn comparisons_reject_what_differs() {
    let mut checked = 0;
    for c in cases("determinize") {
        let m = c.machine("out");
        let tol = Tolerance::of(&c.semiring);
        let Some(&(s, ..)) = m
            .arcs
            .iter()
            .find(|a| m.arcs.iter().filter(|b| b.0 == a.0).count() > 1)
        else {
            continue;
        };
        if m.num_states < 3 || c.semiring != "tropical" {
            continue;
        }
        assert_eq!(agreement(m, m, tol), Agreement::Identical);
        // the arcs of state s in reverse order
        let mut reordered = m.clone();
        let (mut at, mut others): (Vec<_>, Vec<_>) =
            reordered.arcs.into_iter().partition(|a| a.0 == s);
        at.reverse();
        others.extend(at);
        reordered.arcs = others;
        assert_eq!(
            agreement(&reordered, m, tol),
            Agreement::SameArcs,
            "{}",
            c.label()
        );
        // states 1 and 2 swapped
        let swap = |q: usize| match q {
            1 => 2,
            2 => 1,
            q => q,
        };
        let renumbered = Raw {
            num_states: m.num_states,
            start: m.start.map(swap),
            finals: m.finals.iter().map(|&(q, w)| (swap(q), w)).collect(),
            arcs: m
                .arcs
                .iter()
                .map(|&(q, i, o, w, d)| (swap(q), i, o, w, swap(d)))
                .collect(),
        };
        if !identical(&renumbered, m, tol) {
            assert_eq!(
                agreement(&renumbered, m, tol),
                Agreement::Isomorphic,
                "{}",
                c.label()
            );
        }
        // the first arc's weight carried by an epsilon arc from a new state
        let mut split = m.clone();
        let first = split.arcs[0];
        split.arcs[0] = (first.0, first.1, first.2, 0.0, split.num_states);
        split.arcs.push((split.num_states, 0, 0, first.3, first.4));
        split.num_states += 1;
        assert_eq!(
            agreement(&split, m, tol),
            Agreement::SameRelation,
            "{}",
            c.label()
        );
        // one weight changed
        let mut changed = m.clone();
        changed.arcs[0].3 += 1.0;
        assert_eq!(
            agreement(&changed, m, tol),
            Agreement::Different,
            "{}",
            c.label()
        );
        checked += 1;
    }
    assert!(
        checked >= 20,
        "only {checked} cases had the shape these checks need"
    );
}

/// The accepting paths of an acyclic machine (as `shortest_path` returns):
/// each one's weight and the `(ilabel, olabel, weight)` of its arcs, sorted.
fn tree_paths(m: &Raw) -> Vec<(OrderedFloat<f64>, Vec<(u32, u32, OrderedFloat<f64>)>)> {
    let out = outgoing(m);
    let finals: BTreeMap<usize, f64> = m.finals.iter().copied().collect();
    let mut found = Vec::new();
    let mut stack: Vec<(usize, f64, Vec<(u32, u32, OrderedFloat<f64>)>)> =
        m.start.into_iter().map(|s| (s, 0.0, Vec::new())).collect();
    while let Some((s, w, arcs)) = stack.pop() {
        if let Some(rho) = finals.get(&s) {
            found.push((OrderedFloat(w + rho), arcs.clone()));
        }
        for &(i, o, aw, d) in &out[s] {
            let mut next = arcs.clone();
            next.push((i, o, OrderedFloat(aw)));
            stack.push((d, w + aw, next));
        }
    }
    found.sort();
    found
}

/// The n best paths, cycles included (`PathSet::All`), against OpenFst's
/// `ShortestPath` with `unique=false`: the same paths, arc for arc, with the
/// same weights. The golden file names the arcs of each of OpenFst's paths
/// by their index, read here as the arcs' labels and weights, since
/// `shortest_path` returns its paths as a tree of copies. Ties between the
/// n-th and the (n+1)-th path, which each library breaks in its own order,
/// were drawn out of the cases.
#[test]
fn n_shortest_paths_match_openfst() {
    let mut through_cycles = 0;
    for c in cases("nshortest") {
        let input = c.machine("in");
        let n: usize = c.params[0].parse().expect("n");
        let config = ShortestPathConfig {
            nshortest: n,
            unique: false,
            paths: PathSet::All,
        };
        let ours: VectorFst<TropicalWeight> =
            shortest_path(&tropical(input), config).expect("shortest_path");
        let ours = tree_paths(&raw::<TropicalWeight, _>(&ours));
        let mut theirs: Vec<_> = c
            .paths
            .iter()
            .map(|(w, _, ids)| {
                let arcs = ids
                    .iter()
                    .map(|&k| {
                        let a = input.arcs[k as usize];
                        (a.1, a.2, OrderedFloat(a.3))
                    })
                    .collect::<Vec<_>>();
                (OrderedFloat(*w), arcs)
            })
            .collect();
        theirs.sort();
        through_cycles += usize::from(c.paths.iter().any(|(_, _, ids)| {
            let mut sorted = ids.clone();
            sorted.sort_unstable();
            sorted.windows(2).any(|p| p[0] == p[1])
        }));
        assert_eq!(ours, theirs, "{}: input {input:?}", c.label());
    }
    assert!(
        through_cycles >= 10,
        "only {through_cycles} cases go round a cycle"
    );
}

/// Pruning to the arcs of the n best paths (`npath`): OpenFst's n best
/// paths, cycles included, as the input's own arcs, with the final weights
/// at which they end; the same machine, state for state.
#[test]
fn npath_matches_openfst() {
    check("nshortest", |c| {
        let config = PruneConfig {
            npath: Some(c.params[0].parse().expect("n")),
            ..PruneConfig::default()
        };
        let ours = prune::<_, _, VectorFst<_>>(&tropical(c.machine("in")), config).expect("prune");
        vec![Expect::new(
            c,
            "out",
            raw::<TropicalWeight, _>(&ours),
            Agreement::Identical,
        )]
    });
}

/// The best paths of the n best strings (`unique`), cycles included,
/// against OpenFst's `ShortestPath` with `unique=true` on acceptors without
/// epsilons: the same strings with the same weights. OpenFst determinizes
/// the machine for uniqueness, which it does for acceptors only and in
/// which an epsilon is a symbol; ArcWeight reads an epsilon as the empty
/// string, so the two agree where there are none.
#[test]
fn n_shortest_strings_match_openfst() {
    for c in cases("nshortest_unique") {
        let input = c.machine("in");
        let n: usize = c.params[0].parse().expect("n");
        let config = ShortestPathConfig {
            nshortest: n,
            unique: true,
            paths: PathSet::All,
        };
        let ours: VectorFst<TropicalWeight> =
            shortest_path(&tropical(input), config).expect("shortest_path");
        let mut ours: Vec<_> = tree_paths(&raw::<TropicalWeight, _>(&ours))
            .into_iter()
            .map(|(w, arcs)| (w, arcs.iter().map(|a| i64::from(a.0)).collect::<Vec<_>>()))
            .collect();
        ours.sort();
        let mut theirs: Vec<_> = c
            .paths
            .iter()
            .map(|(w, _, labels)| (OrderedFloat(*w), labels.clone()))
            .collect();
        theirs.sort();
        assert_eq!(ours, theirs, "{}: input {input:?}", c.label());
    }
}

/// Isomorphism agrees with OpenFst's on random pairs, half of them
/// isomorphic by construction: both compare the parts of the machines
/// reached from their start states.
#[test]
fn isomorphic_matches_openfst() {
    let mut isomorphic_pairs = 0;
    for c in cases("isomorphic") {
        let a = tropical(c.machine("in"));
        let b = tropical(c.machine("in2"));
        let ours = arcweight::algorithms::isomorphic(&a, &b).expect("isomorphic");
        assert_eq!(ours, c.flags["isomorphic"] == 1, "{}", c.label());
        isomorphic_pairs += usize::from(ours);
    }
    assert!(
        isomorphic_pairs >= 20,
        "only {isomorphic_pairs} pairs are isomorphic"
    );
}
