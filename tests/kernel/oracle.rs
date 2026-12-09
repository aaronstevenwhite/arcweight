//! Naive enumeration oracle.
//!
//! This module shares no code with the library. It works on a plain machine
//! description ([`OMachine`]) and computes weighted relations by enumerating
//! accepting paths and applying textbook definitions on explicit path sets:
//!
//! - [`relation`]: the map from (input string, output string) to the
//!   semiring sum of the weights of all accepting paths with that labelling
//!   (epsilon, label 0, is dropped from the strings).
//! - [`compose_relations`]: relational composition of two such maps,
//!   `R(x, z) = sum over y of R1(x, y) * R2(y, z)`.
//! - [`path_count`]: the number of accepting paths.
//!
//! Enumeration is exhaustive on acyclic machines. On cyclic machines it is
//! truncated at a bound on the number of arcs and is only used where the
//! caller says so.

use std::collections::BTreeMap;
use std::fmt::Debug;

/// A semiring as the oracle sees it: plain values, no library types.
pub trait OSemiring: Clone + Debug {
    fn zero() -> Self;
    fn one() -> Self;
    fn plus(&self, other: &Self) -> Self;
    fn times(&self, other: &Self) -> Self;
    fn is_zero(&self) -> bool;
    /// Equality up to the tolerance appropriate for the representation.
    fn close(&self, other: &Self) -> bool;
}

/// Counting semiring over `i128` (exact; panics on overflow).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Count(pub i128);

impl OSemiring for Count {
    fn zero() -> Self {
        Count(0)
    }
    fn one() -> Self {
        Count(1)
    }
    fn plus(&self, o: &Self) -> Self {
        Count(self.0.checked_add(o.0).expect("oracle count overflow"))
    }
    fn times(&self, o: &Self) -> Self {
        Count(self.0.checked_mul(o.0).expect("oracle count overflow"))
    }
    fn is_zero(&self) -> bool {
        self.0 == 0
    }
    fn close(&self, o: &Self) -> bool {
        self == o
    }
}

/// Exact non-negative rationals over `i128`, always reduced.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rational {
    pub num: i128,
    pub den: i128,
}

fn gcd(mut a: i128, mut b: i128) -> i128 {
    a = a.abs();
    b = b.abs();
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

impl Rational {
    pub fn new(num: i128, den: i128) -> Self {
        assert!(den != 0);
        let g = gcd(num, den).max(1);
        let s = if den < 0 { -1 } else { 1 };
        Rational {
            num: s * num / g,
            den: s * den / g,
        }
    }
    pub fn to_f64(self) -> f64 {
        self.num as f64 / self.den as f64
    }
}

impl OSemiring for Rational {
    fn zero() -> Self {
        Rational::new(0, 1)
    }
    fn one() -> Self {
        Rational::new(1, 1)
    }
    fn plus(&self, o: &Self) -> Self {
        let n = self
            .num
            .checked_mul(o.den)
            .and_then(|a| o.num.checked_mul(self.den).and_then(|b| a.checked_add(b)))
            .expect("oracle rational overflow");
        let d = self
            .den
            .checked_mul(o.den)
            .expect("oracle rational overflow");
        Rational::new(n, d)
    }
    fn times(&self, o: &Self) -> Self {
        let n = self
            .num
            .checked_mul(o.num)
            .expect("oracle rational overflow");
        let d = self
            .den
            .checked_mul(o.den)
            .expect("oracle rational overflow");
        Rational::new(n, d)
    }
    fn is_zero(&self) -> bool {
        self.num == 0
    }
    fn close(&self, o: &Self) -> bool {
        self == o
    }
}

/// The real (probability) semiring over `f64`, compared with a relative
/// tolerance.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Real(pub f64);

impl OSemiring for Real {
    fn zero() -> Self {
        Real(0.0)
    }
    fn one() -> Self {
        Real(1.0)
    }
    fn plus(&self, o: &Self) -> Self {
        Real(self.0 + o.0)
    }
    fn times(&self, o: &Self) -> Self {
        Real(self.0 * o.0)
    }
    fn is_zero(&self) -> bool {
        self.0 == 0.0
    }
    fn close(&self, o: &Self) -> bool {
        let scale = self.0.abs().max(o.0.abs()).max(1.0);
        (self.0 - o.0).abs() <= 1e-9 * scale
    }
}

/// The min-plus semiring over `f64` (the oracle's tropical semiring).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MinPlus(pub f64);

impl OSemiring for MinPlus {
    fn zero() -> Self {
        MinPlus(f64::INFINITY)
    }
    fn one() -> Self {
        MinPlus(0.0)
    }
    fn plus(&self, o: &Self) -> Self {
        MinPlus(self.0.min(o.0))
    }
    fn times(&self, o: &Self) -> Self {
        MinPlus(self.0 + o.0)
    }
    fn is_zero(&self) -> bool {
        self.0 == f64::INFINITY
    }
    fn close(&self, o: &Self) -> bool {
        if self.0.is_infinite() || o.0.is_infinite() {
            return self.0 == o.0;
        }
        (self.0 - o.0).abs() <= 1e-4 * self.0.abs().max(1.0)
    }
}

/// The Boolean semiring.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bool(pub bool);

impl OSemiring for Bool {
    fn zero() -> Self {
        Bool(false)
    }
    fn one() -> Self {
        Bool(true)
    }
    fn plus(&self, o: &Self) -> Self {
        Bool(self.0 || o.0)
    }
    fn times(&self, o: &Self) -> Self {
        Bool(self.0 && o.0)
    }
    fn is_zero(&self) -> bool {
        !self.0
    }
    fn close(&self, o: &Self) -> bool {
        self == o
    }
}

/// One arc of an oracle machine.
#[derive(Clone, Debug)]
pub struct OArc<W> {
    pub src: usize,
    pub ilabel: u32,
    pub olabel: u32,
    pub weight: W,
    pub dst: usize,
}

/// A plain weighted transducer: states `0..num_states`, an optional start,
/// optional final weights, and a flat arc list.
#[derive(Clone, Debug)]
pub struct OMachine<W> {
    pub num_states: usize,
    pub start: Option<usize>,
    pub finals: Vec<Option<W>>,
    pub arcs: Vec<OArc<W>>,
}

impl<W: OSemiring> OMachine<W> {
    /// Maps the weights through `f`, keeping the topology.
    pub fn map<V: OSemiring>(&self, f: impl Fn(&W) -> V) -> OMachine<V> {
        OMachine {
            num_states: self.num_states,
            start: self.start,
            finals: self.finals.iter().map(|w| w.as_ref().map(&f)).collect(),
            arcs: self
                .arcs
                .iter()
                .map(|a| OArc {
                    src: a.src,
                    ilabel: a.ilabel,
                    olabel: a.olabel,
                    weight: f(&a.weight),
                    dst: a.dst,
                })
                .collect(),
        }
    }

    fn out_arcs(&self) -> Vec<Vec<usize>> {
        let mut out = vec![Vec::new(); self.num_states];
        for (i, a) in self.arcs.iter().enumerate() {
            out[a.src].push(i);
        }
        out
    }

    /// Whether the arc graph has a cycle (by depth-first search).
    pub fn is_cyclic(&self) -> bool {
        let out = self.out_arcs();
        let mut color = vec![0u8; self.num_states];
        fn dfs<W>(m: &OMachine<W>, out: &[Vec<usize>], s: usize, color: &mut [u8]) -> bool {
            color[s] = 1;
            for &i in &out[s] {
                let d = m.arcs[i].dst;
                if color[d] == 1 || (color[d] == 0 && dfs(m, out, d, color)) {
                    return true;
                }
            }
            color[s] = 2;
            false
        }
        (0..self.num_states).any(|s| color[s] == 0 && dfs(self, &out, s, &mut color))
    }
}

/// A labelled accepting path: input string, output string, weight.
pub type Path<W> = (Vec<u32>, Vec<u32>, W);

/// Enumerates every accepting path with at most `max_arcs` arcs.
pub fn paths<W: OSemiring>(m: &OMachine<W>, max_arcs: usize) -> Vec<Path<W>> {
    let mut result = Vec::new();
    let Some(start) = m.start else {
        return result;
    };
    let out = m.out_arcs();
    // Explicit stack: (state, input, output, weight, depth).
    let mut stack = vec![(start, Vec::new(), Vec::new(), W::one(), 0usize)];
    while let Some((s, inp, outp, w, depth)) = stack.pop() {
        if let Some(fw) = &m.finals[s] {
            result.push((inp.clone(), outp.clone(), w.times(fw)));
        }
        if depth == max_arcs {
            continue;
        }
        for &i in &out[s] {
            let a = &m.arcs[i];
            let mut ni = inp.clone();
            let mut no = outp.clone();
            if a.ilabel != 0 {
                ni.push(a.ilabel);
            }
            if a.olabel != 0 {
                no.push(a.olabel);
            }
            stack.push((a.dst, ni, no, w.times(&a.weight), depth + 1));
        }
    }
    result
}

/// A weighted relation: string pairs to weights, zero entries removed.
pub type Relation<W> = BTreeMap<(Vec<u32>, Vec<u32>), W>;

/// The weighted relation of a machine, from paths with at most `max_arcs`
/// arcs.
pub fn relation<W: OSemiring>(m: &OMachine<W>, max_arcs: usize) -> Relation<W> {
    let mut rel: Relation<W> = BTreeMap::new();
    for (i, o, w) in paths(m, max_arcs) {
        let e = rel.entry((i, o)).or_insert_with(W::zero);
        *e = e.plus(&w);
    }
    rel.retain(|_, w| !w.is_zero());
    rel
}

/// The number of accepting paths with at most `max_arcs` arcs.
pub fn path_count<W: OSemiring>(m: &OMachine<W>, max_arcs: usize) -> usize {
    paths(m, max_arcs).len()
}

/// Relational composition by definition.
pub fn compose_relations<W: OSemiring>(r1: &Relation<W>, r2: &Relation<W>) -> Relation<W> {
    let mut rel: Relation<W> = BTreeMap::new();
    for ((x, y1), w1) in r1 {
        for ((y2, z), w2) in r2 {
            if y1 == y2 {
                let e = rel.entry((x.clone(), z.clone())).or_insert_with(W::zero);
                *e = e.plus(&w1.times(w2));
            }
        }
    }
    rel.retain(|_, w| !w.is_zero());
    rel
}

/// Union of relations by definition.
pub fn union_relations<W: OSemiring>(r1: &Relation<W>, r2: &Relation<W>) -> Relation<W> {
    let mut rel = r1.clone();
    for (k, w) in r2 {
        let e = rel.entry(k.clone()).or_insert_with(W::zero);
        *e = e.plus(w);
    }
    rel.retain(|_, w| !w.is_zero());
    rel
}

/// Concatenation of relations by definition.
pub fn concat_relations<W: OSemiring>(r1: &Relation<W>, r2: &Relation<W>) -> Relation<W> {
    let mut rel: Relation<W> = BTreeMap::new();
    for ((x1, y1), w1) in r1 {
        for ((x2, y2), w2) in r2 {
            let x: Vec<u32> = x1.iter().chain(x2).copied().collect();
            let y: Vec<u32> = y1.iter().chain(y2).copied().collect();
            let e = rel.entry((x, y)).or_insert_with(W::zero);
            *e = e.plus(&w1.times(w2));
        }
    }
    rel.retain(|_, w| !w.is_zero());
    rel
}

/// Swaps input and output.
pub fn invert_relation<W: OSemiring>(r: &Relation<W>) -> Relation<W> {
    r.iter()
        .map(|((x, y), w)| ((y.clone(), x.clone()), w.clone()))
        .collect()
}

/// Projects onto the input (`input = true`) or output tape, as an identity
/// relation.
pub fn project_relation<W: OSemiring>(r: &Relation<W>, input: bool) -> Relation<W> {
    let mut rel: Relation<W> = BTreeMap::new();
    for ((x, y), w) in r {
        let s = if input { x } else { y };
        let e = rel.entry((s.clone(), s.clone())).or_insert_with(W::zero);
        *e = e.plus(w);
    }
    rel.retain(|_, w| !w.is_zero());
    rel
}

/// Reverses both strings of every pair.
pub fn reverse_relation<W: OSemiring>(r: &Relation<W>) -> Relation<W> {
    let mut rel: Relation<W> = BTreeMap::new();
    for ((x, y), w) in r {
        let xr: Vec<u32> = x.iter().rev().copied().collect();
        let yr: Vec<u32> = y.iter().rev().copied().collect();
        let e = rel.entry((xr, yr)).or_insert_with(W::zero);
        *e = e.plus(w);
    }
    rel
}

/// The total weight of a relation (sum over all pairs).
pub fn total<W: OSemiring>(r: &Relation<W>) -> W {
    r.values().fold(W::zero(), |acc, w| acc.plus(w))
}

/// Compares two relations entry by entry with [`OSemiring::close`], treating
/// an absent entry as zero. Returns a description of the first difference.
pub fn diff_relations<W: OSemiring>(
    expected: &Relation<W>,
    actual: &Relation<W>,
) -> Option<String> {
    let zero = W::zero();
    for (k, we) in expected {
        let wa = actual.get(k).unwrap_or(&zero);
        if !we.close(wa) {
            return Some(format!("pair {k:?}: expected {we:?}, got {wa:?}"));
        }
    }
    for (k, wa) in actual {
        if !expected.contains_key(k) && !wa.close(&zero) {
            return Some(format!("pair {k:?}: expected zero, got {wa:?}"));
        }
    }
    None
}

/// The weighted relation of a machine restricted to pairs with at most
/// `max_in` input and `max_out` output symbols, by enumeration pruned on
/// string length.
///
/// Exhaustive whenever every cycle of the machine reads a symbol on a tape
/// whose length is bounded here; otherwise enumeration would not end, and
/// the function panics once a path exceeds `max_arcs` arcs.
pub fn relation_bounded<W: OSemiring>(
    m: &OMachine<W>,
    max_in: usize,
    max_out: usize,
    max_arcs: usize,
) -> Relation<W> {
    let mut rel: Relation<W> = BTreeMap::new();
    let Some(start) = m.start else {
        return rel;
    };
    let out = m.out_arcs();
    let mut stack = vec![(start, Vec::new(), Vec::new(), W::one(), 0usize)];
    while let Some((s, inp, outp, w, depth)) = stack.pop() {
        if let Some(fw) = &m.finals[s] {
            let e = rel
                .entry((inp.clone(), outp.clone()))
                .or_insert_with(W::zero);
            *e = e.plus(&w.times(fw));
        }
        assert!(
            depth < max_arcs,
            "relation_bounded: a path exceeded {max_arcs} arcs; some cycle reads nothing on a bounded tape"
        );
        for &i in &out[s] {
            let a = &m.arcs[i];
            let mut ni = inp.clone();
            let mut no = outp.clone();
            if a.ilabel != 0 {
                ni.push(a.ilabel);
            }
            if a.olabel != 0 {
                no.push(a.olabel);
            }
            if ni.len() > max_in || no.len() > max_out {
                continue;
            }
            stack.push((a.dst, ni, no, w.times(&a.weight), depth + 1));
        }
    }
    rel.retain(|_, w| !w.is_zero());
    rel
}

/// Restricts a relation to pairs with at most `max_in` input and `max_out`
/// output symbols.
pub fn restrict<W: OSemiring>(r: &Relation<W>, max_in: usize, max_out: usize) -> Relation<W> {
    r.iter()
        .filter(|((x, z), _)| x.len() <= max_in && z.len() <= max_out)
        .map(|(k, w)| (k.clone(), w.clone()))
        .collect()
}

/// Forward distances of a machine over the real numbers, in exact rational
/// arithmetic: the solution `x` of `x = e_start + x M`, where `M[p][q]` is
/// the sum of the weights of the arcs from `p` to `q`, by Gauss–Jordan
/// elimination on `x (I - M) = e_start`. This is the closed form of the
/// geometric series of path weights, valid when that series converges.
/// Returns `None` when `I - M` is singular.
pub fn real_distances(m: &OMachine<Rational>) -> Option<Vec<Rational>> {
    let s = m.start?;
    let mut e = vec![Rational::zero(); m.num_states];
    e[s] = Rational::one();
    solve_real(m, &e, true)
}

/// Reverse distances over the reals, exactly: the solution of
/// `b = rho + M b`.
pub fn real_reverse_distances(m: &OMachine<Rational>) -> Option<Vec<Rational>> {
    let rho: Vec<Rational> = m
        .finals
        .iter()
        .map(|f| f.unwrap_or_else(Rational::zero))
        .collect();
    solve_real(m, &rho, false)
}

/// Solves `x = e + x M` (forward) or `x = e + M x` (reverse) by
/// Gauss–Jordan elimination in rationals.
fn solve_real(m: &OMachine<Rational>, e: &[Rational], forward: bool) -> Option<Vec<Rational>> {
    let n = m.num_states;
    // Solve A^T y = e with A = I - M, so y = x.
    let mut a = vec![vec![Rational::zero(); n + 1]; n];
    for i in 0..n {
        a[i][i] = Rational::one();
    }
    for arc in &m.arcs {
        // Forward: (I - M)^T x = e, row = target. Reverse: (I - M) x = e.
        let neg = Rational::new(-arc.weight.num, arc.weight.den);
        let (r, c) = if forward {
            (arc.dst, arc.src)
        } else {
            (arc.src, arc.dst)
        };
        a[r][c] = a[r][c].plus(&neg);
    }
    for i in 0..n {
        a[i][n] = e[i];
    }
    for col in 0..n {
        let piv = (col..n).find(|&r| a[r][col].num != 0)?;
        a.swap(col, piv);
        let p = a[col][col];
        let inv = Rational::new(p.den, p.num);
        for k in 0..=n {
            a[col][k] = a[col][k].times(&inv);
        }
        for r in 0..n {
            if r != col && a[r][col].num != 0 {
                let f = a[r][col];
                for k in 0..=n {
                    let t = a[col][k].times(&f);
                    a[r][k] = a[r][k].plus(&Rational::new(-t.num, t.den));
                }
            }
        }
    }
    Some((0..n).map(|i| a[i][n]).collect())
}

/// Forward min-plus distances by Bellman–Ford (n rounds of relaxing every
/// arc); `None` when a negative cycle is reachable.
pub fn bellman_ford(m: &OMachine<MinPlus>) -> Option<Vec<MinPlus>> {
    let n = m.num_states;
    let mut d = vec![MinPlus::zero(); n];
    let s = m.start?;
    d[s] = MinPlus::one();
    for round in 0..=n {
        let mut changed = false;
        for a in &m.arcs {
            let c = d[a.src].times(&a.weight);
            if c.0 < d[a.dst].0 {
                d[a.dst] = c;
                changed = true;
            }
        }
        if !changed {
            return Some(d);
        }
        if round == n {
            return None;
        }
    }
    Some(d)
}
