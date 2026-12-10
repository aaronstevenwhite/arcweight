//! FST replacement algorithm for context-free grammar expansion.
//!
//! Implements replacement of non-terminal symbols with finite-state transducers,
//! enabling context-free grammar processing and recursive FST construction.
//!
//! # Overview
//!
//! The replace algorithm enables hierarchical FST construction by allowing
//! non-terminal symbols in one FST to be replaced with entire sub-FSTs. This
//! is analogous to context-free grammar rule application and is essential for
//! building complex transducers from modular components.
//!
//! # Algorithm
//!
//! The replacement algorithm works as follows:
//! 1. Start from the root non-terminal symbol
//! 2. For each arc with a non-terminal label, recursively expand the corresponding sub-FST
//! 3. Connect replacement FSTs using entry and exit transitions
//! 4. Apply cycle detection to prevent infinite recursion
//! 5. Optionally remove epsilon transitions after replacement
//!
//! # Complexity
//!
//! - **Time:** $`O(n \cdot |V| + n \cdot |E|)`$ where n is the recursion depth,
//!   |V| is total states, and |E| is total arcs across all grammar rules
//! - **Space:** $`O(n \cdot |V|)`$ for the call stack and expanded FST states
//!
//! # On-demand expansion
//!
//! [`LazyReplace`] (OpenFst's delayed `ReplaceFst`) expands a grammar state
//! by state as it is read, under a state budget; it reads any grammar,
//! including recursion that is not right-linear, of which a composition or
//! a search visits only the part it needs. [`replace`] builds the whole
//! machine and refuses a grammar whose expansion is infinite.
//!
//! # Use Cases
//!
//! - **Modular Transducer Construction:** Build complex FSTs from reusable components
//! - **Context-Free Grammar Expansion:** Apply CFG rules to create FST representations
//! - **Recursive Pattern Matching:** Handle recursive linguistic patterns
//! - **Speech Recognition:** Build cascaded recognition networks from sub-networks
//! - **Natural Language Processing:** Construct morphological analyzers hierarchically
//!
//! # Examples
//!
//! ```rust
//! use arcweight::prelude::*;
//! use arcweight::algorithms::{replace, ReplaceFst, ReplaceConfig};
//! use std::collections::HashMap;
//!
//! // Create grammar rules: S -> a B, B -> b
//! let mut rules = HashMap::new();
//!
//! // Rule for 'S': a followed by non-terminal B
//! let mut rule_s = VectorFst::<TropicalWeight>::new();
//! let s0 = rule_s.add_state();
//! let s1 = rule_s.add_state();
//! let s2 = rule_s.add_state();
//! rule_s.set_start(s0);
//! rule_s.set_final(s2, TropicalWeight::one());
//! rule_s.add_arc(s0, Arc::new('a' as u32, 'a' as u32, TropicalWeight::one(), s1));
//! rule_s.add_arc(s1, Arc::new(2, 2, TropicalWeight::one(), s2)); // B = 2
//!
//! // Rule for 'B': just 'b'
//! let mut rule_b = VectorFst::<TropicalWeight>::new();
//! let b0 = rule_b.add_state();
//! let b1 = rule_b.add_state();
//! rule_b.set_start(b0);
//! rule_b.set_final(b1, TropicalWeight::one());
//! rule_b.add_arc(b0, Arc::new('b' as u32, 'b' as u32, TropicalWeight::one(), b1));
//!
//! rules.insert(1, rule_s); // S = 1
//! rules.insert(2, rule_b); // B = 2
//!
//! let replace_fst = ReplaceFst::new(1, rules); // Start from S
//! let result: VectorFst<TropicalWeight> = replace(&replace_fst)?;
//!
//! assert!(result.start().is_some());
//! # Ok::<(), arcweight::Error>(())
//! ```
//!
//! # References
//!
//! - Mohri, M., Pereira, F., and Riley, M. (2002). Weighted finite-state transducers
//!   in speech recognition. *Computer Speech & Language*, 16(1), 69-88.
//!   <https://doi.org/10.1006/csla.2001.0184>
//! - Allauzen, C., Riley, M., Schalkwyk, J., Skut, W., and Mohri, M. (2007).
//!   OpenFst: A general and efficient weighted finite-state transducer library.
//!   In *International Conference on Implementation and Application of Automata*
//!   (pp. 11-23). Springer. <https://doi.org/10.1007/978-3-540-76336-9_3>

use crate::Result;
use crate::arc::Arc;
use crate::fst::{Fst, Label, MutableFst, StateId, VectorFst};
use crate::semiring::Semiring;
use std::collections::{HashMap, HashSet};

/// Configuration for replacement algorithm
#[derive(Debug, Clone)]
pub struct ReplaceConfig {
    /// Maximum replacement depth to prevent infinite recursion
    pub max_depth: usize,
    /// Whether to perform left-to-right or right-to-left replacement
    pub left_to_right: bool,
    /// Enable epsilon removal after replacement
    pub remove_epsilon: bool,
    /// Call stack for detecting cycles
    pub enable_cycle_detection: bool,
    /// Return type: epsilon or explicit
    pub return_arc_type: ReturnArcType,
}

impl Default for ReplaceConfig {
    fn default() -> Self {
        Self {
            max_depth: 100,
            left_to_right: true,
            remove_epsilon: false,
            enable_cycle_detection: true,
            return_arc_type: ReturnArcType::Epsilon,
        }
    }
}

/// Type of arc used for returns from non-terminal replacements
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReturnArcType {
    /// Use epsilon arcs for returns
    Epsilon,
    /// Use explicit return symbols
    Explicit,
}

/// Replace FST implementation for context-free grammar expansion
#[derive(Debug, Clone)]
pub struct ReplaceFst<W: Semiring> {
    /// Root non-terminal symbol
    pub root: Label,
    /// Grammar rules mapping non-terminals to replacement FSTs
    pub rules: HashMap<Label, VectorFst<W>>,
    /// Configuration for replacement algorithm
    pub config: ReplaceConfig,
}

impl<W: Semiring> ReplaceFst<W> {
    /// Returns the symbol tables of the expansion: the root rule's input and
    /// output tables (none when the root has no rule).
    ///
    /// # Errors
    ///
    /// Returns [`Error::IncompatibleSymbols`](crate::Error::IncompatibleSymbols)
    /// when a rule's input or output table is incompatible with the root
    /// rule's (OpenFst's `ReplaceFst` requires every rule to share the root's
    /// tables).
    pub fn symbols(&self) -> Result<[Option<std::sync::Arc<crate::utils::SymbolTable>>; 2]> {
        let Some(root) = self.rules.get(&self.root) else {
            return Ok([None, None]);
        };
        let mut labels: Vec<&Label> = self.rules.keys().collect();
        labels.sort_unstable();
        for l in labels {
            let r = &self.rules[l];
            crate::utils::check_symbols(
                "replace",
                &format!("the input symbol table of rule {l} differs from the root rule's"),
                root.input_symbols(),
                r.input_symbols(),
            )?;
            crate::utils::check_symbols(
                "replace",
                &format!("the output symbol table of rule {l} differs from the root rule's"),
                root.output_symbols(),
                r.output_symbols(),
            )?;
        }
        Ok([
            root.input_symbols().cloned(),
            root.output_symbols().cloned(),
        ])
    }

    /// Create a new replace FST with specified root and grammar rules
    pub fn new(root: Label, rules: HashMap<Label, VectorFst<W>>) -> Self {
        Self {
            root,
            rules,
            config: ReplaceConfig::default(),
        }
    }

    /// Create a new replace FST with custom configuration
    pub fn with_config(
        root: Label,
        rules: HashMap<Label, VectorFst<W>>,
        config: ReplaceConfig,
    ) -> Self {
        Self {
            root,
            rules,
            config,
        }
    }

    /// Returns a cycle of non-terminals that call each other, among the
    /// rules reachable from the root, or `None` when the grammar is not
    /// recursive.
    ///
    /// A rule depends on the non-terminals that label the input side of its
    /// arcs and have rules. The grammar is recursive exactly when this
    /// dependency graph has a cycle reachable from the root; [`replace`]
    /// refuses such a grammar and [`replace_bounded`] expands it to a depth.
    /// This is OpenFst's `ReplaceUtil::CyclicDependencies`, with the cycle
    /// returned.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use arcweight::prelude::*;
    /// use arcweight::algorithms::ReplaceFst;
    /// use std::collections::HashMap;
    ///
    /// let mut a = VectorFst::<TropicalWeight>::new();
    /// let (s0, s1) = (a.add_state(), a.add_state());
    /// a.set_start(s0);
    /// a.set_final(s1, TropicalWeight::one());
    /// a.add_arc(s0, Arc::new(7, 7, TropicalWeight::one(), s1)); // A calls A
    /// let grammar = ReplaceFst::new(7, HashMap::from([(7, a)]));
    /// assert_eq!(grammar.cyclic_dependencies(), Some(vec![7, 7]));
    /// ```
    pub fn cyclic_dependencies(&self) -> Option<Vec<Label>> {
        // depth-first search with colours over the reachable rules.
        fn visit<W: Semiring>(
            nt: Label,
            rules: &HashMap<Label, VectorFst<W>>,
            colour: &mut HashMap<Label, u8>,
            path: &mut Vec<Label>,
        ) -> Option<Vec<Label>> {
            colour.insert(nt, 1);
            path.push(nt);
            let mut called: Vec<Label> = rules[&nt]
                .states()
                .flat_map(|q| rules[&nt].arcs(q).map(|a| a.ilabel).collect::<Vec<_>>())
                .filter(|l| rules.contains_key(l))
                .collect();
            called.sort_unstable();
            called.dedup();
            for c in called {
                match colour.get(&c).copied().unwrap_or(0) {
                    1 => {
                        let i = path.iter().position(|&x| x == c).expect("on the path");
                        let mut cycle = path[i..].to_vec();
                        cycle.push(c);
                        return Some(cycle);
                    }
                    0 => {
                        if let Some(cycle) = visit(c, rules, colour, path) {
                            return Some(cycle);
                        }
                    }
                    _ => {}
                }
            }
            path.pop();
            colour.insert(nt, 2);
            None
        }
        if !self.rules.contains_key(&self.root) {
            return None;
        }
        visit(self.root, &self.rules, &mut HashMap::new(), &mut Vec::new())
    }

    /// Create a simple replace FST with just a root
    pub fn simple(root: Label) -> Self {
        Self {
            root,
            rules: HashMap::new(),
            config: ReplaceConfig::default(),
        }
    }
}

/// Returns the machine in which every non-terminal arc is replaced by the
/// rule for its non-terminal, recursively, starting from the root rule.
///
/// An arc is a *non-terminal arc* when its input label has a rule in
/// [`ReplaceFst::rules`]. The arc `p -N:x/w-> q` is replaced by a copy of the
/// rule for `N`: a call arc from `p` to the copy's start state carrying the
/// weight `w`, and, from every final state of the copy, a return arc to `q`
/// carrying that state's final weight. With [`ReturnArcType::Epsilon`] the
/// call arc reads and writes epsilon, so the non-terminal disappears from
/// both tapes; with [`ReturnArcType::Explicit`] the call arc keeps the arc's
/// labels `N:x`. Return arcs are epsilon arcs. Only the root rule's final
/// states are final in the result. The weighted relation is the context-free
/// substitution of each non-terminal by its rule's relation.
///
/// A root without a rule, or an empty rule set, gives the machine accepting
/// the empty string with weight one.
///
/// # Preconditions
///
/// A grammar whose rules call themselves, directly or through other rules,
/// is context-free and in general has no finite-state expansion. Recursion
/// is accepted when it is *right-linear*: every call on a dependency cycle
/// is a *tail call*, an arc into a state that has no arcs and is final with
/// weight one. A tail call returns to its caller's continuation directly
/// (the caller has nothing left to do), so the call stack stays bounded and
/// the result is a finite machine with cycles: one copy of a rule per
/// (rule, continuation). For any other recursive grammar, with
/// `enable_cycle_detection` (the default) the grammar is refused, naming the
/// cycle and the non-tail call; without it, expansion proceeds until
/// `max_depth` nested calls and is refused there. [`replace_bounded`]
/// expands any recursive grammar to a given nesting depth.
///
/// # Errors
///
/// [`Error::Precondition`](crate::Error::Precondition) for recursion that is
/// not right-linear, or when `max_depth` is exceeded; errors of epsilon removal when
/// `remove_epsilon` is set.
///
/// # Complexity
///
/// Linear in the size of the result, which holds one copy of each rule per
/// call path that reaches it (exponential in the nesting depth in the worst
/// case).
pub fn replace<W, M>(replace_fst: &ReplaceFst<W>) -> Result<M>
where
    W: Semiring + Clone,
    M: MutableFst<W> + Default,
{
    let [isyms, osyms] = replace_fst.symbols()?;
    let mut result = M::default();
    result.set_input_symbols(isyms);
    result.set_output_symbols(osyms);
    if !replace_fst.rules.contains_key(&replace_fst.root) {
        let s0 = result.add_state();
        result.set_start(s0);
        result.set_final(s0, W::one());
        return Ok(result);
    }
    if let Some(cycle) = replace_fst.cyclic_dependencies() {
        // right-linear recursion (every dependency cycle made of tail calls)
        // has a bounded call stack and a finite expansion
        if non_tail_cycle(replace_fst).is_none() {
            return expand_tail_calls(replace_fst, result);
        }
        if replace_fst.config.enable_cycle_detection {
            let (from, to) = non_tail_cycle(replace_fst).expect("checked above");
            return Err(crate::Error::Precondition {
                algorithm: "replace",
                message: format!(
                    "the rules call each other in a cycle {cycle:?}, and the call of {to} from \
                     {from} on a cycle is not a tail call; a recursive grammar that is not \
                     right-linear has no finite-state expansion in general (replace_bounded \
                     expands it to a depth)"
                ),
            });
        }
    }
    expand_root(replace_fst, result, None)
}

/// Whether the non-terminal arc `arc` of `rule` is a tail call: its target
/// has no arcs and is final with weight one, so after the call returns the
/// rule can only return itself.
fn is_tail_call<W: Semiring>(rule: &VectorFst<W>, arc: &Arc<W>) -> bool {
    rule.num_arcs(arc.nextstate) == 0
        && rule
            .final_weight(arc.nextstate)
            .is_some_and(<W as num_traits::One>::is_one)
}

/// A call `from -> to` between rules reachable from the root that is not a
/// tail call and lies on a dependency cycle (`to` reaches `from`), or `None`.
fn non_tail_cycle<W: Semiring>(g: &ReplaceFst<W>) -> Option<(Label, Label)> {
    let calls = |nt: Label| -> Vec<(Label, bool)> {
        let rule = &g.rules[&nt];
        rule.states()
            .flat_map(|q| {
                rule.arcs(q)
                    .filter(|a| g.rules.contains_key(&a.ilabel))
                    .map(|a| (a.ilabel, is_tail_call(rule, &a)))
                    .collect::<Vec<_>>()
            })
            .collect()
    };
    let reaches = |from: Label, target: Label| -> bool {
        let mut seen = HashSet::from([from]);
        let mut stack = vec![from];
        while let Some(nt) = stack.pop() {
            if nt == target {
                return true;
            }
            for (c, _) in calls(nt) {
                if seen.insert(c) {
                    stack.push(c);
                }
            }
        }
        false
    };
    let mut reachable = HashSet::from([g.root]);
    let mut stack = vec![g.root];
    while let Some(nt) = stack.pop() {
        for (c, _) in calls(nt) {
            if reachable.insert(c) {
                stack.push(c);
            }
        }
    }
    let mut order: Vec<Label> = reachable.into_iter().collect();
    order.sort_unstable();
    for nt in order {
        for (c, tail) in calls(nt) {
            if !tail && reaches(c, nt) {
                return Some((nt, c));
            }
        }
    }
    None
}

/// The expansion of a grammar whose recursion is right-linear: one copy of
/// a rule per (rule, continuation), the continuation being the result state
/// its final states return to (`None` for the root, whose final states are
/// final). A non-tail call creates the copy with the call's return state as
/// continuation; a tail call reuses the caller's continuation, so a tail
/// recursion returns to a copy that already exists and closes a cycle.
fn expand_tail_calls<W, M>(g: &ReplaceFst<W>, mut result: M) -> Result<M>
where
    W: Semiring + Clone,
    M: MutableFst<W> + Default,
{
    type Key = (Label, Option<StateId>);
    let mut copies: HashMap<Key, Vec<StateId>> = HashMap::new();
    let mut queue: Vec<Key> = Vec::new();
    let mut copy = |key: Key, result: &mut M, queue: &mut Vec<Key>| -> Vec<StateId> {
        copies
            .entry(key)
            .or_insert_with(|| {
                queue.push(key);
                g.rules[&key.0]
                    .states()
                    .map(|_| result.add_state())
                    .collect()
            })
            .clone()
    };
    let root_map = copy((g.root, None), &mut result, &mut queue);
    let root_rule = &g.rules[&g.root];
    match root_rule.start() {
        Some(s) => result.set_start(root_map[s as usize]),
        None => return Ok(result),
    }
    while let Some(key) = queue.pop() {
        let (nt, cont) = key;
        let rule = &g.rules[&nt];
        let map = copy(key, &mut result, &mut queue);
        for p in rule.states() {
            for arc in rule.arcs(p) {
                let from = map[p as usize];
                let to = map[arc.nextstate as usize];
                let Some(callee) = g.rules.get(&arc.ilabel) else {
                    result.add_arc(
                        from,
                        Arc::new(arc.ilabel, arc.olabel, arc.weight.clone(), to),
                    );
                    continue;
                };
                let Some(callee_start) = callee.start() else {
                    continue; // the empty relation: the arc carries no path
                };
                let callee_cont = if is_tail_call(rule, &arc) {
                    cont
                } else {
                    Some(to)
                };
                let sub = copy((arc.ilabel, callee_cont), &mut result, &mut queue);
                let (il, ol) = match g.config.return_arc_type {
                    ReturnArcType::Epsilon => (0, 0),
                    ReturnArcType::Explicit => (arc.ilabel, arc.olabel),
                };
                result.add_arc(
                    from,
                    Arc::new(il, ol, arc.weight.clone(), sub[callee_start as usize]),
                );
            }
            if let Some(w) = rule.final_weight(p) {
                match cont {
                    None => result.set_final(map[p as usize], w.clone()),
                    Some(t) => result.add_arc(map[p as usize], Arc::new(0, 0, w.clone(), t)),
                }
            }
        }
    }
    if g.config.remove_epsilon {
        result = crate::algorithms::remove_epsilons(&result)?;
    }
    Ok(result)
}

/// Returns the machine of every derivation of the grammar whose calls are
/// nested at most `max_depth` deep.
///
/// The root rule is at depth 0, and a call made from a rule at depth `d` is
/// at depth `d + 1`. This is [`replace`] with every non-terminal arc at
/// depth `max_depth + 1` dropped, so the weighted relation is the sum over
/// the derivations of nesting depth at most `max_depth`: for a
/// non-recursive grammar whose depth is at most `max_depth` it equals
/// [`replace`]'s, and for a recursive grammar it is the part of the
/// context-free relation those derivations give. Recursive grammars are
/// accepted; `config.enable_cycle_detection` and `config.max_depth` are not
/// consulted.
///
/// OpenFst's eager `Replace` has no counterpart for recursive grammars
/// (`ReplaceUtil::CyclicDependencies` reports them as unexpandable); its
/// delayed `ReplaceFst` explores them on demand, which corresponds to this
/// expansion for the paths of bounded depth.
///
/// # Examples
///
/// ```rust
/// use arcweight::prelude::*;
/// use arcweight::algorithms::{ReplaceFst, replace, replace_bounded};
/// use std::collections::HashMap;
///
/// // S -> a S b | (empty): the language of a^n b^n, which is not regular.
/// let mut s = VectorFst::<BooleanWeight>::new();
/// let q: Vec<_> = (0..4).map(|_| s.add_state()).collect();
/// s.set_start(q[0]);
/// s.set_final(q[0], BooleanWeight::one());
/// s.set_final(q[3], BooleanWeight::one());
/// s.add_arc(q[0], Arc::new(1, 1, BooleanWeight::one(), q[1]));
/// s.add_arc(q[1], Arc::new(100, 100, BooleanWeight::one(), q[2]));
/// s.add_arc(q[2], Arc::new(2, 2, BooleanWeight::one(), q[3]));
/// let grammar = ReplaceFst::new(100, HashMap::from([(100, s)]));
///
/// // calls nested at most two deep: "", "a b", and "a a b b".
/// let m: VectorFst<BooleanWeight> = replace_bounded(&grammar, 2)?;
/// let mut strings: Vec<Vec<u32>> = m
///     .paths_iter()
///     .map(|p| p.input_labels().into_iter().filter(|&l| l != 0).collect())
///     .collect();
/// strings.sort();
/// assert_eq!(strings, vec![vec![], vec![1, 1, 2, 2], vec![1, 2]]);
/// // the eager expansion refuses the recursive grammar.
/// assert!(replace::<BooleanWeight, VectorFst<_>>(&grammar).is_err());
/// # Ok::<(), arcweight::Error>(())
/// ```
///
/// # Errors
///
/// Errors of epsilon removal when `config.remove_epsilon` is set.
///
/// # Complexity
///
/// Linear in the size of the result, which holds one copy of each rule per
/// call path of depth at most `max_depth`: up to $`b^{d}`$ copies for a
/// rule with `b` non-terminal arcs and depth `d`.
pub fn replace_bounded<W, M>(replace_fst: &ReplaceFst<W>, max_depth: usize) -> Result<M>
where
    W: Semiring + Clone,
    M: MutableFst<W> + Default,
{
    let [isyms, osyms] = replace_fst.symbols()?;
    let mut result = M::default();
    result.set_input_symbols(isyms);
    result.set_output_symbols(osyms);
    if !replace_fst.rules.contains_key(&replace_fst.root) {
        return replace(replace_fst);
    }
    expand_root(replace_fst, result, Some(max_depth))
}

fn expand_root<W, M>(replace_fst: &ReplaceFst<W>, mut result: M, bound: Option<usize>) -> Result<M>
where
    W: Semiring + Clone,
    M: MutableFst<W> + Default,
{
    let root_fst = &replace_fst.rules[&replace_fst.root];
    let mut stack = vec![replace_fst.root];
    let map = expand(
        root_fst,
        &mut result,
        &replace_fst.rules,
        &mut stack,
        &replace_fst.config,
        bound,
    )?;
    if let Some(start) = root_fst.start() {
        result.set_start(map[start as usize]);
    }
    for q in root_fst.states() {
        if let Some(w) = root_fst.final_weight(q) {
            result.set_final(map[q as usize], w.clone());
        }
    }
    if replace_fst.config.remove_epsilon {
        result = crate::algorithms::remove_epsilons(&result)?;
    }
    Ok(result)
}

/// Copies `fst` into `result`, expanding its non-terminal arcs, and returns
/// the state map. Final weights are not set: the caller decides whether the
/// copy's final states are final (the root) or return to a caller.
fn expand<W, M>(
    fst: &VectorFst<W>,
    result: &mut M,
    rules: &HashMap<Label, VectorFst<W>>,
    stack: &mut Vec<Label>,
    config: &ReplaceConfig,
    bound: Option<usize>,
) -> Result<Vec<StateId>>
where
    W: Semiring + Clone,
    M: MutableFst<W>,
{
    let map: Vec<StateId> = fst.states().map(|_| result.add_state()).collect();
    for p in fst.states() {
        for arc in fst.arcs(p) {
            let from = map[p as usize];
            let to = map[arc.nextstate as usize];
            let Some(rule) = rules.get(&arc.ilabel) else {
                result.add_arc(
                    from,
                    Arc::new(arc.ilabel, arc.olabel, arc.weight.clone(), to),
                );
                continue;
            };
            if let Some(d) = bound {
                // the call would be at nesting depth stack.len(): beyond the
                // bound its derivations are not part of the result.
                if stack.len() > d {
                    continue;
                }
            } else if config.enable_cycle_detection && stack.contains(&arc.ilabel) {
                return Err(crate::Error::Precondition {
                    algorithm: "replace",
                    message: format!(
                        "non-terminal {} calls itself through {:?}; a recursive grammar has no \
                         finite-state expansion in general",
                        arc.ilabel, stack
                    ),
                });
            }
            if bound.is_none() && stack.len() >= config.max_depth {
                return Err(crate::Error::Precondition {
                    algorithm: "replace",
                    message: format!("maximum replacement depth {} exceeded", config.max_depth),
                });
            }
            let Some(rule_start) = rule.start() else {
                // a rule without a start state has the empty relation: the
                // arc carries no path
                continue;
            };
            stack.push(arc.ilabel);
            let sub = expand(rule, result, rules, stack, config, bound)?;
            stack.pop();
            let (il, ol) = match config.return_arc_type {
                ReturnArcType::Epsilon => (0, 0),
                ReturnArcType::Explicit => (arc.ilabel, arc.olabel),
            };
            result.add_arc(
                from,
                Arc::new(il, ol, arc.weight.clone(), sub[rule_start as usize]),
            );
            for q in rule.states() {
                if let Some(fw) = rule.final_weight(q) {
                    result.add_arc(sub[q as usize], Arc::new(0, 0, fw.clone(), to));
                }
            }
        }
    }
    Ok(map)
}

/// Checks that every rule of a grammar is a usable machine.
///
/// Each rule must have at least one state, a start state, and every state
/// reachable from its start. An empty grammar passes.
///
/// # Errors
///
/// Returns [`Error::Algorithm`](crate::Error::Algorithm) naming the first
/// rule found with no states, no start state, or a state unreachable from
/// its start.
///
/// # Examples
///
/// ```
/// use arcweight::prelude::*;
/// use arcweight::algorithms::validate_grammar;
/// use std::collections::HashMap;
///
/// let mut rule = VectorFst::<TropicalWeight>::new();
/// let s = rule.add_state();
/// rule.set_start(s);
/// rule.set_final(s, TropicalWeight::one());
/// let mut rules = HashMap::new();
/// rules.insert(100, rule);
/// assert!(validate_grammar(&rules).is_ok());
///
/// // a rule with a state its start cannot reach
/// rules.get_mut(&100).unwrap().add_state();
/// assert!(validate_grammar(&rules).is_err());
/// ```
pub fn validate_grammar<W>(rules: &HashMap<Label, VectorFst<W>>) -> Result<()>
where
    W: Semiring,
{
    // Check for empty rules
    if rules.is_empty() {
        return Ok(()); // Empty grammar is valid
    }

    // Check each rule FST for basic validity
    for (label, fst) in rules {
        if fst.num_states() == 0 {
            return Err(crate::Error::Algorithm(format!(
                "Rule for label {label} has no states"
            )));
        }

        if fst.start().is_none() {
            return Err(crate::Error::Algorithm(format!(
                "Rule for label {label} has no start state"
            )));
        }

        // Check that FST is connected
        let mut reachable = HashSet::new();
        if let Some(start) = fst.start() {
            compute_reachable_states(fst, start, &mut reachable);
        }

        if reachable.len() != fst.num_states() {
            return Err(crate::Error::Algorithm(format!(
                "Rule for label {label} has unreachable states"
            )));
        }
    }

    Ok(())
}

/// Compute reachable states from a start state
fn compute_reachable_states<W, F>(fst: &F, start: StateId, reachable: &mut HashSet<StateId>)
where
    W: Semiring,
    F: Fst<W>,
{
    let mut stack = vec![start];

    while let Some(state) = stack.pop() {
        if reachable.insert(state) {
            for arc in fst.arcs(state) {
                stack.push(arc.nextstate);
            }
        }
    }
}

/// Returns the grammar whose rule for each label accepts one string.
///
/// The rule for `label` is the string acceptor of `string_rules[label]`:
/// one arc per character, labelled on both tapes by the character's
/// Unicode scalar value, weight one, ending in a final state of weight one
/// (the empty string gives a single final start state). A character whose
/// value is itself a rule label is a call to that rule when the grammar is
/// expanded, so `root` and the other rule labels should lie outside the
/// characters used, or be chosen to be called.
///
/// # Errors
///
/// This function does not fail; it returns `Result` as the other grammar
/// constructors do.
///
/// # Examples
///
/// ```
/// use arcweight::prelude::*;
/// use arcweight::algorithms::{from_string_rules, replace};
/// use std::collections::HashMap;
///
/// // rule 1000 reads "ab", then calls rule 1001, which reads "c"
/// let mut rules = HashMap::new();
/// rules.insert(1000, format!("ab{}", char::from_u32(1001).unwrap()));
/// rules.insert(1001, "c".to_string());
/// let grammar = from_string_rules::<TropicalWeight>(1000, rules)?;
/// let expanded: VectorFst<TropicalWeight> = replace(&grammar)?;
/// // the expansion is one path; read its symbols, skipping the epsilon
/// // arcs of the call and the return
/// let mut q = expanded.start().unwrap();
/// let mut read = Vec::new();
/// while let Some(a) = expanded.arcs(q).next() {
///     if a.ilabel != 0 {
///         read.push(char::from_u32(a.ilabel).unwrap());
///     }
///     q = a.nextstate;
/// }
/// assert_eq!(read, vec!['a', 'b', 'c']);
/// assert!(expanded.is_final(q));
/// # Ok::<(), arcweight::Error>(())
/// ```
pub fn from_string_rules<W>(
    root: Label,
    string_rules: HashMap<Label, String>,
) -> Result<ReplaceFst<W>>
where
    W: Semiring + Clone,
{
    let mut rules = HashMap::new();

    for (label, string) in string_rules {
        let fst = create_string_fst(&string)?;
        rules.insert(label, fst);
    }

    Ok(ReplaceFst::new(root, rules))
}

/// Create an FST from a string
fn create_string_fst<W>(string: &str) -> Result<VectorFst<W>>
where
    W: Semiring + Clone,
{
    let mut fst = VectorFst::new();

    if string.is_empty() {
        // Empty string FST
        let s0 = fst.add_state();
        fst.set_start(s0);
        fst.set_final(s0, W::one());
        return Ok(fst);
    }

    let chars: Vec<char> = string.chars().collect();
    let mut states = Vec::new();

    // Create states
    for _ in 0..=chars.len() {
        states.push(fst.add_state());
    }

    fst.set_start(states[0]);
    fst.set_final(states[chars.len()], W::one());

    // Create arcs for each character
    for (i, &ch) in chars.iter().enumerate() {
        let label = ch as u32;
        fst.add_arc(states[i], Arc::new(label, label, W::one(), states[i + 1]));
    }

    Ok(fst)
}

/// A grammar expanded on demand: OpenFst's delayed `ReplaceFst`.
///
/// A state stands for a call stack, a rule, and a state of that rule. Its
/// arcs are computed when first read and cached: an arc of the rule that
/// reads a terminal moves within the rule; an arc labelled by a
/// non-terminal `N` becomes a call arc (epsilon on both tapes with
/// [`ReturnArcType::Epsilon`], the arc's labels with
/// [`ReturnArcType::Explicit`]) with the arc's weight to the start of `N`'s
/// rule, pushing the arc's target as the return address; a final state of
/// a called rule gets an epsilon arc with its final weight to the return
/// address; only final states of the root, with an empty stack, are final.
/// A tail call (the eager [`replace`]'s definition: its target has no arcs
/// and final weight one) pushes nothing, so a right-linear grammar has
/// finitely many states, as in [`replace`]. Any other recursion has
/// infinitely many states, of which a reader visits only the part it
/// needs: composing with a machine that reads a bounded part
/// ([`LazyCompose`](crate::algorithms::compose::LazyCompose) takes a
/// `LazyReplace` as an operand, since it is an
/// [`ArcSource`](crate::algorithms::compose::ArcSource)) or a search.
///
/// The relation is the grammar's context-free substitution, the relation
/// of [`replace`] wherever that is defined. States are numbered in the
/// order they are discovered. [`ReplaceConfig::remove_epsilon`] applies
/// to [`Self::materialize`] only; [`ReplaceConfig::max_depth`] and cycle
/// detection do not apply (the state budget bounds the expansion).
///
/// A state's arcs and final weight, once computed, are kept for the life
/// of the expansion and never evicted, so memory grows with the states
/// read, up to the `max_states` budget.
///
/// # Errors
///
/// Reading a state fails with [`crate::Error::BudgetExceeded`] when it
/// would create more than `max_states` states.
///
/// # Complexity
///
/// Each state read for the first time costs time linear in its rule
/// state's arcs; memory is linear in the states and arcs read.
///
/// # Examples
///
/// ```
/// use arcweight::prelude::*;
/// use arcweight::algorithms::{LazyReplace, ReplaceFst};
/// use arcweight::algorithms::compose::ArcSource;
/// use std::collections::HashMap;
///
/// # fn main() -> arcweight::Result<()> {
/// // S -> 1 S 2 | eps (not right-linear: replace refuses it)
/// let mut s = VectorFst::<TropicalWeight>::new();
/// let (a, b, c, d) = (s.add_state(), s.add_state(), s.add_state(), s.add_state());
/// s.set_start(a);
/// s.set_final(a, TropicalWeight::one());
/// s.set_final(d, TropicalWeight::one());
/// s.add_arc(a, Arc::new(1, 1, TropicalWeight::one(), b));
/// s.add_arc(b, Arc::new(100, 100, TropicalWeight::one(), c));
/// s.add_arc(c, Arc::new(2, 2, TropicalWeight::one(), d));
/// let grammar = ReplaceFst::new(100, HashMap::from([(100, s)]));
/// let lazy = LazyReplace::new(&grammar, 1_000)?;
/// // the start state is final (the empty string) and reads 1
/// let start = lazy.start()?.unwrap();
/// assert!(lazy.final_weight(start)?.is_some());
/// assert_eq!(lazy.arcs(start)?.len(), 1);
/// // the whole machine is infinite: materializing it exceeds the budget
/// assert!(lazy.materialize::<VectorFst<TropicalWeight>>().is_err());
/// # Ok(())
/// # }
/// ```
pub struct LazyReplace<'a, W: Semiring> {
    grammar: &'a ReplaceFst<W>,
    /// the rules in a fixed order, and the index of each non-terminal.
    rules: Vec<&'a VectorFst<W>>,
    index: HashMap<Label, u32>,
    root: Option<u32>,
    max_states: usize,
    inner: std::sync::Mutex<LazyReplaceInner<W>>,
    /// the root rule's input and output tables
    symbols: [Option<std::sync::Arc<crate::utils::SymbolTable>>; 2],
}

/// A cached state: its arcs and its final weight.
type Expansion<W> = (Vec<Arc<W>>, Option<W>);

struct LazyReplaceInner<W: Semiring> {
    /// per state: (stack frame, rule, rule state).
    states: Vec<(u32, u32, StateId)>,
    ids: HashMap<(u32, u32, StateId), StateId>,
    /// frame 0 is the empty stack; others are (parent, caller rule, return state).
    frames: Vec<(u32, u32, StateId)>,
    frame_ids: HashMap<(u32, u32, StateId), u32>,
    cache: Vec<Option<Expansion<W>>>,
}

impl<W: Semiring> std::fmt::Debug for LazyReplace<'_, W> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LazyReplace")
            .field("root", &self.grammar.root)
            .field("max_states", &self.max_states)
            .finish_non_exhaustive()
    }
}

impl<'a, W: Semiring> LazyReplace<'a, W> {
    /// Prepares the on-demand expansion of `grammar`, creating at most
    /// `max_states` states.
    ///
    /// # Errors
    ///
    /// [`crate::Error::BudgetExceeded`] when `max_states` is zero and the
    /// grammar has a start state.
    pub fn new(grammar: &'a ReplaceFst<W>, max_states: usize) -> Result<Self> {
        let mut labels: Vec<Label> = grammar.rules.keys().copied().collect();
        labels.sort_unstable();
        let rules: Vec<&VectorFst<W>> = labels.iter().map(|l| &grammar.rules[l]).collect();
        let index: HashMap<Label, u32> = labels
            .iter()
            .enumerate()
            .map(|(i, &l)| (l, i as u32))
            .collect();
        let root = index.get(&grammar.root).copied();
        let symbols = grammar.symbols()?;
        let lazy = LazyReplace {
            symbols,
            grammar,
            rules,
            index,
            root,
            max_states,
            inner: std::sync::Mutex::new(LazyReplaceInner {
                states: Vec::new(),
                ids: HashMap::new(),
                frames: vec![(0, 0, 0)],
                frame_ids: HashMap::new(),
                cache: Vec::new(),
            }),
        };
        // the start state is state 0
        lazy.start_state()?;
        Ok(lazy)
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, LazyReplaceInner<W>> {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn start_state(&self) -> Result<Option<StateId>> {
        let mut inner = self.lock();
        match self.root {
            // a grammar without its root rule: one final state (as replace)
            None => {
                if inner.states.is_empty() {
                    self.intern(&mut inner, (0, u32::MAX, 0))?;
                }
                Ok(Some(0))
            }
            Some(r) => match self.rules[r as usize].start() {
                None => Ok(None),
                Some(s) => self.intern(&mut inner, (0, r, s)).map(Some),
            },
        }
    }

    fn intern(&self, inner: &mut LazyReplaceInner<W>, key: (u32, u32, StateId)) -> Result<StateId> {
        if let Some(&s) = inner.ids.get(&key) {
            return Ok(s);
        }
        if inner.states.len() >= self.max_states {
            return Err(crate::Error::BudgetExceeded {
                algorithm: "replace (on demand)",
                limit: self.max_states,
            });
        }
        let s = inner.states.len() as StateId;
        inner.states.push(key);
        inner.ids.insert(key, s);
        inner.cache.push(None);
        Ok(s)
    }

    fn frame(inner: &mut LazyReplaceInner<W>, key: (u32, u32, StateId)) -> u32 {
        if let Some(&f) = inner.frame_ids.get(&key) {
            return f;
        }
        let f = inner.frames.len() as u32;
        inner.frames.push(key);
        inner.frame_ids.insert(key, f);
        f
    }

    /// Computes and caches the arcs and final weight of `state`.
    fn expansion(&self, state: StateId) -> Result<Expansion<W>> {
        let mut inner = self.lock();
        let Some(&(frame, r, q)) = inner.states.get(state as usize) else {
            return Err(crate::Error::InvalidOperation(format!(
                "state {state} has not been reached"
            )));
        };
        if let Some(e) = &inner.cache[state as usize] {
            return Ok(e.clone());
        }
        if r == u32::MAX {
            let e = (Vec::new(), Some(W::one()));
            inner.cache[state as usize] = Some(e.clone());
            return Ok(e);
        }
        let rule = self.rules[r as usize];
        let mut arcs = Vec::with_capacity(rule.num_arcs(q) + 1);
        for arc in rule.arcs(q) {
            match self.index.get(&arc.ilabel) {
                None => {
                    let t = self.intern(&mut inner, (frame, r, arc.nextstate))?;
                    arcs.push(Arc::new(arc.ilabel, arc.olabel, arc.weight.clone(), t));
                }
                Some(&callee) => {
                    let Some(cs) = self.rules[callee as usize].start() else {
                        continue; // an empty rule: no path
                    };
                    let f = if is_tail_call(rule, &arc) {
                        frame
                    } else {
                        Self::frame(&mut inner, (frame, r, arc.nextstate))
                    };
                    let t = self.intern(&mut inner, (f, callee, cs))?;
                    let (il, ol) = match self.grammar.config.return_arc_type {
                        ReturnArcType::Epsilon => (0, 0),
                        ReturnArcType::Explicit => (arc.ilabel, arc.olabel),
                    };
                    arcs.push(Arc::new(il, ol, arc.weight.clone(), t));
                }
            }
        }
        let mut fin = None;
        if let Some(fw) = rule.final_weight(q) {
            if frame == 0 {
                fin = Some(fw.clone());
            } else {
                let (parent, caller, ret) = inner.frames[frame as usize];
                let t = self.intern(&mut inner, (parent, caller, ret))?;
                arcs.push(Arc::new(0, 0, fw.clone(), t));
            }
        }
        let e = (arcs, fin);
        inner.cache[state as usize] = Some(e.clone());
        Ok(e)
    }

    /// Returns the number of states created so far.
    pub fn num_expanded(&self) -> usize {
        self.lock().states.len()
    }

    /// Returns the call stack of `state`, innermost call last, as the
    /// (calling non-terminal's rule, return state) pairs, and the
    /// non-terminal and rule state it is at; `None` for a state not yet
    /// reached.
    pub fn call_stack(&self, state: StateId) -> Option<(Vec<(Label, StateId)>, Label, StateId)> {
        let labels: Vec<Label> = {
            let mut l: Vec<Label> = self.grammar.rules.keys().copied().collect();
            l.sort_unstable();
            l
        };
        let inner = self.lock();
        let &(mut frame, r, q) = inner.states.get(state as usize)?;
        let mut stack = Vec::new();
        while frame != 0 {
            let (parent, caller, ret) = inner.frames[frame as usize];
            stack.push((labels[caller as usize], ret));
            frame = parent;
        }
        stack.reverse();
        let nt = if r == u32::MAX {
            self.grammar.root
        } else {
            labels[r as usize]
        };
        Some((stack, nt, q))
    }

    /// Expands every state reachable from the start state into a machine,
    /// numbered in breadth-first order (the order of discovery), then
    /// removes epsilon arcs when [`ReplaceConfig::remove_epsilon`] is set.
    ///
    /// # Errors
    ///
    /// [`crate::Error::BudgetExceeded`] when the expansion exceeds the state
    /// budget (always, for a grammar with recursion other than tail calls
    /// that is reachable), and the errors of epsilon removal.
    pub fn materialize<M: MutableFst<W> + Default>(&self) -> Result<M> {
        let mut out = M::default();
        out.set_input_symbols(self.symbols[0].clone());
        out.set_output_symbols(self.symbols[1].clone());
        let Some(start) = self.start_state()? else {
            return Ok(out);
        };
        debug_assert_eq!(start, 0);
        let mut s = 0usize;
        while s < self.num_expanded() {
            let (arcs, fin) = self.expansion(s as StateId)?;
            while out.num_states() < self.num_expanded() {
                out.add_state();
            }
            for a in arcs {
                out.add_arc(s as StateId, a);
            }
            if let Some(w) = fin {
                out.set_final(s as StateId, w);
            }
            s += 1;
        }
        out.set_start(start);
        if self.grammar.config.remove_epsilon {
            out = crate::algorithms::remove_epsilons(&out)?;
        }
        Ok(out)
    }
}

impl<W: Semiring> crate::algorithms::compose::ArcSource<W> for LazyReplace<'_, W> {
    fn input_symbols(&self) -> Option<&std::sync::Arc<crate::utils::SymbolTable>> {
        self.symbols[0].as_ref()
    }

    fn output_symbols(&self) -> Option<&std::sync::Arc<crate::utils::SymbolTable>> {
        self.symbols[1].as_ref()
    }

    fn start(&self) -> Result<Option<StateId>> {
        self.start_state()
    }

    fn final_weight(&self, state: StateId) -> Result<Option<W>> {
        Ok(self.expansion(state)?.1)
    }

    fn arcs(&self, state: StateId) -> Result<std::borrow::Cow<'_, [Arc<W>]>> {
        Ok(std::borrow::Cow::Owned(self.expansion(state)?.0))
    }

    fn num_leaves(&self) -> usize {
        1
    }

    /// An acceptor when every rule is a known acceptor: the expansion's
    /// arcs are rule arcs, call arcs with a rule arc's labels or `0:0`, and
    /// return arcs `0:0`. Otherwise unknown without expansion.
    fn known_acceptor(&self) -> Result<Option<bool>> {
        let flag = crate::properties::PropertyFlags::ACCEPTOR;
        let all = self.rules.iter().all(|r| {
            let p = r.properties();
            p.known.contains(flag) && p.properties.contains(flag)
        });
        Ok(all.then_some(true))
    }

    fn leaf_states(&self, state: StateId, out: &mut Vec<StateId>) -> Result<()> {
        out.push(state);
        Ok(())
    }

    fn filter_states(&self, _state: StateId, _out: &mut Vec<u32>) -> Result<()> {
        Ok(())
    }

    fn final_leaves(&self, state: StateId, visit: &mut dyn FnMut(usize, StateId)) -> Result<()> {
        if self.expansion(state)?.1.is_some() {
            visit(0, state);
        }
        Ok(())
    }

    fn final_arc_leaves(
        &self,
        _state: StateId,
        _visit: &mut dyn FnMut(usize, crate::algorithms::compose::ArcRef),
    ) -> Result<()> {
        // The expansion is its own single leaf, so its final weights are its own.
        Ok(())
    }

    fn arc_leaves(
        &self,
        state: StateId,
        position: u32,
        visit: &mut dyn FnMut(usize, crate::algorithms::compose::ArcRef),
    ) -> Result<()> {
        visit(0, crate::algorithms::compose::ArcRef { state, position });
        Ok(())
    }
}

impl<W: Semiring> ReplaceFst<W> {
    /// Returns the on-demand expansion of this grammar with at most
    /// `max_states` states; see [`LazyReplace`].
    ///
    /// # Errors
    ///
    /// As [`LazyReplace::new`].
    pub fn lazy(&self, max_states: usize) -> Result<LazyReplace<'_, W>> {
        LazyReplace::new(self, max_states)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prelude::*;

    #[test]
    fn test_replace_fst_simple() {
        let replace_fst = ReplaceFst::<TropicalWeight>::simple(42);
        assert_eq!(replace_fst.root, 42);
        assert!(replace_fst.rules.is_empty());
    }

    #[test]
    fn test_replace_config() {
        let config = ReplaceConfig {
            max_depth: 50,
            left_to_right: false,
            remove_epsilon: true,
            enable_cycle_detection: false,
            return_arc_type: ReturnArcType::Explicit,
        };

        assert_eq!(config.max_depth, 50);
        assert!(!config.left_to_right);
        assert!(config.remove_epsilon);
        assert!(!config.enable_cycle_detection);
        assert_eq!(config.return_arc_type, ReturnArcType::Explicit);
    }

    #[test]
    fn test_replace_basic() {
        let replace_fst = ReplaceFst::<TropicalWeight>::simple(1);
        let result: VectorFst<TropicalWeight> = replace(&replace_fst).unwrap();

        assert!(result.start().is_some());
        assert_eq!(result.num_states(), 1);

        let start_state = result.start().unwrap();
        assert!(result.is_final(start_state));
        assert_eq!(
            result.final_weight(start_state),
            Some(&TropicalWeight::one())
        );
    }

    #[test]
    fn test_replace_with_rules() {
        let mut rules = HashMap::new();

        // Create a simple rule: 1 -> "a"
        let mut rule_fst = VectorFst::<TropicalWeight>::new();
        let s0 = rule_fst.add_state();
        let s1 = rule_fst.add_state();
        rule_fst.set_start(s0);
        rule_fst.set_final(s1, TropicalWeight::one());
        rule_fst.add_arc(
            s0,
            Arc::new('a' as u32, 'a' as u32, TropicalWeight::one(), s1),
        );

        rules.insert(1, rule_fst);

        let replace_fst = ReplaceFst::new(1, rules);
        let result: VectorFst<TropicalWeight> = replace(&replace_fst).unwrap();

        assert!(result.start().is_some());
        assert!(result.num_states() >= 2);
    }

    #[test]
    fn test_replace_with_config() {
        let mut rules = HashMap::new();

        let mut rule_fst = VectorFst::<TropicalWeight>::new();
        let s0 = rule_fst.add_state();
        let s1 = rule_fst.add_state();
        rule_fst.set_start(s0);
        rule_fst.set_final(s1, TropicalWeight::one());
        rule_fst.add_arc(
            s0,
            Arc::new('b' as u32, 'b' as u32, TropicalWeight::one(), s1),
        );

        rules.insert(2, rule_fst);

        let config = ReplaceConfig {
            max_depth: 10,
            remove_epsilon: true,
            ..Default::default()
        };

        let replace_fst = ReplaceFst::with_config(2, rules, config);
        let result: VectorFst<TropicalWeight> = replace(&replace_fst).unwrap();

        assert!(result.start().is_some());
    }

    #[test]
    fn test_replace_context() {
        // A calls B calls A, each call the whole rule (a tail call): the
        // recursion is right-linear and is expanded; A's language is the least
        // solution of L = L, the empty language, so the result has no
        // accepting path. A calls B twice (no recursion) is expanded twice.
        let rule = |calls: &[Label]| {
            let mut f = VectorFst::<TropicalWeight>::new();
            let mut q = f.add_state();
            f.set_start(q);
            for &c in calls {
                let n = f.add_state();
                f.add_arc(q, Arc::new(c, c, TropicalWeight::one(), n));
                q = n;
            }
            f.set_final(q, TropicalWeight::one());
            f
        };
        let mut rules = HashMap::new();
        rules.insert(1, rule(&[2]));
        rules.insert(2, rule(&[1]));
        let r: VectorFst<TropicalWeight> = replace(&ReplaceFst::new(1, rules)).unwrap();
        let d: Vec<TropicalWeight> = crate::algorithms::shortest_distance(&r).unwrap();
        let total = r
            .states()
            .filter_map(|q| r.final_weight(q).map(|f| d[q as usize].times(f)))
            .fold(TropicalWeight::zero(), |a, b| a.plus(&b));
        assert!(num_traits::Zero::is_zero(&total));
        // with a call that is not a tail call (B calls A, then reads 3) the
        // recursion is not right-linear and is refused.
        let mut rules = HashMap::new();
        rules.insert(1, rule(&[2]));
        rules.insert(2, rule(&[1, 3]));
        let r = replace::<TropicalWeight, VectorFst<TropicalWeight>>(&ReplaceFst::new(1, rules));
        assert!(matches!(r, Err(crate::Error::Precondition { .. })));

        let mut rules = HashMap::new();
        rules.insert(1, rule(&[2, 2]));
        rules.insert(2, rule(&[7]));
        let r: VectorFst<TropicalWeight> = replace(&ReplaceFst::new(1, rules)).unwrap();
        // two copies of rule 2 (2 states each) plus rule 1's 3 states
        assert_eq!(r.num_states(), 7);
        let labels: Vec<Label> = r
            .states()
            .flat_map(|q| r.arcs(q).map(|a| a.ilabel).collect::<Vec<_>>())
            .filter(|&l| l != 0)
            .collect();
        assert_eq!(labels, vec![7, 7]);
    }

    #[test]
    fn test_validate_grammar() {
        let mut rules = HashMap::new();

        // Valid rule
        let mut rule_fst = VectorFst::<TropicalWeight>::new();
        let s0 = rule_fst.add_state();
        let s1 = rule_fst.add_state();
        rule_fst.set_start(s0);
        rule_fst.set_final(s1, TropicalWeight::one());
        rule_fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::one(), s1));

        rules.insert(1, rule_fst);

        assert!(validate_grammar(&rules).is_ok());

        // Invalid rule - no start state
        let mut invalid_fst = VectorFst::<TropicalWeight>::new();
        invalid_fst.add_state();
        rules.insert(2, invalid_fst);

        assert!(validate_grammar(&rules).is_err());
    }

    #[test]
    fn test_create_string_fst() {
        let fst: VectorFst<TropicalWeight> = create_string_fst("abc").unwrap();

        assert!(fst.start().is_some());
        assert_eq!(fst.num_states(), 4); // 3 chars + final state

        // Test empty string
        let empty_fst: VectorFst<TropicalWeight> = create_string_fst("").unwrap();
        assert_eq!(empty_fst.num_states(), 1);
        assert!(empty_fst.is_final(empty_fst.start().unwrap()));
    }

    #[test]
    fn test_from_string_rules() {
        let mut string_rules = HashMap::new();
        string_rules.insert(1, "hello".to_string());
        string_rules.insert(2, "world".to_string());

        let replace_fst: ReplaceFst<TropicalWeight> = from_string_rules(1, string_rules).unwrap();

        assert_eq!(replace_fst.root, 1);
        assert_eq!(replace_fst.rules.len(), 2);

        let result: VectorFst<TropicalWeight> = replace(&replace_fst).unwrap();
        assert!(result.start().is_some());
    }

    #[test]
    fn test_return_arc_types() {
        assert_eq!(ReturnArcType::Epsilon, ReturnArcType::Epsilon);
        assert_ne!(ReturnArcType::Epsilon, ReturnArcType::Explicit);
    }

    #[test]
    fn test_epsilon_closure() {
        // with remove_epsilon, the call and return arcs are removed and their
        // weights folded in: root 0 -N/0.5-> 1 (final 0), rule N: 0 -a/1-> 1
        // (final 0.25). Relation {a: 1.75}, no epsilon arc left.
        let mut root = VectorFst::<TropicalWeight>::new();
        root.add_state();
        root.add_state();
        root.set_start(0);
        root.set_final(1, TropicalWeight::new(0.0));
        root.add_arc(0, Arc::new(9, 9, TropicalWeight::new(0.5), 1));
        let mut rule = VectorFst::<TropicalWeight>::new();
        rule.add_state();
        rule.add_state();
        rule.set_start(0);
        rule.set_final(1, TropicalWeight::new(0.25));
        rule.add_arc(0, Arc::new(5, 5, TropicalWeight::new(1.0), 1));
        let mut rules = HashMap::new();
        rules.insert(1, root);
        rules.insert(9, rule);
        let config = ReplaceConfig {
            remove_epsilon: true,
            ..Default::default()
        };
        let r: VectorFst<TropicalWeight> =
            replace(&ReplaceFst::with_config(1, rules, config)).unwrap();
        let s = r.start().unwrap();
        let arcs: Vec<_> = r.arcs(s).collect();
        assert_eq!(arcs.len(), 1);
        assert_eq!((arcs[0].ilabel, arcs[0].olabel), (5, 5));
        let total = arcs[0]
            .weight
            .times(r.final_weight(arcs[0].nextstate).unwrap());
        assert_eq!(total, TropicalWeight::new(1.75));
        assert!(
            r.states()
                .all(|q| r.arcs(q).all(|a| a.ilabel != 0 || a.olabel != 0))
        );
    }

    #[test]
    fn test_complex_replacement() {
        let mut rules = HashMap::new();

        // Rule 1: A -> a B
        let mut rule_a = VectorFst::<TropicalWeight>::new();
        let s0 = rule_a.add_state();
        let s1 = rule_a.add_state();
        let s2 = rule_a.add_state();
        rule_a.set_start(s0);
        rule_a.set_final(s2, TropicalWeight::one());
        rule_a.add_arc(
            s0,
            Arc::new('a' as u32, 'a' as u32, TropicalWeight::one(), s1),
        );
        rule_a.add_arc(s1, Arc::new(2, 2, TropicalWeight::one(), s2)); // B

        // Rule 2: B -> b
        let mut rule_b = VectorFst::<TropicalWeight>::new();
        let s0 = rule_b.add_state();
        let s1 = rule_b.add_state();
        rule_b.set_start(s0);
        rule_b.set_final(s1, TropicalWeight::one());
        rule_b.add_arc(
            s0,
            Arc::new('b' as u32, 'b' as u32, TropicalWeight::one(), s1),
        );

        rules.insert(1, rule_a); // A
        rules.insert(2, rule_b); // B

        let replace_fst = ReplaceFst::new(1, rules);
        let result: VectorFst<TropicalWeight> = replace(&replace_fst).unwrap();

        assert!(result.start().is_some());
        assert!(result.num_states() > 2); // Should expand both A and B
    }

    #[test]
    fn test_cycle_detection() {
        let mut rules = HashMap::new();

        // Create a recursive rule: A -> A a (left recursion)
        let mut rule_a = VectorFst::<TropicalWeight>::new();
        let s0 = rule_a.add_state();
        let s1 = rule_a.add_state();
        let s2 = rule_a.add_state();
        rule_a.set_start(s0);
        rule_a.set_final(s2, TropicalWeight::one());
        rule_a.add_arc(s0, Arc::new(1, 1, TropicalWeight::one(), s1)); // A (recursive)
        rule_a.add_arc(
            s1,
            Arc::new('a' as u32, 'a' as u32, TropicalWeight::one(), s2),
        );

        rules.insert(1, rule_a);

        let config = ReplaceConfig {
            enable_cycle_detection: true,
            ..Default::default()
        };

        let replace_fst = ReplaceFst::with_config(1, rules, config);
        let result = replace::<TropicalWeight, VectorFst<TropicalWeight>>(&replace_fst);

        // A -> A a is recursive: it has no finite-state expansion, so it is
        // refused (0.3.0 replaced the inner call by an epsilon arc, which
        // accepted "a" although the grammar derives no string).
        assert!(matches!(result, Err(crate::Error::Precondition { .. })));
    }

    #[test]
    fn test_max_depth_limit() {
        let mut rules = HashMap::new();

        // Create deep nesting: A -> B, B -> C, C -> D, etc.
        for i in 1..=10 {
            let mut rule = VectorFst::<TropicalWeight>::new();
            let s0 = rule.add_state();
            let s1 = rule.add_state();
            rule.set_start(s0);
            rule.set_final(s1, TropicalWeight::one());

            if i < 10 {
                rule.add_arc(s0, Arc::new(i + 1, i + 1, TropicalWeight::one(), s1));
            } else {
                rule.add_arc(
                    s0,
                    Arc::new('x' as u32, 'x' as u32, TropicalWeight::one(), s1),
                );
            }

            rules.insert(i, rule);
        }

        let config = ReplaceConfig {
            max_depth: 5, // Should fail at depth 5
            ..Default::default()
        };

        let replace_fst = ReplaceFst::with_config(1, rules, config);
        let result = replace::<TropicalWeight, VectorFst<TropicalWeight>>(&replace_fst);

        assert!(result.is_err()); // Should exceed max depth
    }
}
