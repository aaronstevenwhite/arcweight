//! Symbol table for mapping labels to strings

use crate::fst::Label;
use std::collections::HashMap;

/// Symbol table for mapping between human-readable strings and numeric FST labels
///
/// `SymbolTable` provides bidirectional mapping between symbolic names (strings) and
/// the numeric labels used internally by FSTs. This is essential for human-readable
/// FST construction, debugging, serialization, and text processing applications.
///
/// # Design Principles
///
/// - **Bijective Mapping:** Each symbol maps to exactly one label and vice versa
/// - **Epsilon Handling:** Label 0 is reserved for epsilon (`<eps>`) transitions
/// - **Efficient Lookup:** O(1) access in both directions using Vec and HashMap
/// - **Incremental Construction:** Symbols can be added dynamically as needed
/// - **Memory Efficiency:** Stores symbols compactly with minimal overhead
///
/// # Core Concepts
///
/// ## Label 0 (Epsilon)
/// Label 0 is universally reserved for epsilon transitions in FST theory.
/// The symbol table automatically includes `"<eps>"` at label 0.
///
/// ## Symbol Assignment
/// New symbols are assigned consecutive labels starting from 1, ensuring
/// no collisions and maintaining deterministic ordering.
///
/// # Use Cases
///
/// ## Text Processing Applications
/// ```rust
/// use arcweight::prelude::*;
///
/// // Build vocabulary for text analysis
/// let mut vocab = SymbolTable::new();
///
/// // Add linguistic symbols
/// let word_boundary = vocab.add_symbol("<wb>");
/// let sentence_end = vocab.add_symbol("</s>");
/// let unknown_word = vocab.add_symbol("<unk>");
///
/// // Add word tokens
/// let words = ["the", "quick", "brown", "fox"];
/// let wordᵢds: Vec<_> = words.iter()
///     .map(|&word| vocab.add_symbol(word))
///     .collect();
///
/// // Use in FST construction for language modeling
/// let mut lm_fst = VectorFst::<LogWeight>::new();
/// // ... build language model using symbolic labels
/// ```
///
/// ## FST Construction with Meaningful Labels
/// ```rust
/// use arcweight::prelude::*;
///
/// // Phonetic transcription FST
/// let mut phonemes = SymbolTable::new();
/// let mut graphemes = SymbolTable::new();
///
/// // Add phonetic symbols
/// let p_ae = phonemes.add_symbol("ae");  // /æ/ in "cat"
/// let p_t = phonemes.add_symbol("t");    // /t/ sound
///
/// // Add graphemic symbols  
/// let g_a = graphemes.add_symbol("a");
/// let g_t = graphemes.add_symbol("t");
///
/// // Build pronunciation FST: "at" -> /æt/
/// let mut fst = VectorFst::<TropicalWeight>::new();
/// let s0 = fst.add_state();
/// let s1 = fst.add_state();
/// let s2 = fst.add_state();
///
/// fst.set_start(s0);
/// fst.set_final(s2, TropicalWeight::one());
///
/// // Grapheme 'a' -> phoneme /æ/
/// fst.add_arc(s0, Arc::new(g_a, p_ae, TropicalWeight::one(), s1));
/// // Grapheme 't' -> phoneme /t/
/// fst.add_arc(s1, Arc::new(g_t, p_t, TropicalWeight::one(), s2));
/// ```
///
/// ## Symbol Table Synchronization
/// ```rust
/// use arcweight::prelude::*;
///
/// // Ensure consistent symbol mappings across FSTs
/// fn build_translation_pipeline() -> std::result::Result<(VectorFst<TropicalWeight>, SymbolTable, SymbolTable), Box<dyn std::error::Error>> {
///     let mut source_vocab = SymbolTable::new();
///     let mut target_vocab = SymbolTable::new();
///     
///     // Build parallel vocabularies
///     let source_words = ["hello", "world", "good", "morning"];
///     let target_words = ["hola", "mundo", "bueno", "mañana"];
///     
///     let sourceᵢds: Vec<_> = source_words.iter()
///         .map(|&word| source_vocab.add_symbol(word))
///         .collect();
///     
///     let targetᵢds: Vec<_> = target_words.iter()
///         .map(|&word| target_vocab.add_symbol(word))
///         .collect();
///     
///     // Build translation FST with aligned vocabularies
///     let mut translation_fst = VectorFst::new();
///     let s0 = translation_fst.add_state();
///     translation_fst.set_start(s0);
///     translation_fst.set_final(s0, TropicalWeight::one());
///     
///     // Add translation arcs
///     for (sourceᵢd, targetᵢd) in sourceᵢds.iter().zip(targetᵢds.iter()) {
///         translation_fst.add_arc(s0, Arc::new(
///             *sourceᵢd, *targetᵢd,
///             TropicalWeight::one(),
///             s0
///         ));
///     }
///     
///     Ok((translation_fst, source_vocab, target_vocab))
/// }
/// ```
///
/// ## Debugging and Visualization
/// ```rust
/// use arcweight::prelude::*;
///
/// // Create human-readable FST descriptions
/// fn print_fst_arcs(
///     fst: &VectorFst<TropicalWeight>,
///     input_syms: &SymbolTable,
///     output_syms: &SymbolTable
/// ) {
///     for state in fst.states() {
///         for arc in fst.arcs(state) {
///             let input_sym = input_syms.find(arc.ilabel).unwrap_or("<unknown>");
///             let output_sym = output_syms.find(arc.olabel).unwrap_or("<unknown>");
///             
///             println!("State {} --{}:{}-- State {}",
///                      state, input_sym, output_sym, arc.nextstate);
///         }
///     }
/// }
/// ```
///
/// # Performance Characteristics
///
/// | Operation | Time Complexity | Space Complexity |
/// |-----------|----------------|------------------|
/// | `add_symbol` | O(1) amortized | O(n) total for n symbols |
/// | `find` (by label) | O(1) | O(1) |
/// | `find_id` (by string) | O(1) average | O(1) |
/// | `size` | O(1) | O(1) |
///
/// # Memory Layout
///
/// - **String Storage:** `Vec<String>` for label → symbol mapping
/// - **Reverse Lookup:** `HashMap<String, Label>` for symbol → label mapping
/// - **Memory Overhead:** ~40 bytes per symbol (string + HashMap entry)
/// - **Cache Efficiency:** Sequential access is cache-friendly for label lookups
///
/// # Thread Safety
///
/// `SymbolTable` is not `Sync` by default due to internal HashMap usage.
/// For concurrent access, wrap in appropriate synchronization primitives:
///
/// ```rust
/// use std::sync::{Arc, RwLock};
/// use arcweight::prelude::*;
///
/// let shared_symbols = Arc::new(RwLock::new(SymbolTable::new()));
///
/// // Read access
/// let symbols = shared_symbols.read().unwrap();
/// let label = symbols.find_id("example");
/// drop(symbols);
///
/// // Write access  
/// let mut symbols = shared_symbols.write().unwrap();
/// let new_label = symbols.add_symbol("new_word");
/// ```
///
/// # Integration with FST I/O
///
/// Symbol tables are essential for FST serialization formats:
/// - **Text Format:** Human-readable FST descriptions
/// - **Binary Format:** Compact symbol encoding with symbol table headers
/// - **OpenFST Compatibility:** Standard symbol table format support
///
/// # See Also
///
/// - [Working with FSTs](../../docs/working-with-fsts/README.md) for usage patterns
/// - [`Arc`](crate::arc::Arc) for the arc type that uses symbolic labels
/// - [I/O module](crate::io) for serialization with symbol tables
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SymbolTable {
    /// Key to symbol; keys may be sparse (OpenFst tables often are).
    by_key: std::collections::BTreeMap<Label, String>,
    symbol_map: HashMap<String, Label>,
    /// The key [`add_symbol`](Self::add_symbol) assigns next: one more than
    /// the largest key in the table.
    available_key: Label,
    /// The table's name (OpenFst stores one; empty when unnamed).
    name: String,
}

impl SymbolTable {
    /// Create a new empty symbol table
    ///
    /// The table starts with epsilon (`<eps>`) as symbol 0.
    ///
    /// # Examples
    ///
    /// ```
    /// use arcweight::prelude::*;
    ///
    /// let syms = SymbolTable::new();
    /// assert_eq!(syms.len(), 1); // contains epsilon
    /// assert_eq!(syms.find(0), Some("<eps>"));
    /// ```
    pub fn new() -> Self {
        let mut table = Self::default();
        // epsilon is always symbol 0
        table.add_symbol("<eps>");
        table
    }

    /// Returns a table with no symbols at all (not even epsilon), as OpenFst
    /// tables read from files may be.
    pub fn empty() -> Self {
        Self::default()
    }

    /// Add a symbol
    ///
    /// Returns the numeric ID for the symbol. If the symbol already exists,
    /// returns its existing ID; otherwise the new symbol gets the available
    /// key, one more than the largest key in the table.
    ///
    /// # Examples
    ///
    /// ```
    /// use arcweight::prelude::*;
    ///
    /// let mut syms = SymbolTable::new();
    ///
    /// let first_id = syms.add_symbol("hello");
    /// let second_id = syms.add_symbol("hello"); // same symbol
    ///
    /// assert_eq!(first_id, second_id); // returns same ID
    /// assert_eq!(syms.len(), 2); // epsilon + hello
    /// ```
    pub fn add_symbol(&mut self, symbol: &str) -> Label {
        if let Some(&id) = self.symbol_map.get(symbol) {
            return id;
        }
        let id = self.available_key;
        self.by_key.insert(id, symbol.to_string());
        self.symbol_map.insert(symbol.to_string(), id);
        self.available_key = id + 1;
        id
    }

    /// Adds `symbol` with the given key, as OpenFst's `AddSymbol(symbol, key)`.
    ///
    /// Keys need not be consecutive. Returns the symbol's key: `key` when the
    /// symbol is new, its existing key otherwise.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidOperation`](crate::Error::InvalidOperation)
    /// when `key` already names a different symbol.
    ///
    /// # Examples
    ///
    /// ```
    /// use arcweight::prelude::*;
    ///
    /// let mut syms = SymbolTable::empty();
    /// syms.add_symbol_with_key("<eps>", 0)?;
    /// syms.add_symbol_with_key("z", 1000)?;
    /// assert_eq!(syms.find(1000), Some("z"));
    /// assert_eq!(syms.len(), 2);
    /// assert_eq!(syms.add_symbol("next"), 1001);
    /// # Ok::<(), arcweight::Error>(())
    /// ```
    pub fn add_symbol_with_key(&mut self, symbol: &str, key: Label) -> crate::Result<Label> {
        if let Some(&id) = self.symbol_map.get(symbol) {
            return Ok(id);
        }
        if let Some(other) = self.by_key.get(&key) {
            return Err(crate::Error::InvalidOperation(format!(
                "key {key} already names symbol {other:?}, not {symbol:?}"
            )));
        }
        self.by_key.insert(key, symbol.to_string());
        self.symbol_map.insert(symbol.to_string(), key);
        self.available_key = self.available_key.max(key.saturating_add(1));
        Ok(key)
    }

    /// Returns the key that [`add_symbol`](Self::add_symbol) assigns next.
    pub fn available_key(&self) -> Label {
        self.available_key
    }

    /// Returns the table's name (empty when unnamed).
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Sets the table's name.
    pub fn set_name(&mut self, name: &str) {
        self.name = name.to_string();
    }

    /// Find a symbol by ID
    pub fn find(&self, id: Label) -> Option<&str> {
        self.by_key.get(&id).map(|s| s.as_str())
    }

    /// Find ID by symbol
    pub fn find_id(&self, symbol: &str) -> Option<Label> {
        self.symbol_map.get(symbol).copied()
    }

    /// Number of symbols
    pub fn len(&self) -> usize {
        self.by_key.len()
    }

    /// Number of symbols (alias for len)
    pub fn size(&self) -> usize {
        self.len()
    }

    /// Find ID by symbol (alias for find_id)
    pub fn find_symbol(&self, symbol: &str) -> Option<Label> {
        self.find_id(symbol)
    }

    /// Find symbol by ID (alias for find)
    pub fn find_key(&self, id: Label) -> Option<&str> {
        self.find(id)
    }

    /// Check if contains symbol
    pub fn contains_symbol(&self, symbol: &str) -> bool {
        self.symbol_map.contains_key(symbol)
    }

    /// Check if contains key (ID)
    pub fn contains_key(&self, id: Label) -> bool {
        self.by_key.contains_key(&id)
    }

    /// Clear all symbols
    pub fn clear(&mut self) {
        self.by_key.clear();
        self.symbol_map.clear();
        self.available_key = 0;
        // Re-add epsilon
        self.add_symbol("<eps>");
    }

    /// Returns the symbols in increasing key order.
    pub fn symbols(&self) -> impl Iterator<Item = &str> {
        self.by_key.values().map(|s| s.as_str())
    }

    /// Returns the keys in increasing order.
    pub fn keys(&self) -> impl Iterator<Item = Label> + use<> {
        self.by_key.keys().copied().collect::<Vec<_>>().into_iter()
    }

    /// Returns the `(key, symbol)` pairs in increasing key order.
    pub fn iter(&self) -> impl Iterator<Item = (Label, &str)> {
        self.by_key.iter().map(|(&k, s)| (k, s.as_str()))
    }

    /// Check if empty
    pub fn is_empty(&self) -> bool {
        self.by_key.is_empty()
    }
}

/// A machine that carries one optional symbol table per tape.
///
/// Tape 0 is the input tape and tape 1 the output tape of a two-tape
/// machine; a multi-tape machine numbers its tapes from 0. Tables are
/// shared (`Arc`), so machines derived from one another can carry the same
/// table without copying it.
///
/// # Laws
///
/// `tape_symbols(t)` returns what the last `set_tape_symbols(t, ..)` set,
/// and `set_tape_symbols` refuses a tape `t >= num_tapes()`.
pub trait TapeSymbols {
    /// Returns the number of tapes.
    fn num_tapes(&self) -> usize;

    /// Returns the symbol table of tape `tape`, if any.
    fn tape_symbols(&self, tape: usize) -> Option<&std::sync::Arc<SymbolTable>>;

    /// Sets or clears the symbol table of tape `tape`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidOperation`](crate::Error::InvalidOperation)
    /// when `tape` is out of range.
    fn set_tape_symbols(
        &mut self,
        tape: usize,
        table: Option<std::sync::Arc<SymbolTable>>,
    ) -> crate::Result<()>;
}

/// Returns whether two optional symbol tables are compatible: either is
/// absent, or both map the same keys to the same symbols (OpenFst's
/// `CompatSymbols`; table names are not compared).
///
/// Operations that identify two tapes (the shared tape of a composition or
/// join, the tapes of a union or concatenation) refuse incompatible tables
/// with [`Error::IncompatibleSymbols`](crate::Error::IncompatibleSymbols).
///
/// # Examples
///
/// ```
/// use arcweight::utils::{SymbolTable, symbols_compatible};
///
/// let mut a = SymbolTable::new();
/// a.add_symbol("x");
/// let mut b = SymbolTable::new();
/// b.add_symbol("x");
/// b.set_name("other");
/// let mut c = SymbolTable::new();
/// c.add_symbol("y");
/// assert!(symbols_compatible(Some(&a), Some(&b)));
/// assert!(!symbols_compatible(Some(&a), Some(&c)));
/// assert!(symbols_compatible(Some(&a), None));
/// ```
pub fn symbols_compatible(a: Option<&SymbolTable>, b: Option<&SymbolTable>) -> bool {
    match (a, b) {
        (Some(a), Some(b)) => a.size() == b.size() && a.iter().eq(b.iter()),
        _ => true,
    }
}

/// The first of two optional tables that is present.
pub(crate) fn first_symbols(
    a: Option<&std::sync::Arc<SymbolTable>>,
    b: Option<&std::sync::Arc<SymbolTable>>,
) -> Option<std::sync::Arc<SymbolTable>> {
    a.or(b).cloned()
}

/// Refuses two tables an operation identifies when they are incompatible.
pub(crate) fn check_symbols(
    algorithm: &'static str,
    what: &str,
    a: Option<&std::sync::Arc<SymbolTable>>,
    b: Option<&std::sync::Arc<SymbolTable>>,
) -> crate::Result<()> {
    if symbols_compatible(a.map(|t| &**t), b.map(|t| &**t)) {
        Ok(())
    } else {
        Err(crate::Error::IncompatibleSymbols {
            algorithm,
            detail: what.to_string(),
        })
    }
}

/// Copies both symbol tables of `from` to `to` (the rule for operations
/// whose result has the tapes of their one operand).
pub(crate) fn copy_symbols<W, F, M>(from: &F, to: &mut M)
where
    W: crate::semiring::Semiring,
    F: crate::fst::Fst<W> + ?Sized,
    M: crate::fst::MutableFst<W> + ?Sized,
{
    to.set_input_symbols(from.input_symbols().cloned());
    to.set_output_symbols(from.output_symbols().cloned());
}

/// Gives a successful `result` the symbol tables of `from` (the rule for
/// operations whose result has the tapes of their one operand).
pub(crate) fn with_symbols<V, W, F, M>(from: &F, result: crate::Result<M>) -> crate::Result<M>
where
    V: crate::semiring::Semiring,
    W: crate::semiring::Semiring,
    F: crate::fst::Fst<V> + ?Sized,
    M: crate::fst::MutableFst<W>,
{
    result.map(|mut m| {
        m.set_input_symbols(from.input_symbols().cloned());
        m.set_output_symbols(from.output_symbols().cloned());
        m
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn test_symbol_table_creation() {
        let table = SymbolTable::new();

        // SymbolTable starts with epsilon symbol, so size is 1
        assert_eq!(table.size(), 1);
        assert!(!table.is_empty());
        // Epsilon should be at index 0
        assert_eq!(table.find_key(0), Some("<eps>"));
    }

    #[test]
    fn test_symbol_table_add_symbol() {
        let mut table = SymbolTable::new();

        let id1 = table.add_symbol("hello");
        let id2 = table.add_symbol("world");
        let id3 = table.add_symbol("hello"); // duplicate

        // Table starts with epsilon, so adding 2 unique symbols makes size 3
        assert_eq!(table.size(), 3);
        assert_eq!(id1, id3); // same symbol should get same ID
        assert_ne!(id1, id2); // different symbols should get different IDs
    }

    #[test]
    fn test_symbol_table_find_symbol() {
        let mut table = SymbolTable::new();

        let id = table.add_symbol("test");

        assert_eq!(table.find_symbol("test"), Some(id));
        assert_eq!(table.find_symbol("nonexistent"), None);
    }

    #[test]
    fn test_symbol_table_find_key() {
        let mut table = SymbolTable::new();

        let id = table.add_symbol("example");

        assert_eq!(table.find_key(id), Some("example"));
        assert_eq!(table.find_key(999), None); // non-existent ID
    }

    #[test]
    fn test_symbol_table_contains() {
        let mut table = SymbolTable::new();

        table.add_symbol("exists");

        assert!(table.contains_symbol("exists"));
        assert!(!table.contains_symbol("does_not_exist"));

        let id = table.find_symbol("exists").unwrap();
        assert!(table.contains_key(id));
        assert!(!table.contains_key(999));
    }

    #[test]
    fn test_symbol_table_clear() {
        let mut table = SymbolTable::new();

        table.add_symbol("test1");
        table.add_symbol("test2");

        // Table starts with epsilon + 2 added symbols = 3
        assert_eq!(table.size(), 3);

        table.clear();

        // After clear, only epsilon remains
        assert_eq!(table.size(), 1);
        assert!(!table.is_empty());
        assert_eq!(table.find_symbol("test1"), None);
        assert_eq!(table.find_key(0), Some("<eps>"));
    }

    #[test]
    fn test_symbol_table_iteration() {
        let mut table = SymbolTable::new();

        table.add_symbol("apple");
        table.add_symbol("banana");
        table.add_symbol("cherry");

        let symbols: HashSet<_> = table.symbols().collect();
        let keys: HashSet<_> = table.keys().collect();

        assert_eq!(symbols.len(), 4); // epsilon + 3 added
        assert!(symbols.contains("<eps>"));
        assert!(symbols.contains("apple"));
        assert!(symbols.contains("banana"));
        assert!(symbols.contains("cherry"));

        assert_eq!(keys.len(), 4);
        assert!(keys.contains(&0)); // epsilon
        assert!(keys.contains(&1));
        assert!(keys.contains(&2));
        assert!(keys.contains(&3));
    }

    #[test]
    fn test_symbol_table_len() {
        let mut table = SymbolTable::new();

        assert_eq!(table.len(), 1); // epsilon

        table.add_symbol("a");
        assert_eq!(table.len(), 2);

        table.add_symbol("b");
        assert_eq!(table.len(), 3);

        table.add_symbol("a"); // duplicate
        assert_eq!(table.len(), 3); // size shouldn't change
    }

    #[test]
    fn test_symbol_table_special_symbols() {
        let mut table = SymbolTable::new();

        // Test adding epsilon again (should return existing ID)
        let eps_id = table.add_symbol("<eps>");
        assert_eq!(eps_id, 0);

        // Test special symbols
        let special_id = table.add_symbol("<unk>");
        assert_ne!(special_id, 0);
        assert_eq!(table.find_symbol("<unk>"), Some(special_id));
    }

    #[test]
    fn test_symbol_table_debug() {
        let mut table = SymbolTable::new();
        table.add_symbol("hello");
        table.add_symbol("world");

        let debug = format!("{table:?}");
        assert!(debug.contains("hello"));
        assert!(debug.contains("world"));
    }

    #[test]
    fn test_symbol_table_aliases() {
        let mut table = SymbolTable::new();

        // Test that aliases work correctly
        let id = table.add_symbol("test");
        assert_eq!(table.find_symbol("test"), Some(id));
        assert_eq!(table.find_key(id), Some("test"));
    }
}
