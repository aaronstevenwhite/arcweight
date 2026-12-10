//! String semiring implementation.
//!
//! This module provides the string semiring $`(\Sigma^*, \mathrm{lcp}, \cdot, \bot, \varepsilon)`$
//! where addition computes the longest common prefix (LCP) and multiplication
//! performs string concatenation.
//!
//! # Mathematical Definition
//!
//! | Operation | Definition |
//! |-----------|------------|
//! | $`a \oplus b`$ | $`\mathrm{lcp}(a, b)`$ (longest common prefix) |
//! | $`a \otimes b`$ | $`a \cdot b`$ (concatenation) |
//! | $`\bar{0}`$ | $`\bot`$ (special marker) |
//! | $`\bar{1}`$ | $`\varepsilon`$ (empty string) |
//!
//! # References
//!
//! - Mohri, M. (2002). Semiring frameworks and algorithms for shortest-distance problems.
//!   *Journal of Automata, Languages and Combinatorics*, 7(3), 321-350.
//!
//! - Allauzen, C., & Mohri, M. (2003). Efficient algorithms for testing the twins property.
//!   *Journal of Automata, Languages and Combinatorics*, 8(2), 117-144.

use super::traits::*;
use core::fmt;
use core::ops::{Add, Mul};
use num_traits::{One, Zero};

/// String semiring for sequence analysis and common subsequence computation.
///
/// The String semiring provides a mathematical framework for string operations
/// where addition computes the longest common prefix (LCP) and multiplication
/// performs string concatenation. This semiring is essential for pattern matching,
/// sequence alignment, string processing, and automata-based text analysis.
///
/// # Mathematical Definition
///
/// | Operation | Definition |
/// |-----------|------------|
/// | $`a \oplus b`$ | $`\mathrm{lcp}(a, b)`$ (longest common prefix) |
/// | $`a \otimes b`$ | $`a \cdot b`$ (concatenation) |
/// | $`\bar{0}`$ | $`\bot`$ (special marker) |
/// | $`\bar{1}`$ | $`\varepsilon`$ (empty string) |
///
/// # Algebraic Properties
///
/// - **Not Commutative:** $`a \otimes b \neq b \otimes a`$ in general
/// - **Idempotent:** $`a \oplus a = a`$
/// - **Not Path:** $`a \oplus b \notin \{a, b\}`$ in general
/// - **Left/Right Semiring:** Satisfies both distributivity laws
///
/// # Mathematical Semantics
///
/// - **Value Range:** Finite sequences over an alphabet $`\Sigma^*`$ (plus special zero element)
/// - **Addition ($`\oplus`$):** $`\mathrm{lcp}(a, b)`$ - longest common prefix of two strings
/// - **Multiplication ($`\otimes`$):** $`a \cdot b`$ - string concatenation
/// - **Zero ($`\bar{0}`$):** no string at all (an explicit flag, distinct from every byte string)
/// - **One ($`\bar{1}`$):** Empty string $`\varepsilon`$ - identity for concatenation
///
/// # Key Properties
///
/// - **Non-Commutative:** String concatenation is order-dependent ($`ab \neq ba`$)
/// - **Idempotent:** LCP operation is idempotent ($`\mathrm{lcp}(a, a) = a`$)
/// - **Left/Right Semiring:** Satisfies distributivity laws
/// - **Path Tracking:** Can track actual string sequences through FST paths
///
/// # Use Cases
///
/// ## String Pattern Analysis
/// ```rust
/// use arcweight::prelude::*;
///
/// // Find common prefix patterns
/// let pattern1 = StringWeight::from_string("programming");
/// let pattern2 = StringWeight::from_string("program");
/// let pattern3 = StringWeight::from_string("progress");
///
/// // Longest common prefix across alternatives
/// let common = pattern1.plus(&pattern2).plus(&pattern3);
/// assert_eq!(common.to_string().unwrap(), "progr");
/// ```
///
/// ## Sequence Concatenation
/// ```rust
/// use arcweight::prelude::*;
///
/// // Build sequences through concatenation
/// let prefix = StringWeight::from_string("pre");
/// let root = StringWeight::from_string("process");
/// let suffix = StringWeight::from_string("ing");
///
/// // Sequential combination
/// let compound = prefix.times(&root).times(&suffix);
/// assert_eq!(compound.to_string().unwrap(), "preprocessing");
/// ```
///
/// ## Automata-Based Text Processing
/// ```rust
/// use arcweight::prelude::*;
///
/// // Build weighted FST for text transformation
/// let mut fst = VectorFst::<StringWeight>::new();
/// let s0 = fst.add_state();
/// let s1 = fst.add_state();
/// let s2 = fst.add_state();
///
/// fst.set_start(s0);
/// fst.set_final(s2, StringWeight::one());
///
/// // Transform "cat" -> "cats"
/// fst.add_arc(s0, Arc::new(
///     'c' as u32,
///     'c' as u32,
///     StringWeight::from_string("c"),
///     s1
/// ));
///
/// fst.add_arc(s1, Arc::new(
///     'a' as u32,
///     'a' as u32,
///     StringWeight::from_string("a"),
///     s1
/// ));
///
/// // Add suffix transformation
/// fst.add_arc(s1, Arc::new(
///     't' as u32,
///     0,  // epsilon output
///     StringWeight::from_string("ts"),  // Plural transformation
///     s2
/// ));
/// ```
///
/// ## Morphological Analysis
/// ```rust
/// use arcweight::prelude::*;
///
/// // Decompose words into morphological components
/// let stem = StringWeight::from_string("walk");
/// let suffix1 = StringWeight::from_string("ing");   // Progressive
/// let suffix2 = StringWeight::from_string("ed");    // Past tense
///
/// // Generate inflected forms
/// let walking = stem.clone().times(&suffix1);
/// let walked = stem.times(&suffix2);
///
/// assert_eq!(walking.to_string().unwrap(), "walking");
/// assert_eq!(walked.to_string().unwrap(), "walked");
///
/// // Find common stem (using addition for LCP)
/// let common_stem = walking.plus(&walked);
/// assert_eq!(common_stem.to_string().unwrap(), "walk");
/// ```
///
/// ## Phonological Rule Application
/// ```rust
/// use arcweight::prelude::*;
///
/// // Model phonological processes
/// let base_form = StringWeight::from_string("cat");
/// let plural_rule = StringWeight::from_string("s");
/// let liaison_rule = StringWeight::from_string("z");  // Voicing in context
///
/// // Apply phonological rules
/// let surface_form = base_form.times(&plural_rule);
/// let phonetic_form = base_form.times(&liaison_rule);
///
/// // Find common phonetic base
/// let common_base = surface_form.plus(&phonetic_form);
/// assert_eq!(common_base.to_string().unwrap(), "cat");
/// ```
///
/// # Working with FSTs
///
/// ```rust
/// use arcweight::prelude::*;
///
/// let string1 = StringWeight::from_string("hello");
/// let string2 = StringWeight::from_string("help");
///
/// // Addition computes longest common prefix
/// let lcp = string1.clone() + string2.clone();  // "hel"
/// assert_eq!(lcp.to_string().unwrap(), "hel");
///
/// // Multiplication concatenates strings
/// let concat = string1 * string2;  // "hellohelp"
/// assert_eq!(concat.to_string().unwrap(), "hellohelp");
///
/// // Identity elements
/// assert!(Semiring::is_zero(&StringWeight::zero()));      // no string at all
/// assert_eq!(StringWeight::one().as_bytes(), &[]);       // Empty string
/// // every byte string is a string, never the zero
/// assert!(!Semiring::is_zero(&StringWeight::from_bytes(vec![0xFF])));
/// ```
///
/// # Advanced Applications
///
/// ## Edit Distance with String Tracking
/// ```rust
/// use arcweight::prelude::*;
///
/// // Track actual edit operations as strings
/// let insertion = StringWeight::from_string("i:");     // Insert operation
/// let deletion = StringWeight::from_string("d:");      // Delete operation
/// let substitution = StringWeight::from_string("s:");  // Substitute operation
///
/// // Build edit sequence
/// let edit_sequence = insertion
///     .times(&substitution)
///     .times(&deletion);
///
/// assert_eq!(edit_sequence.to_string().unwrap(), "i:s:d:");
/// ```
///
/// ## Longest Common Subsequence
/// ```rust
/// use arcweight::prelude::*;
///
/// // Find common subsequences using LCP
/// let seq1 = StringWeight::from_string("ABCDGH");
/// let seq2 = StringWeight::from_string("AEDFHR");
/// let seq3 = StringWeight::from_string("ABXDGY");
///
/// // Common prefix across all sequences
/// let common = seq1.plus(&seq2).plus(&seq3);
/// assert_eq!(common.to_string().unwrap(), "A");  // Common starting character
/// ```
///
/// ## DNA/RNA Sequence Analysis
/// ```rust
/// use arcweight::prelude::*;
///
/// // Genetic sequence analysis
/// let dna1 = StringWeight::from_string("ATCGATCG");
/// let dna2 = StringWeight::from_string("ATCGTTCG");
/// let dna3 = StringWeight::from_string("ATCGAACG");
///
/// // Find conserved regions (common prefix)
/// let conserved = dna1.plus(&dna2).plus(&dna3);
/// assert_eq!(conserved.to_string().unwrap(), "ATCG");
///
/// // Model sequence concatenation (gene assembly)
/// let gene_segment1 = StringWeight::from_string("ATCG");
/// let gene_segment2 = StringWeight::from_string("GCTA");
/// let assembled_gene = gene_segment1.times(&gene_segment2);
/// assert_eq!(assembled_gene.to_string().unwrap(), "ATCGGCTA");
/// ```
///
/// ## Compiler and Parser Applications
/// ```rust
/// use arcweight::prelude::*;
///
/// // Track syntax patterns
/// let keyword = StringWeight::from_string("if");
/// let condition = StringWeight::from_string("(x > 0)");
/// let block = StringWeight::from_string(" { ... }");
///
/// // Build syntax tree representations
/// let conditional = keyword
///     .times(&condition)
///     .times(&block);
///
/// assert_eq!(conditional.to_string().unwrap(), "if(x > 0) { ... }");
/// ```
///
/// # Byte-Level Operations
///
/// ```rust
/// use arcweight::prelude::*;
///
/// // Work with arbitrary byte sequences
/// let bytes1 = StringWeight::from_bytes(vec![0x41, 0x42, 0x43]);  // "ABC"
/// let bytes2 = StringWeight::from_bytes(vec![0x41, 0x42, 0x44]);  // "ABD"
///
/// // LCP works on byte level
/// let common_bytes = bytes1.plus(&bytes2);
/// assert_eq!(common_bytes.as_bytes(), &[0x41, 0x42]);  // "AB"
///
/// // Concatenation preserves byte sequences
/// let combined = bytes1.times(&bytes2);
/// assert_eq!(combined.as_bytes(), &[0x41, 0x42, 0x43, 0x41, 0x42, 0x44]);
/// ```
///
/// # Performance Characteristics
///
/// - **LCP Computation:** O(min(|a|, |b|)) where |a|, |b| are string lengths
/// - **Concatenation:** O(|a| + |b|) with memory allocation for result
/// - **Memory:** Linear in total string length plus Vec overhead
/// - **Comparison:** Lexicographic ordering, O(min(|a|, |b|)) average case
/// - **Storage:** UTF-8 compatible, supports arbitrary byte sequences
///
/// # UTF-8 and Encoding Considerations
///
/// ```rust
/// use arcweight::prelude::*;
///
/// // Unicode support through UTF-8
/// let unicode_str = StringWeight::from_string("Hello 世界");
/// assert!(unicode_str.to_string().is_ok());
///
/// // Handle potential encoding errors
/// let invalid_utf8 = StringWeight::from_bytes(vec![0xFF, 0xFE]);
/// assert!(invalid_utf8.to_string().is_err());
///
/// // Graceful fallback for display
/// println!("{}", invalid_utf8);  // Shows byte representation
/// ```
///
/// # Integration with FST Algorithms
///
/// String weights provide unique capabilities in FST algorithms:
/// - **Shortest Path:** Finds paths with specific string properties
/// - **Composition:** Combines string transformations
/// - **Determinization:** Maintains string output while removing nondeterminism
/// - **String-to-String Translation:** Direct implementation of string transducers
///
/// # Mathematical Properties
///
/// The String semiring exhibits important properties:
/// - **Associative:** Both LCP and concatenation are associative
/// - **Non-Commutative:** Order matters in concatenation
/// - **Idempotent Addition:** `lcp(s, s) = s` for any string s
/// - **Identity Elements:** Empty string for multiplication, special marker for addition
/// - **Distributive:** on the left only: $`c \cdot \mathrm{lcp}(a, b) =
///   \mathrm{lcp}(ca, cb)`$, while $`\mathrm{lcp}(1, 2) \cdot 1 = 1`$ and
///   $`\mathrm{lcp}(11, 21) = \varepsilon`$
///
/// # See Also
///
/// - [Core Concepts - String Semiring](../../docs/core-concepts/semirings.md#string-semiring) for mathematical background
/// - [`TropicalWeight`](crate::semiring::TropicalWeight) for optimization-based string processing
/// - [`compose()`](fn@crate::algorithms::compose) for string-to-string transduction
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(
    feature = "serde",
    serde(from = "Option<Vec<u8>>", into = "Option<Vec<u8>>")
)]
pub struct StringWeight {
    /// The string; empty for zero.
    bytes: Vec<u8>,
    /// Whether this is the semiring zero (no string at all), which is
    /// distinct from every string, the empty string and `[0xFF]` included.
    zero: bool,
}

impl From<Option<Vec<u8>>> for StringWeight {
    fn from(v: Option<Vec<u8>>) -> Self {
        match v {
            Some(bytes) => StringWeight { bytes, zero: false },
            None => StringWeight::zero(),
        }
    }
}

impl From<StringWeight> for Option<Vec<u8>> {
    fn from(w: StringWeight) -> Self {
        (!w.zero).then_some(w.bytes)
    }
}

impl StringWeight {
    /// Empty string (one element)
    pub const EMPTY: Self = Self {
        bytes: Vec::new(),
        zero: false,
    };

    /// Creates the weight of a string of bytes. Every byte string, `[0xFF]`
    /// included, is a string and never the zero.
    pub fn from_bytes(bytes: Vec<u8>) -> Self {
        Self { bytes, zero: false }
    }

    /// Create from string slice
    pub fn from_string(s: &str) -> Self {
        Self::from_bytes(s.as_bytes().to_vec())
    }

    /// Convert to string
    ///
    /// # Errors
    ///
    /// Returns an error if:
    /// - The internal byte sequence is not valid UTF-8
    pub fn to_string(&self) -> Result<String, core::str::Utf8Error> {
        core::str::from_utf8(&self.bytes).map(|s| s.to_string())
    }

    /// Returns the string's bytes; empty for the zero, which has no string
    /// (tell the two apart with [`Semiring::is_zero`]).
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Longest common prefix
    fn lcp(&self, other: &Self) -> Self {
        let len = self.bytes.len().min(other.bytes.len());
        let mut i = 0;
        while i < len && self.bytes[i] == other.bytes[i] {
            i += 1;
        }
        Self::from_bytes(self.bytes[..i].to_vec())
    }
}

impl fmt::Display for StringWeight {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.zero {
            return write!(f, "zero");
        }
        match self.to_string() {
            Ok(s) => write!(f, "\"{s}\""),
            Err(_) => {
                let bytes = &self.bytes;
                write!(f, "{bytes:?}")
            }
        }
    }
}

impl Zero for StringWeight {
    fn zero() -> Self {
        Self {
            bytes: Vec::new(),
            zero: true,
        }
    }

    fn is_zero(&self) -> bool {
        self.zero
    }
}

impl One for StringWeight {
    fn one() -> Self {
        Self::EMPTY
    }
}

impl Add for StringWeight {
    type Output = Self;

    fn add(self, rhs: Self) -> Self::Output {
        if self.zero {
            rhs
        } else if rhs.zero {
            self
        } else {
            self.lcp(&rhs)
        }
    }
}

impl Mul for StringWeight {
    type Output = Self;

    fn mul(self, rhs: Self) -> Self::Output {
        if self.zero || rhs.zero {
            Self::zero()
        } else {
            let mut result = self.bytes;
            result.extend_from_slice(&rhs.bytes);
            Self::from_bytes(result)
        }
    }
}

impl Semiring for StringWeight {
    type Value = Vec<u8>;

    /// Returns the weight of the string `value` (never the zero).
    fn new(value: Self::Value) -> Self {
        Self::from_bytes(value)
    }

    /// Returns the string; empty for the zero.
    fn value(&self) -> &Self::Value {
        &self.bytes
    }

    fn properties() -> SemiringProperties {
        // the left string semiring distributes on the left only:
        // ("1" + "2") ⊗ "1" = "1" but "11" + "21" = "".
        SemiringProperties {
            left_semiring: true,
            right_semiring: false,
            commutative: false,
            idempotent: true,
            path: false,
            zero_sum_free: true,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use num_traits::{One, Zero};

    #[test]
    fn test_string_weight_creation() {
        let w = StringWeight::from_string("hello");
        assert_eq!(w.to_string().unwrap(), "hello");
    }

    #[test]
    fn test_string_zero_one() {
        let zero = StringWeight::zero();
        let one = StringWeight::one();

        assert!(Semiring::is_zero(&zero));
        assert!(Semiring::is_one(&one));
        assert_eq!(one.as_bytes(), &[] as &[u8]);
    }

    #[test]
    fn test_string_concatenation() {
        let w1 = StringWeight::from_string("hello");
        let w2 = StringWeight::from_string("world");

        let result = w1.times(&w2);
        assert_eq!(result.to_string().unwrap(), "helloworld");
    }

    #[test]
    fn test_string_lcp() {
        let w1 = StringWeight::from_string("hello");
        let w2 = StringWeight::from_string("help");

        let result = w1.plus(&w2);
        assert_eq!(result.to_string().unwrap(), "hel");
    }

    #[test]
    fn test_string_display() {
        let w = StringWeight::from_string("test");
        let zero = StringWeight::zero();
        let one = StringWeight::one();

        assert_eq!(format!("{w}"), "\"test\"");
        // the zero has no string; 0.3.0 displayed its old sentinel [255] (D12)
        assert_eq!(format!("{zero}"), "zero");
        assert_eq!(format!("{one}"), "\"\"");
    }

    #[test]
    fn test_string_from_bytes() {
        let bytes = vec![72, 101, 108, 108, 111]; // "Hello"
        let w = StringWeight::from_bytes(bytes.clone());
        assert_eq!(w.as_bytes(), &bytes);
        assert_eq!(w.to_string().unwrap(), "Hello");
    }

    #[test]
    fn test_string_zero_operations() {
        let w = StringWeight::from_string("test");
        let zero = StringWeight::zero();

        // Addition with zero
        assert_eq!(w.plus(&zero), w);
        assert_eq!(zero.plus(&w), w);

        // Multiplication with zero
        assert!(Semiring::is_zero(&w.times(&zero)));
        assert!(Semiring::is_zero(&zero.times(&w)));
    }

    #[test]
    fn test_string_one_operations() {
        let w = StringWeight::from_string("test");
        let one = StringWeight::one();

        // Multiplication with one (empty string)
        assert_eq!(w.times(&one), w);
        assert_eq!(one.times(&w), w);
    }

    #[test]
    fn test_string_lcp_edge_cases() {
        let w1 = StringWeight::from_string("abc");
        let w2 = StringWeight::from_string("xyz");

        // No common prefix
        let result = w1.plus(&w2);
        assert_eq!(result.to_string().unwrap(), "");
        assert!(Semiring::is_one(&result));

        // One string is prefix of another
        let w3 = StringWeight::from_string("abcdef");
        let w4 = StringWeight::from_string("abc");
        let result2 = w3.plus(&w4);
        assert_eq!(result2.to_string().unwrap(), "abc");
    }

    #[test]
    fn test_string_properties() {
        let props = StringWeight::properties();
        assert!(props.left_semiring);
        // left distributive only: ("1" + "2") "1" = "1", "11" + "21" = ""
        assert!(!props.right_semiring);
        assert!(!props.commutative); // String concatenation is not commutative
        assert!(props.idempotent);
        assert!(!props.path);
    }

    #[test]
    fn test_string_operator_overloads() {
        let w1 = StringWeight::from_string("hello");
        let w2 = StringWeight::from_string("world");

        // Test * operator (concatenation)
        assert_eq!(
            w1.clone() * w2.clone(),
            StringWeight::from_string("helloworld")
        );

        // Test + operator (LCP)
        let w3 = StringWeight::from_string("help");
        assert_eq!(w1 + w3, StringWeight::from_string("hel"));
    }

    #[test]
    fn test_string_identity_laws() {
        let w = StringWeight::from_string("test");
        let zero = StringWeight::zero();
        let one = StringWeight::one();

        // Additive identity (zero returns the other element)
        assert_eq!(w.clone() + zero.clone(), w);
        assert_eq!(zero.clone() + w.clone(), w);

        // Multiplicative identity
        assert_eq!(w.clone() * one.clone(), w);
        assert_eq!(one * w.clone(), w);

        // Annihilation by zero
        assert!(Semiring::is_zero(&(w.clone() * zero.clone())));
        assert!(Semiring::is_zero(&(zero * w)));
    }

    #[test]
    fn test_string_non_commutative() {
        let w1 = StringWeight::from_string("ab");
        let w2 = StringWeight::from_string("cd");

        // Concatenation is not commutative
        assert_ne!(w1.clone() * w2.clone(), w2 * w1);
    }
}
