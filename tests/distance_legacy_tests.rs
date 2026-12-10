//! Unit tests of 0.3.0 shortest distance, ported to the public API.

use arcweight::algorithms::{
    is_acyclic, shortest_distance_acyclic, shortest_distance_acyclic_reverse,
    shortest_distance_auto,
};
use arcweight::prelude::*;

mod shortest_distance_legacy {
    use super::*;

    use num_traits::One;

    #[test]
    fn test_acyclic_linear_chain() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();
        let s2 = fst.add_state();
        fst.set_start(s0);
        fst.set_final(s2, TropicalWeight::new(0.5));

        fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(1.0), s1));
        fst.add_arc(s1, Arc::new(2, 2, TropicalWeight::new(2.0), s2));

        let distances = shortest_distance(&fst).unwrap();

        assert_eq!(distances[s0 as usize], TropicalWeight::one());
        assert_eq!(distances[s1 as usize], TropicalWeight::new(1.0));
        assert_eq!(distances[s2 as usize], TropicalWeight::new(3.0));
    }

    #[test]
    fn test_acyclic_branching() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();
        fst.set_start(s0);
        fst.set_final(s1, TropicalWeight::one());

        // Two paths - tropical takes minimum
        fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(1.0), s1));
        fst.add_arc(s0, Arc::new(2, 2, TropicalWeight::new(2.0), s1));

        let distances = shortest_distance(&fst).unwrap();

        assert_eq!(distances[s0 as usize], TropicalWeight::one());
        assert_eq!(distances[s1 as usize], TropicalWeight::new(1.0)); // min(1.0, 2.0)
    }

    #[test]
    fn test_cyclic_simple_loop() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();
        fst.set_start(s0);
        fst.set_final(s1, TropicalWeight::one());

        // Create cycle: s0 -> s1 -> s0 with increasing weight
        fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(1.0), s1));
        fst.add_arc(s1, Arc::new(2, 2, TropicalWeight::new(10.0), s0)); // High weight - won't improve

        let distances = shortest_distance(&fst).unwrap();

        assert_eq!(distances[s0 as usize], TropicalWeight::one());
        assert_eq!(distances[s1 as usize], TropicalWeight::new(1.0));
    }

    #[test]
    fn test_empty_fst() {
        let fst = VectorFst::<TropicalWeight>::new();
        // No start state: every path sum is the empty sum. 0.3.0 returned an
        // error; OpenFst returns no distances and no error.
        let result = shortest_distance(&fst).unwrap();
        assert!(result.is_empty());
    }

    #[test]
    fn test_no_start_state() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        fst.add_state();
        // Don't set start state

        // No start state: the path sum to the one state is zero (see
        // test_empty_fst for the change from 0.3.0).
        let result = shortest_distance(&fst).unwrap();
        assert_eq!(result, vec![TropicalWeight::zero()]);
    }

    #[test]
    fn test_single_state() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        fst.set_start(s0);
        fst.set_final(s0, TropicalWeight::new(2.0));

        let distances = shortest_distance(&fst).unwrap();

        assert_eq!(distances[s0 as usize], TropicalWeight::one());
        assert_eq!(distances.len(), 1);
    }

    #[test]
    fn test_tropical_semiring() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();
        fst.set_start(s0);

        fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(3.0), s1));
        fst.add_arc(s0, Arc::new(2, 2, TropicalWeight::new(5.0), s1));

        let distances = shortest_distance(&fst).unwrap();

        // Tropical plus is min
        assert_eq!(distances[s1 as usize], TropicalWeight::new(3.0));
    }

    #[test]
    fn test_log_semiring() {
        let mut fst = VectorFst::<LogWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();
        fst.set_start(s0);

        fst.add_arc(s0, Arc::new(1, 1, LogWeight::new(1.0), s1));
        fst.add_arc(s0, Arc::new(2, 2, LogWeight::new(2.0), s1));

        let distances = shortest_distance(&fst).unwrap();

        assert_eq!(distances[s0 as usize], LogWeight::one());
        // Log semiring does log-add-exp
        assert!(distances[s1 as usize].value() < &2.0);
    }

    #[test]
    fn test_boolean_semiring() {
        let mut fst = VectorFst::<BooleanWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();
        fst.set_start(s0);

        fst.add_arc(s0, Arc::new(1, 1, BooleanWeight::one(), s1));

        let distances = shortest_distance(&fst).unwrap();

        assert_eq!(distances[s0 as usize], BooleanWeight::one());
        assert_eq!(distances[s1 as usize], BooleanWeight::one());
    }

    #[test]
    fn test_with_epsilon_transitions() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();
        let s2 = fst.add_state();
        fst.set_start(s0);

        fst.add_arc(s0, Arc::epsilon(TropicalWeight::new(0.5), s1));
        fst.add_arc(s1, Arc::new(1, 1, TropicalWeight::new(1.0), s2));

        let distances = shortest_distance(&fst).unwrap();

        assert_eq!(distances[s0 as usize], TropicalWeight::one());
        assert_eq!(distances[s1 as usize], TropicalWeight::new(0.5));
        assert_eq!(distances[s2 as usize], TropicalWeight::new(1.5));
    }

    #[test]
    fn test_convergence_cyclic() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        fst.set_start(s0);

        // Self-loop
        fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(5.0), s0));

        let distances = shortest_distance(&fst).unwrap();

        // Should converge to distance = 0.0 (start state)
        assert_eq!(distances[s0 as usize], TropicalWeight::one());
    }

    #[test]
    fn test_multiple_paths_diamond() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();
        let s2 = fst.add_state();
        let s3 = fst.add_state();

        fst.set_start(s0);

        // Diamond: s0 -> {s1, s2} -> s3
        fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(1.0), s1));
        fst.add_arc(s0, Arc::new(2, 2, TropicalWeight::new(3.0), s2));
        fst.add_arc(s1, Arc::new(3, 3, TropicalWeight::new(2.0), s3));
        fst.add_arc(s2, Arc::new(4, 4, TropicalWeight::new(1.0), s3));

        let distances = shortest_distance(&fst).unwrap();

        assert_eq!(distances[s0 as usize], TropicalWeight::one());
        assert_eq!(distances[s1 as usize], TropicalWeight::new(1.0));
        assert_eq!(distances[s2 as usize], TropicalWeight::new(3.0));
        // s3: min(1.0 + 2.0, 3.0 + 1.0) = min(3.0, 4.0) = 3.0
        assert_eq!(distances[s3 as usize], TropicalWeight::new(3.0));
    }
}

mod shortest_distance_acyclic_legacy {
    use super::*;

    use num_traits::One;

    #[test]
    fn test_acyclic_shortest_distance_simple() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();
        let s2 = fst.add_state();

        fst.set_start(s0);
        fst.set_final(s2, TropicalWeight::one());

        // Two paths: s0 -> s2 (weight 3.0) or s0 -> s1 -> s2 (weight 1.0 + 0.5 = 1.5)
        fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(3.0), s2));
        fst.add_arc(s0, Arc::new(2, 2, TropicalWeight::new(1.0), s1));
        fst.add_arc(s1, Arc::new(3, 3, TropicalWeight::new(0.5), s2));

        let distances = shortest_distance_acyclic(&fst).unwrap();

        assert_eq!(*distances[0].value(), 0.0); // Start state
        assert_eq!(*distances[1].value(), 1.0); // Via s0 -> s1
        assert_eq!(*distances[2].value(), 1.5); // min(3.0, 1.0 + 0.5) = 1.5
    }

    #[test]
    fn test_acyclic_shortest_distance_chain() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let mut states = Vec::new();

        for _ in 0..5 {
            states.push(fst.add_state());
        }

        fst.set_start(states[0]);
        fst.set_final(states[4], TropicalWeight::one());

        for i in 0..4 {
            fst.add_arc(
                states[i],
                Arc::new(1, 1, TropicalWeight::new(1.0), states[i + 1]),
            );
        }

        let distances = shortest_distance_acyclic(&fst).unwrap();

        for (i, dist) in distances.iter().enumerate() {
            assert_eq!(*dist.value(), i as f32);
        }
    }

    #[test]
    fn test_acyclic_shortest_distance_unreachable() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();
        let _s2 = fst.add_state(); // Unreachable

        fst.set_start(s0);
        fst.set_final(s1, TropicalWeight::one());
        fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(1.0), s1));

        let distances = shortest_distance_acyclic(&fst).unwrap();

        assert_eq!(*distances[0].value(), 0.0);
        assert_eq!(*distances[1].value(), 1.0);
        assert!(Semiring::is_zero(&distances[2])); // Unreachable
    }

    #[test]
    fn test_cyclic_fst_detection() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();

        fst.set_start(s0);
        fst.set_final(s1, TropicalWeight::one());

        // Create a cycle
        fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(1.0), s1));
        fst.add_arc(s1, Arc::new(2, 2, TropicalWeight::new(1.0), s0));

        assert!(shortest_distance_acyclic::<TropicalWeight, _>(&fst).is_err());
        assert!(!is_acyclic::<TropicalWeight, _>(&fst));
    }

    #[test]
    fn test_is_acyclic() {
        // Acyclic FST
        let mut fst1 = VectorFst::<TropicalWeight>::new();
        let s0 = fst1.add_state();
        let s1 = fst1.add_state();
        fst1.set_start(s0);
        fst1.set_final(s1, TropicalWeight::one());
        fst1.add_arc(s0, Arc::new(1, 1, TropicalWeight::one(), s1));

        assert!(is_acyclic(&fst1));

        // Cyclic FST
        let mut fst2 = VectorFst::<TropicalWeight>::new();
        let t0 = fst2.add_state();
        let t1 = fst2.add_state();
        fst2.set_start(t0);
        fst2.add_arc(t0, Arc::new(1, 1, TropicalWeight::one(), t1));
        fst2.add_arc(t1, Arc::new(2, 2, TropicalWeight::one(), t0));

        assert!(!is_acyclic(&fst2));
    }

    #[test]
    fn test_reverse_shortest_distance() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();
        let s2 = fst.add_state();

        fst.set_start(s0);
        fst.set_final(s2, TropicalWeight::new(0.5));

        fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(1.0), s1));
        fst.add_arc(s1, Arc::new(2, 2, TropicalWeight::new(2.0), s2));

        let distances = shortest_distance_acyclic_reverse(&fst).unwrap();

        // s2 -> final: 0.5 (final weight)
        assert_eq!(*distances[2].value(), 0.5);
        // s1 -> s2 -> final: 2.0 + 0.5 = 2.5
        assert_eq!(*distances[1].value(), 2.5);
        // s0 -> s1 -> s2 -> final: 1.0 + 2.0 + 0.5 = 3.5
        assert_eq!(*distances[0].value(), 3.5);
    }

    #[test]
    fn test_empty_fst() {
        let fst = VectorFst::<TropicalWeight>::new();
        let distances = shortest_distance_acyclic(&fst).unwrap();
        assert!(distances.is_empty());
    }

    #[test]
    fn test_auto_selects_acyclic() {
        let mut fst = VectorFst::<TropicalWeight>::new();
        let s0 = fst.add_state();
        let s1 = fst.add_state();
        fst.set_start(s0);
        fst.set_final(s1, TropicalWeight::one());
        fst.add_arc(s0, Arc::new(1, 1, TropicalWeight::new(1.0), s1));

        // Auto should work for acyclic FSTs
        let distances = shortest_distance_auto(&fst).unwrap();
        assert_eq!(*distances[1].value(), 1.0);
    }
}
