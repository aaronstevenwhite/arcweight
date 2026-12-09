// one relaxation of target state t: the semiring sum of init_bits and of
// d[s] (x) w over the incoming arcs a = in_offsets[t]..in_offsets[t + 1],
// whose sources and weights are in_sources[a] and in_weights[a]. d[s] is
// read through source_value, which each module defines. one invocation owns
// t, so the reduction needs no atomics.

// tropical: min and +.
fn relax_tropical(t: u32, init_bits: u32) -> u32 {
    var has = init_bits != POS_INF;
    var best = 0.0;
    if (has) {
        best = bitcast<f32>(init_bits);
    }
    let hi = in_offsets[t + 1u];
    for (var a = in_offsets[t]; a < hi; a++) {
        let d = source_value(in_sources[a]);
        let w = in_weights[a];
        if (d != POS_INF && w != POS_INF) {
            let v = bitcast<f32>(d) + bitcast<f32>(w);
            if (!has || v < best) {
                best = v;
                has = true;
            }
        }
    }
    return select(POS_INF, bitcast<u32>(best), has);
}

// log, in negated logarithms: m - log(sum_i exp(m - v_i)) over the finite
// terms v_i, with m the smallest, so every exponent is at most zero.
fn relax_log(t: u32, init_bits: u32) -> u32 {
    var has = init_bits != POS_INF;
    var m = 0.0;
    if (has) {
        m = bitcast<f32>(init_bits);
    }
    let lo = in_offsets[t];
    let hi = in_offsets[t + 1u];
    for (var a = lo; a < hi; a++) {
        let d = source_value(in_sources[a]);
        let w = in_weights[a];
        if (d != POS_INF && w != POS_INF) {
            let v = bitcast<f32>(d) + bitcast<f32>(w);
            if (!has || v < m) {
                m = v;
                has = true;
            }
        }
    }
    if (!has) {
        return POS_INF;
    }
    var s = 0.0;
    if (init_bits != POS_INF) {
        s += exp(m - bitcast<f32>(init_bits));
    }
    for (var a = lo; a < hi; a++) {
        let d = source_value(in_sources[a]);
        let w = in_weights[a];
        if (d != POS_INF && w != POS_INF) {
            s += exp(m - (bitcast<f32>(d) + bitcast<f32>(w)));
        }
    }
    return bitcast<u32>(m - log(s));
}
