//! AVX-512 backend: eight Keccak-p[1600] states in parallel.

use crate::consts::{PLEN, RC};
use crate::types::Fn1600;
#[cfg(feature = "parallel")]
use crate::types::ParFn1600;

#[cfg(target_arch = "x86")]
use core::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;
use core::ptr;
#[cfg(feature = "parallel")]
use hybrid_array::{Array, typenum::U8};

/// x86 backend using AVX-512F for eight parallel states.
///
/// A single state runs the same round in 128-bit AVX-512VL registers, one
/// lane per register: the 32 vector registers hold the whole state, and the
/// three-input logic and rotate instructions shorten the round.
pub(crate) struct Backend;

impl crate::Backend for Backend {
    #[cfg(feature = "parallel")]
    type ParSize1600 = U8;

    #[inline]
    fn get_p1600<const ROUNDS: usize>() -> Fn1600 {
        // SAFETY: the backend is used only after required target feature checks
        |state| unsafe { p1600_avx512_single::<ROUNDS>(state) }
    }

    #[cfg(feature = "parallel")]
    #[inline]
    fn get_par_p1600<const ROUNDS: usize>() -> ParFn1600<Self> {
        // SAFETY: the backend is used only after required target feature checks
        |Array(states)| unsafe { p1600_avx512_times8::<ROUNDS>(states) }
    }
}

/// `vpternlogq` truth table for `a ^ b ^ c`.
const XOR3: i32 = 0x96;
/// `vpternlogq` truth table for `a ^ (!b & c)`, the chi step.
const CHI: i32 = 0xD2;

macro_rules! xor2 {
    ($a:expr, $b:expr) => {
        _mm512_xor_si512($a, $b)
    };
}

macro_rules! xor5 {
    ($a:expr, $b:expr, $c:expr, $d:expr, $e:expr) => {
        _mm512_ternarylogic_epi64::<XOR3>(_mm512_ternarylogic_epi64::<XOR3>($a, $b, $c), $d, $e)
    };
}

macro_rules! rol {
    ($x:expr, $n:literal) => {
        _mm512_rol_epi64::<$n>($x)
    };
}

macro_rules! chi {
    ($a:expr, $b:expr, $c:expr) => {
        _mm512_ternarylogic_epi64::<CHI>($a, $b, $c)
    };
}

/// Keccak-p[1600] with `ROUNDS` rounds over eight states at once.
#[target_feature(enable = "avx512f")]
fn p1600_avx512_times8<const ROUNDS: usize>(states: &mut [[u64; PLEN]; 8]) {
    const { assert!(ROUNDS <= RC.len()) };

    let mut s = load(states);
    for &rc in &RC[RC.len() - ROUNDS..] {
        super::theta_rho_pi_chi!(s, xor5, xor2, rol, chi);
        s[0] = xor2!(s[0], _mm512_set1_epi64(rc.cast_signed()));
    }
    store(states, &s);
}

macro_rules! xor2_128 {
    ($a:expr, $b:expr) => {
        _mm_xor_si128($a, $b)
    };
}

macro_rules! xor5_128 {
    ($a:expr, $b:expr, $c:expr, $d:expr, $e:expr) => {
        _mm_ternarylogic_epi64::<XOR3>(_mm_ternarylogic_epi64::<XOR3>($a, $b, $c), $d, $e)
    };
}

macro_rules! rol_128 {
    ($x:expr, $n:literal) => {
        _mm_rol_epi64::<$n>($x)
    };
}

macro_rules! chi_128 {
    ($a:expr, $b:expr, $c:expr) => {
        _mm_ternarylogic_epi64::<CHI>($a, $b, $c)
    };
}

/// Keccak-p[1600] with `ROUNDS` rounds over one state, lane `i` in the low
/// word of vector `i`.
#[target_feature(enable = "avx512f,avx512vl")]
fn p1600_avx512_single<const ROUNDS: usize>(state: &mut [u64; PLEN]) {
    const { assert!(ROUNDS <= RC.len()) };

    let mut s = state.map(|word| _mm_set1_epi64x(word.cast_signed()));
    for &rc in &RC[RC.len() - ROUNDS..] {
        super::theta_rho_pi_chi!(s, xor5_128, xor2_128, rol_128, chi_128);
        s[0] = xor2_128!(s[0], _mm_set1_epi64x(rc.cast_signed()));
    }
    for (word, lane) in state.iter_mut().zip(s) {
        // SAFETY: `word` is one `u64`, exactly the 8 bytes `movq` writes.
        unsafe { _mm_storel_epi64(ptr::from_mut(word).cast(), lane) };
    }
}

/// Transposes an 8x8 block of 64-bit words held as eight row vectors.
///
/// Three butterfly stages swap 1-, 2- and 4-word blocks. The transpose is
/// its own inverse, so it serves both load and store.
#[target_feature(enable = "avx512f")]
fn transpose8(rows: [__m512i; 8]) -> [__m512i; 8] {
    let [r0, r1, r2, r3, r4, r5, r6, r7] = rows;
    // Stage 1: interleave single words of row pairs (0,1), (2,3), (4,5), (6,7).
    let t0 = _mm512_unpacklo_epi64(r0, r1);
    let t1 = _mm512_unpackhi_epi64(r0, r1);
    let t2 = _mm512_unpacklo_epi64(r2, r3);
    let t3 = _mm512_unpackhi_epi64(r2, r3);
    let t4 = _mm512_unpacklo_epi64(r4, r5);
    let t5 = _mm512_unpackhi_epi64(r4, r5);
    let t6 = _mm512_unpacklo_epi64(r6, r7);
    let t7 = _mm512_unpackhi_epi64(r6, r7);
    // Stage 2: interleave word pairs.
    let even = _mm512_setr_epi64(0, 1, 8, 9, 4, 5, 12, 13);
    let odd = _mm512_setr_epi64(2, 3, 10, 11, 6, 7, 14, 15);
    let u0 = _mm512_permutex2var_epi64(t0, even, t2);
    let u1 = _mm512_permutex2var_epi64(t1, even, t3);
    let u2 = _mm512_permutex2var_epi64(t0, odd, t2);
    let u3 = _mm512_permutex2var_epi64(t1, odd, t3);
    let u4 = _mm512_permutex2var_epi64(t4, even, t6);
    let u5 = _mm512_permutex2var_epi64(t5, even, t7);
    let u6 = _mm512_permutex2var_epi64(t4, odd, t6);
    let u7 = _mm512_permutex2var_epi64(t5, odd, t7);
    // Stage 3: interleave 256-bit halves.
    [
        _mm512_shuffle_i64x2::<0x44>(u0, u4),
        _mm512_shuffle_i64x2::<0x44>(u1, u5),
        _mm512_shuffle_i64x2::<0x44>(u2, u6),
        _mm512_shuffle_i64x2::<0x44>(u3, u7),
        _mm512_shuffle_i64x2::<0xEE>(u0, u4),
        _mm512_shuffle_i64x2::<0xEE>(u1, u5),
        _mm512_shuffle_i64x2::<0xEE>(u2, u6),
        _mm512_shuffle_i64x2::<0xEE>(u3, u7),
    ]
}

/// Loads eight states into 25 vectors, lane `i` of every state in vector `i`.
#[target_feature(enable = "avx512f")]
fn load(states: &[[u64; PLEN]; 8]) -> [__m512i; PLEN] {
    let mut s = [_mm512_setzero_si512(); PLEN];
    let rows = states.each_ref().map(|st| st.as_chunks::<8>());
    let (lanes, last) = s.as_chunks_mut::<8>();
    for (i, dst) in lanes.iter_mut().enumerate() {
        let block = rows.map(|(chunks, _)| {
            // SAFETY: `chunks[i]` is eight contiguous `u64`, exactly the 64 bytes
            // an unaligned 512-bit load reads.
            unsafe { _mm512_loadu_si512(ptr::from_ref(&chunks[i]).cast()) }
        });
        *dst = transpose8(block);
    }
    if let [dst] = last {
        let words = states.map(|st| st[PLEN - 1]);
        // SAFETY: `words` is eight contiguous `u64`, exactly the 64 bytes an
        // unaligned 512-bit load reads.
        *dst = unsafe { _mm512_loadu_si512(ptr::from_ref(&words).cast()) };
    }
    s
}

/// Stores 25 lane vectors back into eight states; the inverse of [`load`].
#[target_feature(enable = "avx512f")]
fn store(states: &mut [[u64; PLEN]; 8], s: &[__m512i; PLEN]) {
    let (lanes, last) = s.as_chunks::<8>();
    for (i, src) in lanes.iter().enumerate() {
        let rows = transpose8(*src);
        for (state, row) in states.iter_mut().zip(rows) {
            let (chunks, _) = state.as_chunks_mut::<8>();
            // SAFETY: `chunks[i]` is eight contiguous `u64`, exactly the 64 bytes
            // an unaligned 512-bit store writes.
            unsafe { _mm512_storeu_si512(ptr::from_mut(&mut chunks[i]).cast(), row) };
        }
    }
    if let [v] = last {
        let mut words = [0u64; 8];
        // SAFETY: `words` is eight contiguous `u64`, exactly the 64 bytes an
        // unaligned 512-bit store writes.
        unsafe { _mm512_storeu_si512(ptr::from_mut(&mut words).cast(), *v) };
        for (state, word) in states.iter_mut().zip(words) {
            state[PLEN - 1] = word;
        }
    }
}
