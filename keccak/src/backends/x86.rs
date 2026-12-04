//! x86/x86-64 backends computing several Keccak-p[1600] states in parallel.
//!
//! The backends hold lane `i` of every state in one vector register, the
//! layout of XKCP's `KeccakP-1600-times4` and `-times8` code, and share the
//! round below. The round is written out in full: theta, then rho and pi
//! as one step per lane, then chi. The rho offsets and the pi destinations
//! are those of FIPS 202 sections 3.2.2 and 3.2.3.

pub(crate) mod avx2;
pub(crate) mod avx512;

/// Applies theta, rho, pi and chi to `$s`, a `[V; 25]` of lane vectors.
///
/// The vector operations are supplied as macros: `$xor5`, `$xor2`,
/// `$rol` (rotate each 64-bit lane left by a literal), and `$chi`
/// (`a ^ (!b & c)`). Iota is applied by the caller.
macro_rules! theta_rho_pi_chi {
    ($s:ident, $xor5:ident, $xor2:ident, $rol:ident, $chi:ident) => {{
        let a = &mut $s;
        let c0 = $xor5!(a[0], a[5], a[10], a[15], a[20]);
        let c1 = $xor5!(a[1], a[6], a[11], a[16], a[21]);
        let c2 = $xor5!(a[2], a[7], a[12], a[17], a[22]);
        let c3 = $xor5!(a[3], a[8], a[13], a[18], a[23]);
        let c4 = $xor5!(a[4], a[9], a[14], a[19], a[24]);
        let d0 = $xor2!(c4, $rol!(c1, 1));
        let d1 = $xor2!(c0, $rol!(c2, 1));
        let d2 = $xor2!(c1, $rol!(c3, 1));
        let d3 = $xor2!(c2, $rol!(c4, 1));
        let d4 = $xor2!(c3, $rol!(c0, 1));
        let b0 = $xor2!(a[0], d0);
        let b1 = $rol!($xor2!(a[6], d1), 44);
        let b2 = $rol!($xor2!(a[12], d2), 43);
        let b3 = $rol!($xor2!(a[18], d3), 21);
        let b4 = $rol!($xor2!(a[24], d4), 14);
        let b5 = $rol!($xor2!(a[3], d3), 28);
        let b6 = $rol!($xor2!(a[9], d4), 20);
        let b7 = $rol!($xor2!(a[10], d0), 3);
        let b8 = $rol!($xor2!(a[16], d1), 45);
        let b9 = $rol!($xor2!(a[22], d2), 61);
        let b10 = $rol!($xor2!(a[1], d1), 1);
        let b11 = $rol!($xor2!(a[7], d2), 6);
        let b12 = $rol!($xor2!(a[13], d3), 25);
        let b13 = $rol!($xor2!(a[19], d4), 8);
        let b14 = $rol!($xor2!(a[20], d0), 18);
        let b15 = $rol!($xor2!(a[4], d4), 27);
        let b16 = $rol!($xor2!(a[5], d0), 36);
        let b17 = $rol!($xor2!(a[11], d1), 10);
        let b18 = $rol!($xor2!(a[17], d2), 15);
        let b19 = $rol!($xor2!(a[23], d3), 56);
        let b20 = $rol!($xor2!(a[2], d2), 62);
        let b21 = $rol!($xor2!(a[8], d3), 55);
        let b22 = $rol!($xor2!(a[14], d4), 39);
        let b23 = $rol!($xor2!(a[15], d0), 41);
        let b24 = $rol!($xor2!(a[21], d1), 2);
        a[0] = $chi!(b0, b1, b2);
        a[1] = $chi!(b1, b2, b3);
        a[2] = $chi!(b2, b3, b4);
        a[3] = $chi!(b3, b4, b0);
        a[4] = $chi!(b4, b0, b1);
        a[5] = $chi!(b5, b6, b7);
        a[6] = $chi!(b6, b7, b8);
        a[7] = $chi!(b7, b8, b9);
        a[8] = $chi!(b8, b9, b5);
        a[9] = $chi!(b9, b5, b6);
        a[10] = $chi!(b10, b11, b12);
        a[11] = $chi!(b11, b12, b13);
        a[12] = $chi!(b12, b13, b14);
        a[13] = $chi!(b13, b14, b10);
        a[14] = $chi!(b14, b10, b11);
        a[15] = $chi!(b15, b16, b17);
        a[16] = $chi!(b16, b17, b18);
        a[17] = $chi!(b17, b18, b19);
        a[18] = $chi!(b18, b19, b15);
        a[19] = $chi!(b19, b15, b16);
        a[20] = $chi!(b20, b21, b22);
        a[21] = $chi!(b21, b22, b23);
        a[22] = $chi!(b22, b23, b24);
        a[23] = $chi!(b23, b24, b20);
        a[24] = $chi!(b24, b20, b21);
    }};
}

use theta_rho_pi_chi;
