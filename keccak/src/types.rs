//! Helper type aliases.
use crate::PLEN;

/// 200-bit Keccak state.
pub type State200 = [u8; PLEN];
/// 400-bit Keccak state.
pub type State400 = [u16; PLEN];
/// 800-bit Keccak state.
pub type State800 = [u32; PLEN];
/// 1600-bit Keccak state.
pub type State1600 = [u64; PLEN];

/// A Keccak function which permutates [`State200`].
pub type Fn200 = fn(&mut State200);
/// A Keccak function which permutates [`State400`].
pub type Fn400 = fn(&mut State400);
/// A Keccak function which permutates [`State800`].
pub type Fn800 = fn(&mut State800);
/// A Keccak function which permutates [`State1600`].
pub type Fn1600 = fn(&mut State1600);

#[cfg(feature = "parallel")]
mod parallel {
    use super::State1600;
    use crate::{Backend, PLEN};
    use hybrid_array::{Array, ArraySize};

    /// 1600xN-bit state processed in parallel by a [`Backend`] implementation.
    pub type ParState1600<B> = Array<State1600, <B as Backend>::ParSize1600>;
    /// A Keccak function which permutates [`ParState1600`].
    pub type ParFn1600<B> = fn(&mut ParState1600<B>);

    /// 1600xN-bit state processed in parallel by a [`Backend`] implementation,
    /// held as 25 lanes: `lanes[i]` is word `i` of every state.
    ///
    /// This is the layout the parallel backends compute in, so a caller that
    /// builds its states lane by lane avoids the transposition to and from
    /// [`ParState1600`].
    pub type ParLanes1600<B> = [<B as Backend>::ParLane1600; PLEN];
    /// A Keccak function which permutates [`ParLanes1600`].
    pub type ParLanesFn1600<B> = fn(&mut ParLanes1600<B>);

    /// One 64-bit word of each of the states a [`Backend`] processes in
    /// parallel.
    pub trait ParLane: Copy {
        /// Number of states, equal to the backend's [`Backend::ParSize1600`].
        type Width: ArraySize;

        /// Returns the lane holding `word` in every state.
        #[must_use]
        fn splat(word: u64) -> Self;

        /// Returns the lane holding `word(i)` in state `i`.
        ///
        /// The words are taken one at a time, not as an array, so that a
        /// vector backend can place each one in its register directly: an
        /// array written word by word and then loaded as one vector stalls
        /// on store forwarding.
        #[must_use]
        fn from_fn(word: impl FnMut(usize) -> u64) -> Self;

        /// Returns the word of every state.
        #[must_use]
        fn to_words(self) -> Array<u64, Self::Width>;

        /// Returns the XOR of two lanes.
        #[must_use]
        fn xor(self, rhs: Self) -> Self;
    }

    /// Lanes kept as plain words, for backends with no vector lane type.
    impl<N: ArraySize> ParLane for Array<u64, N>
    where
        N::ArrayType<u64>: Copy,
    {
        type Width = N;

        #[inline(always)]
        fn splat(word: u64) -> Self {
            Array::from_fn(|_| word)
        }

        #[inline(always)]
        fn from_fn(word: impl FnMut(usize) -> u64) -> Self {
            Array::from_fn(word)
        }

        #[inline(always)]
        fn to_words(self) -> Array<u64, N> {
            self
        }

        #[inline(always)]
        fn xor(self, rhs: Self) -> Self {
            Array::from_fn(|i| self[i] ^ rhs[i])
        }
    }
}

#[cfg(feature = "parallel")]
pub use parallel::*;
