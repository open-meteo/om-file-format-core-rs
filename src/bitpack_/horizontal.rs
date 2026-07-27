//! Fully unrolled horizontal 32-value bitpacking.
//!
//! Each width uses flat 64-bit accumulator expressions, matching TurboPFor's
//! horizontal macro shape. Byte slices preserve no-alias information and permit
//! unaligned wire access without constructing invalid integer references.

#[inline(always)]
unsafe fn load64(input: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes((input.as_ptr().add(offset) as *const [u8; 8]).read_unaligned())
}

#[inline(always)]
unsafe fn load32(input: &[u8], offset: usize) -> u64 {
    u32::from_le_bytes((input.as_ptr().add(offset) as *const [u8; 4]).read_unaligned()) as u64
}

#[inline(always)]
unsafe fn store64(output: &mut [u8], offset: usize, value: u64) {
    (output.as_mut_ptr().add(offset) as *mut [u8; 8]).write_unaligned(value.to_le_bytes());
}

#[inline(always)]
unsafe fn store32(output: &mut [u8], offset: usize, value: u32) {
    (output.as_mut_ptr().add(offset) as *mut [u8; 4]).write_unaligned(value.to_le_bytes());
}

macro_rules! for_each_32 {
    ($operation:ident) => {
        $operation!(0);
        $operation!(1);
        $operation!(2);
        $operation!(3);
        $operation!(4);
        $operation!(5);
        $operation!(6);
        $operation!(7);
        $operation!(8);
        $operation!(9);
        $operation!(10);
        $operation!(11);
        $operation!(12);
        $operation!(13);
        $operation!(14);
        $operation!(15);
        $operation!(16);
        $operation!(17);
        $operation!(18);
        $operation!(19);
        $operation!(20);
        $operation!(21);
        $operation!(22);
        $operation!(23);
        $operation!(24);
        $operation!(25);
        $operation!(26);
        $operation!(27);
        $operation!(28);
        $operation!(29);
        $operation!(30);
        $operation!(31);
    };
}

#[inline(always)]
#[allow(unused_assignments)]
unsafe fn pack_compact<const B: u32>(input: &[u32], output: &mut [u8]) {
    let input = &input[..32];
    let output = &mut output[..B as usize * 4];
    let mut accumulator = 0u64;
    let mut bits = 0u32;
    let mut word = 0usize;
    macro_rules! pack_item {
        ($index:literal) => {{
            accumulator |= (input[$index] as u64) << bits;
            bits += B;
            if bits >= 32 {
                store32(output, word * 4, accumulator as u32);
                accumulator >>= 32;
                bits -= 32;
                word += 1;
            }
        }};
    }
    for_each_32!(pack_item);
    debug_assert_eq!(bits, 0);
    debug_assert_eq!(word, B as usize);
}

/// Pack output words in a regular loop so LLVM can vectorize independent
/// wire-word construction across one horizontal block.
#[inline(always)]
#[allow(unused_assignments)]
unsafe fn pack_output_words<const B: u32>(input: &[u32], output: &mut [u8]) {
    let input = &input[..32];
    let output = &mut output[..B as usize * 4];
    for word in 0..B as usize / 2 {
        let start = word * 64;
        let first = start / B as usize;
        let offset = start % B as usize;
        let mut packed = (input[first] as u64) >> offset;
        let mut shift = B as usize - offset;
        macro_rules! append {
            ($next:literal) => {
                if shift < 64 {
                    packed |= (input[first + $next] as u64) << shift;
                    shift += B as usize;
                }
            };
        }
        append!(1);
        append!(2);
        append!(3);
        append!(4);
        append!(5);
        append!(6);
        store64(output, word * 8, packed);
    }
    if B & 1 != 0 {
        let word = B as usize / 2;
        let start = word * 64;
        let first = start / B as usize;
        let offset = start % B as usize;
        let mut packed = (input[first] as u64) >> offset;
        let mut shift = B as usize - offset;
        macro_rules! append_tail {
            ($next:literal) => {
                if shift < 32 {
                    packed |= (input[first + $next] as u64) << shift;
                    shift += B as usize;
                }
            };
        }
        append_tail!(1);
        append_tail!(2);
        append_tail!(3);
        store32(output, word * 8, packed as u32);
    }
}

/// Compile-time-expand the output-word formulation when a dynamic word loop
/// leads LLVM to choose expensive gathers.
#[inline(always)]
#[allow(unused_assignments)]
unsafe fn pack_output_words_unrolled<const B: u32>(input: &[u32], output: &mut [u8]) {
    let input = &input[..32];
    let output = &mut output[..B as usize * 4];
    macro_rules! pack_word {
        ($word:literal) => {
            if $word < B as usize / 2 {
                const WORD: usize = $word;
                let start = WORD * 64;
                let first = start / B as usize;
                let offset = start % B as usize;
                let mut packed = (input[first] as u64) >> offset;
                let mut shift = B as usize - offset;
                macro_rules! append {
                    ($next:literal) => {
                        if shift < 64 {
                            packed |= (input[first + $next] as u64) << shift;
                            shift += B as usize;
                        }
                    };
                }
                append!(1);
                append!(2);
                append!(3);
                append!(4);
                store64(output, WORD * 8, packed);
            }
        };
    }
    pack_word!(0);
    pack_word!(1);
    pack_word!(2);
    pack_word!(3);
    pack_word!(4);
    pack_word!(5);
    pack_word!(6);
    pack_word!(7);
    pack_word!(8);
    pack_word!(9);
    pack_word!(10);
    if B & 1 != 0 {
        let word = B as usize / 2;
        let start = word * 64;
        let first = start / B as usize;
        let offset = start % B as usize;
        let mut packed = (input[first] as u64) >> offset;
        let mut shift = B as usize - offset;
        macro_rules! append_tail {
            ($next:literal) => {
                if shift < 32 {
                    packed |= (input[first + $next] as u64) << shift;
                    shift += B as usize;
                }
            };
        }
        append_tail!(1);
        append_tail!(2);
        store32(output, word * 8, packed as u32);
    }
}

/// Pack through independent 32-bit wire words.
///
/// This form has no accumulator dependency chain. LLVM can schedule the
/// compile-time-indexed shifts and ORs independently while the exact slices
/// preserve the input/output no-alias contract.
#[inline(always)]
unsafe fn pack_words<const B: u32>(input: &[u32], output: &mut [u8]) {
    let input = &input[..32];
    let output = &mut output[..B as usize * 4];
    let mut words = [0u32; 32];
    macro_rules! pack_item {
        ($index:literal) => {{
            const INDEX: usize = $index;
            let bit = INDEX * B as usize;
            let word = bit / 32;
            let shift = bit & 31;
            words[word] |= input[INDEX] << shift;
            if shift + B as usize > 32 {
                words[word + 1] |= input[INDEX] >> (32 - shift);
            }
        }};
    }
    for_each_32!(pack_item);
    for (index, word) in words[..B as usize].iter().copied().enumerate() {
        store32(output, index * 4, word);
    }
}

#[inline(always)]
unsafe fn pack_b1(input: &[u32], output: &mut [u8]) {
    let input = &input[..32];
    let output = &mut output[..4];
    store32(
        output,
        0,
        (input[0] as u64
            | (input[1] as u64) << 1
            | (input[2] as u64) << 2
            | (input[3] as u64) << 3
            | (input[4] as u64) << 4
            | (input[5] as u64) << 5
            | (input[6] as u64) << 6
            | (input[7] as u64) << 7
            | (input[8] as u64) << 8
            | (input[9] as u64) << 9
            | (input[10] as u64) << 10
            | (input[11] as u64) << 11
            | (input[12] as u64) << 12
            | (input[13] as u64) << 13
            | (input[14] as u64) << 14
            | (input[15] as u64) << 15
            | (input[16] as u64) << 16
            | (input[17] as u64) << 17
            | (input[18] as u64) << 18
            | (input[19] as u64) << 19
            | (input[20] as u64) << 20
            | (input[21] as u64) << 21
            | (input[22] as u64) << 22
            | (input[23] as u64) << 23
            | (input[24] as u64) << 24
            | (input[25] as u64) << 25
            | (input[26] as u64) << 26
            | (input[27] as u64) << 27
            | (input[28] as u64) << 28
            | (input[29] as u64) << 29
            | (input[30] as u64) << 30
            | (input[31] as u64) << 31) as u32,
    );
}

#[inline(always)]
unsafe fn unpack_b1(input: &[u8], output: &mut [u32]) {
    let input = &input[..4];
    let output = &mut output[..32];
    output[0] = (load32(input, 0) & ((1u64 << 1) - 1)) as u32;
    output[1] = ((load32(input, 0) >> 1) & ((1u64 << 1) - 1)) as u32;
    output[2] = ((load32(input, 0) >> 2) & ((1u64 << 1) - 1)) as u32;
    output[3] = ((load32(input, 0) >> 3) & ((1u64 << 1) - 1)) as u32;
    output[4] = ((load32(input, 0) >> 4) & ((1u64 << 1) - 1)) as u32;
    output[5] = ((load32(input, 0) >> 5) & ((1u64 << 1) - 1)) as u32;
    output[6] = ((load32(input, 0) >> 6) & ((1u64 << 1) - 1)) as u32;
    output[7] = ((load32(input, 0) >> 7) & ((1u64 << 1) - 1)) as u32;
    output[8] = ((load32(input, 0) >> 8) & ((1u64 << 1) - 1)) as u32;
    output[9] = ((load32(input, 0) >> 9) & ((1u64 << 1) - 1)) as u32;
    output[10] = ((load32(input, 0) >> 10) & ((1u64 << 1) - 1)) as u32;
    output[11] = ((load32(input, 0) >> 11) & ((1u64 << 1) - 1)) as u32;
    output[12] = ((load32(input, 0) >> 12) & ((1u64 << 1) - 1)) as u32;
    output[13] = ((load32(input, 0) >> 13) & ((1u64 << 1) - 1)) as u32;
    output[14] = ((load32(input, 0) >> 14) & ((1u64 << 1) - 1)) as u32;
    output[15] = ((load32(input, 0) >> 15) & ((1u64 << 1) - 1)) as u32;
    output[16] = ((load32(input, 0) >> 16) & ((1u64 << 1) - 1)) as u32;
    output[17] = ((load32(input, 0) >> 17) & ((1u64 << 1) - 1)) as u32;
    output[18] = ((load32(input, 0) >> 18) & ((1u64 << 1) - 1)) as u32;
    output[19] = ((load32(input, 0) >> 19) & ((1u64 << 1) - 1)) as u32;
    output[20] = ((load32(input, 0) >> 20) & ((1u64 << 1) - 1)) as u32;
    output[21] = ((load32(input, 0) >> 21) & ((1u64 << 1) - 1)) as u32;
    output[22] = ((load32(input, 0) >> 22) & ((1u64 << 1) - 1)) as u32;
    output[23] = ((load32(input, 0) >> 23) & ((1u64 << 1) - 1)) as u32;
    output[24] = ((load32(input, 0) >> 24) & ((1u64 << 1) - 1)) as u32;
    output[25] = ((load32(input, 0) >> 25) & ((1u64 << 1) - 1)) as u32;
    output[26] = ((load32(input, 0) >> 26) & ((1u64 << 1) - 1)) as u32;
    output[27] = ((load32(input, 0) >> 27) & ((1u64 << 1) - 1)) as u32;
    output[28] = ((load32(input, 0) >> 28) & ((1u64 << 1) - 1)) as u32;
    output[29] = ((load32(input, 0) >> 29) & ((1u64 << 1) - 1)) as u32;
    output[30] = ((load32(input, 0) >> 30) & ((1u64 << 1) - 1)) as u32;
    output[31] = ((load32(input, 0) >> 31) & ((1u64 << 1) - 1)) as u32;
}

#[inline(always)]
unsafe fn pack_b2(input: &[u32], output: &mut [u8]) {
    let input = &input[..32];
    let output = &mut output[..8];
    store64(
        output,
        0,
        input[0] as u64
            | (input[1] as u64) << 2
            | (input[2] as u64) << 4
            | (input[3] as u64) << 6
            | (input[4] as u64) << 8
            | (input[5] as u64) << 10
            | (input[6] as u64) << 12
            | (input[7] as u64) << 14
            | (input[8] as u64) << 16
            | (input[9] as u64) << 18
            | (input[10] as u64) << 20
            | (input[11] as u64) << 22
            | (input[12] as u64) << 24
            | (input[13] as u64) << 26
            | (input[14] as u64) << 28
            | (input[15] as u64) << 30
            | (input[16] as u64) << 32
            | (input[17] as u64) << 34
            | (input[18] as u64) << 36
            | (input[19] as u64) << 38
            | (input[20] as u64) << 40
            | (input[21] as u64) << 42
            | (input[22] as u64) << 44
            | (input[23] as u64) << 46
            | (input[24] as u64) << 48
            | (input[25] as u64) << 50
            | (input[26] as u64) << 52
            | (input[27] as u64) << 54
            | (input[28] as u64) << 56
            | (input[29] as u64) << 58
            | (input[30] as u64) << 60
            | (input[31] as u64) << 62,
    );
}

#[inline(always)]
unsafe fn unpack_b2(input: &[u8], output: &mut [u32]) {
    let input = &input[..8];
    let output = &mut output[..32];
    output[0] = (load64(input, 0) & ((1u64 << 2) - 1)) as u32;
    output[1] = ((load64(input, 0) >> 2) & ((1u64 << 2) - 1)) as u32;
    output[2] = ((load64(input, 0) >> 4) & ((1u64 << 2) - 1)) as u32;
    output[3] = ((load64(input, 0) >> 6) & ((1u64 << 2) - 1)) as u32;
    output[4] = ((load64(input, 0) >> 8) & ((1u64 << 2) - 1)) as u32;
    output[5] = ((load64(input, 0) >> 10) & ((1u64 << 2) - 1)) as u32;
    output[6] = ((load64(input, 0) >> 12) & ((1u64 << 2) - 1)) as u32;
    output[7] = ((load64(input, 0) >> 14) & ((1u64 << 2) - 1)) as u32;
    output[8] = ((load64(input, 0) >> 16) & ((1u64 << 2) - 1)) as u32;
    output[9] = ((load64(input, 0) >> 18) & ((1u64 << 2) - 1)) as u32;
    output[10] = ((load64(input, 0) >> 20) & ((1u64 << 2) - 1)) as u32;
    output[11] = ((load64(input, 0) >> 22) & ((1u64 << 2) - 1)) as u32;
    output[12] = ((load64(input, 0) >> 24) & ((1u64 << 2) - 1)) as u32;
    output[13] = ((load64(input, 0) >> 26) & ((1u64 << 2) - 1)) as u32;
    output[14] = ((load64(input, 0) >> 28) & ((1u64 << 2) - 1)) as u32;
    output[15] = ((load64(input, 0) >> 30) & ((1u64 << 2) - 1)) as u32;
    output[16] = ((load64(input, 0) >> 32) & ((1u64 << 2) - 1)) as u32;
    output[17] = ((load64(input, 0) >> 34) & ((1u64 << 2) - 1)) as u32;
    output[18] = ((load64(input, 0) >> 36) & ((1u64 << 2) - 1)) as u32;
    output[19] = ((load64(input, 0) >> 38) & ((1u64 << 2) - 1)) as u32;
    output[20] = ((load64(input, 0) >> 40) & ((1u64 << 2) - 1)) as u32;
    output[21] = ((load64(input, 0) >> 42) & ((1u64 << 2) - 1)) as u32;
    output[22] = ((load64(input, 0) >> 44) & ((1u64 << 2) - 1)) as u32;
    output[23] = ((load64(input, 0) >> 46) & ((1u64 << 2) - 1)) as u32;
    output[24] = ((load64(input, 0) >> 48) & ((1u64 << 2) - 1)) as u32;
    output[25] = ((load64(input, 0) >> 50) & ((1u64 << 2) - 1)) as u32;
    output[26] = ((load64(input, 0) >> 52) & ((1u64 << 2) - 1)) as u32;
    output[27] = ((load64(input, 0) >> 54) & ((1u64 << 2) - 1)) as u32;
    output[28] = ((load64(input, 0) >> 56) & ((1u64 << 2) - 1)) as u32;
    output[29] = ((load64(input, 0) >> 58) & ((1u64 << 2) - 1)) as u32;
    output[30] = ((load64(input, 0) >> 60) & ((1u64 << 2) - 1)) as u32;
    output[31] = ((load64(input, 0) >> 62) & ((1u64 << 2) - 1)) as u32;
}

#[inline(always)]
unsafe fn pack_b3(input: &[u32], output: &mut [u8]) {
    let input = &input[..32];
    let output = &mut output[..12];
    store64(
        output,
        0,
        input[0] as u64
            | (input[1] as u64) << 3
            | (input[2] as u64) << 6
            | (input[3] as u64) << 9
            | (input[4] as u64) << 12
            | (input[5] as u64) << 15
            | (input[6] as u64) << 18
            | (input[7] as u64) << 21
            | (input[8] as u64) << 24
            | (input[9] as u64) << 27
            | (input[10] as u64) << 30
            | (input[11] as u64) << 33
            | (input[12] as u64) << 36
            | (input[13] as u64) << 39
            | (input[14] as u64) << 42
            | (input[15] as u64) << 45
            | (input[16] as u64) << 48
            | (input[17] as u64) << 51
            | (input[18] as u64) << 54
            | (input[19] as u64) << 57
            | (input[20] as u64) << 60
            | (input[21] as u64) << 63,
    );
    store32(
        output,
        8,
        ((input[21] as u64) >> 1
            | (input[22] as u64) << 2
            | (input[23] as u64) << 5
            | (input[24] as u64) << 8
            | (input[25] as u64) << 11
            | (input[26] as u64) << 14
            | (input[27] as u64) << 17
            | (input[28] as u64) << 20
            | (input[29] as u64) << 23
            | (input[30] as u64) << 26
            | (input[31] as u64) << 29) as u32,
    );
}

#[inline(always)]
unsafe fn unpack_b3(input: &[u8], output: &mut [u32]) {
    let input = &input[..12];
    let output = &mut output[..32];
    let w0 = load64(input, 0);
    let w1 = load32(input, 8);
    output[0] = (w0 & 7) as u32;
    output[1] = ((w0 >> 3) & 7) as u32;
    output[2] = ((w0 >> 6) & 7) as u32;
    output[3] = ((w0 >> 9) & 7) as u32;
    output[4] = ((w0 >> 12) & 7) as u32;
    output[5] = ((w0 >> 15) & 7) as u32;
    output[6] = ((w0 >> 18) & 7) as u32;
    output[7] = ((w0 >> 21) & 7) as u32;
    output[8] = ((w0 >> 24) & 7) as u32;
    output[9] = ((w0 >> 27) & 7) as u32;
    output[10] = ((w0 >> 30) & 7) as u32;
    output[11] = ((w0 >> 33) & 7) as u32;
    output[12] = ((w0 >> 36) & 7) as u32;
    output[13] = ((w0 >> 39) & 7) as u32;
    output[14] = ((w0 >> 42) & 7) as u32;
    output[15] = ((w0 >> 45) & 7) as u32;
    output[16] = ((w0 >> 48) & 7) as u32;
    output[17] = ((w0 >> 51) & 7) as u32;
    output[18] = ((w0 >> 54) & 7) as u32;
    output[19] = ((w0 >> 57) & 7) as u32;
    output[20] = ((w0 >> 60) & 7) as u32;
    output[21] = ((w0 >> 63) | (w1 << 1)) as u32 & 7;
    output[22] = ((w1 >> 2) & 7) as u32;
    output[23] = ((w1 >> 5) & 7) as u32;
    output[24] = ((w1 >> 8) & 7) as u32;
    output[25] = ((w1 >> 11) & 7) as u32;
    output[26] = ((w1 >> 14) & 7) as u32;
    output[27] = ((w1 >> 17) & 7) as u32;
    output[28] = ((w1 >> 20) & 7) as u32;
    output[29] = ((w1 >> 23) & 7) as u32;
    output[30] = ((w1 >> 26) & 7) as u32;
    output[31] = ((w1 >> 29) & 7) as u32;
}

#[inline(always)]
unsafe fn pack_b4(input: &[u32], output: &mut [u8]) {
    let input = &input[..32];
    let output = &mut output[..16];
    store64(
        output,
        0,
        input[0] as u64
            | (input[1] as u64) << 4
            | (input[2] as u64) << 8
            | (input[3] as u64) << 12
            | (input[4] as u64) << 16
            | (input[5] as u64) << 20
            | (input[6] as u64) << 24
            | (input[7] as u64) << 28
            | (input[8] as u64) << 32
            | (input[9] as u64) << 36
            | (input[10] as u64) << 40
            | (input[11] as u64) << 44
            | (input[12] as u64) << 48
            | (input[13] as u64) << 52
            | (input[14] as u64) << 56
            | (input[15] as u64) << 60,
    );
    store64(
        output,
        8,
        input[16] as u64
            | (input[17] as u64) << 4
            | (input[18] as u64) << 8
            | (input[19] as u64) << 12
            | (input[20] as u64) << 16
            | (input[21] as u64) << 20
            | (input[22] as u64) << 24
            | (input[23] as u64) << 28
            | (input[24] as u64) << 32
            | (input[25] as u64) << 36
            | (input[26] as u64) << 40
            | (input[27] as u64) << 44
            | (input[28] as u64) << 48
            | (input[29] as u64) << 52
            | (input[30] as u64) << 56
            | (input[31] as u64) << 60,
    );
}

#[inline(always)]
unsafe fn unpack_b4(input: &[u8], output: &mut [u32]) {
    let input = &input[..16];
    let output = &mut output[..32];
    output[0] = (load64(input, 0) & ((1u64 << 4) - 1)) as u32;
    output[1] = ((load64(input, 0) >> 4) & ((1u64 << 4) - 1)) as u32;
    output[2] = ((load64(input, 0) >> 8) & ((1u64 << 4) - 1)) as u32;
    output[3] = ((load64(input, 0) >> 12) & ((1u64 << 4) - 1)) as u32;
    output[4] = ((load64(input, 0) >> 16) & ((1u64 << 4) - 1)) as u32;
    output[5] = ((load64(input, 0) >> 20) & ((1u64 << 4) - 1)) as u32;
    output[6] = ((load64(input, 0) >> 24) & ((1u64 << 4) - 1)) as u32;
    output[7] = ((load64(input, 0) >> 28) & ((1u64 << 4) - 1)) as u32;
    output[8] = ((load64(input, 0) >> 32) & ((1u64 << 4) - 1)) as u32;
    output[9] = ((load64(input, 0) >> 36) & ((1u64 << 4) - 1)) as u32;
    output[10] = ((load64(input, 0) >> 40) & ((1u64 << 4) - 1)) as u32;
    output[11] = ((load64(input, 0) >> 44) & ((1u64 << 4) - 1)) as u32;
    output[12] = ((load64(input, 0) >> 48) & ((1u64 << 4) - 1)) as u32;
    output[13] = ((load64(input, 0) >> 52) & ((1u64 << 4) - 1)) as u32;
    output[14] = ((load64(input, 0) >> 56) & ((1u64 << 4) - 1)) as u32;
    output[15] = ((load64(input, 0) >> 60) & ((1u64 << 4) - 1)) as u32;
    output[16] = (load64(input, 8) & ((1u64 << 4) - 1)) as u32;
    output[17] = ((load64(input, 8) >> 4) & ((1u64 << 4) - 1)) as u32;
    output[18] = ((load64(input, 8) >> 8) & ((1u64 << 4) - 1)) as u32;
    output[19] = ((load64(input, 8) >> 12) & ((1u64 << 4) - 1)) as u32;
    output[20] = ((load64(input, 8) >> 16) & ((1u64 << 4) - 1)) as u32;
    output[21] = ((load64(input, 8) >> 20) & ((1u64 << 4) - 1)) as u32;
    output[22] = ((load64(input, 8) >> 24) & ((1u64 << 4) - 1)) as u32;
    output[23] = ((load64(input, 8) >> 28) & ((1u64 << 4) - 1)) as u32;
    output[24] = ((load64(input, 8) >> 32) & ((1u64 << 4) - 1)) as u32;
    output[25] = ((load64(input, 8) >> 36) & ((1u64 << 4) - 1)) as u32;
    output[26] = ((load64(input, 8) >> 40) & ((1u64 << 4) - 1)) as u32;
    output[27] = ((load64(input, 8) >> 44) & ((1u64 << 4) - 1)) as u32;
    output[28] = ((load64(input, 8) >> 48) & ((1u64 << 4) - 1)) as u32;
    output[29] = ((load64(input, 8) >> 52) & ((1u64 << 4) - 1)) as u32;
    output[30] = ((load64(input, 8) >> 56) & ((1u64 << 4) - 1)) as u32;
    output[31] = ((load64(input, 8) >> 60) & ((1u64 << 4) - 1)) as u32;
}

#[inline(always)]
unsafe fn pack_b5(input: &[u32], output: &mut [u8]) {
    let input = &input[..32];
    let output = &mut output[..20];
    store64(
        output,
        0,
        input[0] as u64
            | (input[1] as u64) << 5
            | (input[2] as u64) << 10
            | (input[3] as u64) << 15
            | (input[4] as u64) << 20
            | (input[5] as u64) << 25
            | (input[6] as u64) << 30
            | (input[7] as u64) << 35
            | (input[8] as u64) << 40
            | (input[9] as u64) << 45
            | (input[10] as u64) << 50
            | (input[11] as u64) << 55
            | (input[12] as u64) << 60,
    );
    store64(
        output,
        8,
        (input[12] as u64) >> 4
            | (input[13] as u64) << 1
            | (input[14] as u64) << 6
            | (input[15] as u64) << 11
            | (input[16] as u64) << 16
            | (input[17] as u64) << 21
            | (input[18] as u64) << 26
            | (input[19] as u64) << 31
            | (input[20] as u64) << 36
            | (input[21] as u64) << 41
            | (input[22] as u64) << 46
            | (input[23] as u64) << 51
            | (input[24] as u64) << 56
            | (input[25] as u64) << 61,
    );
    store32(
        output,
        16,
        ((input[25] as u64) >> 3
            | (input[26] as u64) << 2
            | (input[27] as u64) << 7
            | (input[28] as u64) << 12
            | (input[29] as u64) << 17
            | (input[30] as u64) << 22
            | (input[31] as u64) << 27) as u32,
    );
}

#[inline(always)]
unsafe fn unpack_b5(input: &[u8], output: &mut [u32]) {
    let input = &input[..20];
    let output = &mut output[..32];
    output[0] = (load64(input, 0) & ((1u64 << 5) - 1)) as u32;
    output[1] = ((load64(input, 0) >> 5) & ((1u64 << 5) - 1)) as u32;
    output[2] = ((load64(input, 0) >> 10) & ((1u64 << 5) - 1)) as u32;
    output[3] = ((load64(input, 0) >> 15) & ((1u64 << 5) - 1)) as u32;
    output[4] = ((load64(input, 0) >> 20) & ((1u64 << 5) - 1)) as u32;
    output[5] = ((load64(input, 0) >> 25) & ((1u64 << 5) - 1)) as u32;
    output[6] = ((load64(input, 0) >> 30) & ((1u64 << 5) - 1)) as u32;
    output[7] = ((load64(input, 0) >> 35) & ((1u64 << 5) - 1)) as u32;
    output[8] = ((load64(input, 0) >> 40) & ((1u64 << 5) - 1)) as u32;
    output[9] = ((load64(input, 0) >> 45) & ((1u64 << 5) - 1)) as u32;
    output[10] = ((load64(input, 0) >> 50) & ((1u64 << 5) - 1)) as u32;
    output[11] = ((load64(input, 0) >> 55) & ((1u64 << 5) - 1)) as u32;
    output[12] = (((load64(input, 0) >> 60) | (load64(input, 8) << 4)) & ((1u64 << 5) - 1)) as u32;
    output[13] = ((load64(input, 8) >> 1) & ((1u64 << 5) - 1)) as u32;
    output[14] = ((load64(input, 8) >> 6) & ((1u64 << 5) - 1)) as u32;
    output[15] = ((load64(input, 8) >> 11) & ((1u64 << 5) - 1)) as u32;
    output[16] = ((load64(input, 8) >> 16) & ((1u64 << 5) - 1)) as u32;
    output[17] = ((load64(input, 8) >> 21) & ((1u64 << 5) - 1)) as u32;
    output[18] = ((load64(input, 8) >> 26) & ((1u64 << 5) - 1)) as u32;
    output[19] = ((load64(input, 8) >> 31) & ((1u64 << 5) - 1)) as u32;
    output[20] = ((load64(input, 8) >> 36) & ((1u64 << 5) - 1)) as u32;
    output[21] = ((load64(input, 8) >> 41) & ((1u64 << 5) - 1)) as u32;
    output[22] = ((load64(input, 8) >> 46) & ((1u64 << 5) - 1)) as u32;
    output[23] = ((load64(input, 8) >> 51) & ((1u64 << 5) - 1)) as u32;
    output[24] = ((load64(input, 8) >> 56) & ((1u64 << 5) - 1)) as u32;
    output[25] = (((load64(input, 8) >> 61) | (load32(input, 16) << 3)) & ((1u64 << 5) - 1)) as u32;
    output[26] = ((load32(input, 16) >> 2) & ((1u64 << 5) - 1)) as u32;
    output[27] = ((load32(input, 16) >> 7) & ((1u64 << 5) - 1)) as u32;
    output[28] = ((load32(input, 16) >> 12) & ((1u64 << 5) - 1)) as u32;
    output[29] = ((load32(input, 16) >> 17) & ((1u64 << 5) - 1)) as u32;
    output[30] = ((load32(input, 16) >> 22) & ((1u64 << 5) - 1)) as u32;
    output[31] = ((load32(input, 16) >> 27) & ((1u64 << 5) - 1)) as u32;
}

#[inline(always)]
unsafe fn pack_b6(input: &[u32], output: &mut [u8]) {
    let input = &input[..32];
    let output = &mut output[..24];
    store64(
        output,
        0,
        input[0] as u64
            | (input[1] as u64) << 6
            | (input[2] as u64) << 12
            | (input[3] as u64) << 18
            | (input[4] as u64) << 24
            | (input[5] as u64) << 30
            | (input[6] as u64) << 36
            | (input[7] as u64) << 42
            | (input[8] as u64) << 48
            | (input[9] as u64) << 54
            | (input[10] as u64) << 60,
    );
    store64(
        output,
        8,
        (input[10] as u64) >> 4
            | (input[11] as u64) << 2
            | (input[12] as u64) << 8
            | (input[13] as u64) << 14
            | (input[14] as u64) << 20
            | (input[15] as u64) << 26
            | (input[16] as u64) << 32
            | (input[17] as u64) << 38
            | (input[18] as u64) << 44
            | (input[19] as u64) << 50
            | (input[20] as u64) << 56
            | (input[21] as u64) << 62,
    );
    store64(
        output,
        16,
        (input[21] as u64) >> 2
            | (input[22] as u64) << 4
            | (input[23] as u64) << 10
            | (input[24] as u64) << 16
            | (input[25] as u64) << 22
            | (input[26] as u64) << 28
            | (input[27] as u64) << 34
            | (input[28] as u64) << 40
            | (input[29] as u64) << 46
            | (input[30] as u64) << 52
            | (input[31] as u64) << 58,
    );
}

#[inline(always)]
unsafe fn unpack_b6(input: &[u8], output: &mut [u32]) {
    let input = &input[..24];
    let output = &mut output[..32];
    output[0] = (load64(input, 0) & ((1u64 << 6) - 1)) as u32;
    output[1] = ((load64(input, 0) >> 6) & ((1u64 << 6) - 1)) as u32;
    output[2] = ((load64(input, 0) >> 12) & ((1u64 << 6) - 1)) as u32;
    output[3] = ((load64(input, 0) >> 18) & ((1u64 << 6) - 1)) as u32;
    output[4] = ((load64(input, 0) >> 24) & ((1u64 << 6) - 1)) as u32;
    output[5] = ((load64(input, 0) >> 30) & ((1u64 << 6) - 1)) as u32;
    output[6] = ((load64(input, 0) >> 36) & ((1u64 << 6) - 1)) as u32;
    output[7] = ((load64(input, 0) >> 42) & ((1u64 << 6) - 1)) as u32;
    output[8] = ((load64(input, 0) >> 48) & ((1u64 << 6) - 1)) as u32;
    output[9] = ((load64(input, 0) >> 54) & ((1u64 << 6) - 1)) as u32;
    output[10] = (((load64(input, 0) >> 60) | (load64(input, 8) << 4)) & ((1u64 << 6) - 1)) as u32;
    output[11] = ((load64(input, 8) >> 2) & ((1u64 << 6) - 1)) as u32;
    output[12] = ((load64(input, 8) >> 8) & ((1u64 << 6) - 1)) as u32;
    output[13] = ((load64(input, 8) >> 14) & ((1u64 << 6) - 1)) as u32;
    output[14] = ((load64(input, 8) >> 20) & ((1u64 << 6) - 1)) as u32;
    output[15] = ((load64(input, 8) >> 26) & ((1u64 << 6) - 1)) as u32;
    output[16] = ((load64(input, 8) >> 32) & ((1u64 << 6) - 1)) as u32;
    output[17] = ((load64(input, 8) >> 38) & ((1u64 << 6) - 1)) as u32;
    output[18] = ((load64(input, 8) >> 44) & ((1u64 << 6) - 1)) as u32;
    output[19] = ((load64(input, 8) >> 50) & ((1u64 << 6) - 1)) as u32;
    output[20] = ((load64(input, 8) >> 56) & ((1u64 << 6) - 1)) as u32;
    output[21] = (((load64(input, 8) >> 62) | (load64(input, 16) << 2)) & ((1u64 << 6) - 1)) as u32;
    output[22] = ((load64(input, 16) >> 4) & ((1u64 << 6) - 1)) as u32;
    output[23] = ((load64(input, 16) >> 10) & ((1u64 << 6) - 1)) as u32;
    output[24] = ((load64(input, 16) >> 16) & ((1u64 << 6) - 1)) as u32;
    output[25] = ((load64(input, 16) >> 22) & ((1u64 << 6) - 1)) as u32;
    output[26] = ((load64(input, 16) >> 28) & ((1u64 << 6) - 1)) as u32;
    output[27] = ((load64(input, 16) >> 34) & ((1u64 << 6) - 1)) as u32;
    output[28] = ((load64(input, 16) >> 40) & ((1u64 << 6) - 1)) as u32;
    output[29] = ((load64(input, 16) >> 46) & ((1u64 << 6) - 1)) as u32;
    output[30] = ((load64(input, 16) >> 52) & ((1u64 << 6) - 1)) as u32;
    output[31] = ((load64(input, 16) >> 58) & ((1u64 << 6) - 1)) as u32;
}

#[inline(always)]
unsafe fn pack_b7(input: &[u32], output: &mut [u8]) {
    let input = &input[..32];
    let output = &mut output[..28];
    store64(
        output,
        0,
        input[0] as u64
            | (input[1] as u64) << 7
            | (input[2] as u64) << 14
            | (input[3] as u64) << 21
            | (input[4] as u64) << 28
            | (input[5] as u64) << 35
            | (input[6] as u64) << 42
            | (input[7] as u64) << 49
            | (input[8] as u64) << 56
            | (input[9] as u64) << 63,
    );
    store64(
        output,
        8,
        (input[9] as u64) >> 1
            | (input[10] as u64) << 6
            | (input[11] as u64) << 13
            | (input[12] as u64) << 20
            | (input[13] as u64) << 27
            | (input[14] as u64) << 34
            | (input[15] as u64) << 41
            | (input[16] as u64) << 48
            | (input[17] as u64) << 55
            | (input[18] as u64) << 62,
    );
    store64(
        output,
        16,
        (input[18] as u64) >> 2
            | (input[19] as u64) << 5
            | (input[20] as u64) << 12
            | (input[21] as u64) << 19
            | (input[22] as u64) << 26
            | (input[23] as u64) << 33
            | (input[24] as u64) << 40
            | (input[25] as u64) << 47
            | (input[26] as u64) << 54
            | (input[27] as u64) << 61,
    );
    store32(
        output,
        24,
        ((input[27] as u64) >> 3
            | (input[28] as u64) << 4
            | (input[29] as u64) << 11
            | (input[30] as u64) << 18
            | (input[31] as u64) << 25) as u32,
    );
}

#[inline(always)]
unsafe fn unpack_b7(input: &[u8], output: &mut [u32]) {
    let input = &input[..28];
    let output = &mut output[..32];
    output[0] = (load64(input, 0) & ((1u64 << 7) - 1)) as u32;
    output[1] = ((load64(input, 0) >> 7) & ((1u64 << 7) - 1)) as u32;
    output[2] = ((load64(input, 0) >> 14) & ((1u64 << 7) - 1)) as u32;
    output[3] = ((load64(input, 0) >> 21) & ((1u64 << 7) - 1)) as u32;
    output[4] = ((load64(input, 0) >> 28) & ((1u64 << 7) - 1)) as u32;
    output[5] = ((load64(input, 0) >> 35) & ((1u64 << 7) - 1)) as u32;
    output[6] = ((load64(input, 0) >> 42) & ((1u64 << 7) - 1)) as u32;
    output[7] = ((load64(input, 0) >> 49) & ((1u64 << 7) - 1)) as u32;
    output[8] = ((load64(input, 0) >> 56) & ((1u64 << 7) - 1)) as u32;
    output[9] = (((load64(input, 0) >> 63) | (load64(input, 8) << 1)) & ((1u64 << 7) - 1)) as u32;
    output[10] = ((load64(input, 8) >> 6) & ((1u64 << 7) - 1)) as u32;
    output[11] = ((load64(input, 8) >> 13) & ((1u64 << 7) - 1)) as u32;
    output[12] = ((load64(input, 8) >> 20) & ((1u64 << 7) - 1)) as u32;
    output[13] = ((load64(input, 8) >> 27) & ((1u64 << 7) - 1)) as u32;
    output[14] = ((load64(input, 8) >> 34) & ((1u64 << 7) - 1)) as u32;
    output[15] = ((load64(input, 8) >> 41) & ((1u64 << 7) - 1)) as u32;
    output[16] = ((load64(input, 8) >> 48) & ((1u64 << 7) - 1)) as u32;
    output[17] = ((load64(input, 8) >> 55) & ((1u64 << 7) - 1)) as u32;
    output[18] = (((load64(input, 8) >> 62) | (load64(input, 16) << 2)) & ((1u64 << 7) - 1)) as u32;
    output[19] = ((load64(input, 16) >> 5) & ((1u64 << 7) - 1)) as u32;
    output[20] = ((load64(input, 16) >> 12) & ((1u64 << 7) - 1)) as u32;
    output[21] = ((load64(input, 16) >> 19) & ((1u64 << 7) - 1)) as u32;
    output[22] = ((load64(input, 16) >> 26) & ((1u64 << 7) - 1)) as u32;
    output[23] = ((load64(input, 16) >> 33) & ((1u64 << 7) - 1)) as u32;
    output[24] = ((load64(input, 16) >> 40) & ((1u64 << 7) - 1)) as u32;
    output[25] = ((load64(input, 16) >> 47) & ((1u64 << 7) - 1)) as u32;
    output[26] = ((load64(input, 16) >> 54) & ((1u64 << 7) - 1)) as u32;
    output[27] =
        (((load64(input, 16) >> 61) | (load32(input, 24) << 3)) & ((1u64 << 7) - 1)) as u32;
    output[28] = ((load32(input, 24) >> 4) & ((1u64 << 7) - 1)) as u32;
    output[29] = ((load32(input, 24) >> 11) & ((1u64 << 7) - 1)) as u32;
    output[30] = ((load32(input, 24) >> 18) & ((1u64 << 7) - 1)) as u32;
    output[31] = ((load32(input, 24) >> 25) & ((1u64 << 7) - 1)) as u32;
}

#[inline(always)]
unsafe fn pack_b8(input: &[u32], output: &mut [u8]) {
    let input = &input[..32];
    let output = &mut output[..32];
    store64(
        output,
        0,
        input[0] as u64
            | (input[1] as u64) << 8
            | (input[2] as u64) << 16
            | (input[3] as u64) << 24
            | (input[4] as u64) << 32
            | (input[5] as u64) << 40
            | (input[6] as u64) << 48
            | (input[7] as u64) << 56,
    );
    store64(
        output,
        8,
        input[8] as u64
            | (input[9] as u64) << 8
            | (input[10] as u64) << 16
            | (input[11] as u64) << 24
            | (input[12] as u64) << 32
            | (input[13] as u64) << 40
            | (input[14] as u64) << 48
            | (input[15] as u64) << 56,
    );
    store64(
        output,
        16,
        input[16] as u64
            | (input[17] as u64) << 8
            | (input[18] as u64) << 16
            | (input[19] as u64) << 24
            | (input[20] as u64) << 32
            | (input[21] as u64) << 40
            | (input[22] as u64) << 48
            | (input[23] as u64) << 56,
    );
    store64(
        output,
        24,
        input[24] as u64
            | (input[25] as u64) << 8
            | (input[26] as u64) << 16
            | (input[27] as u64) << 24
            | (input[28] as u64) << 32
            | (input[29] as u64) << 40
            | (input[30] as u64) << 48
            | (input[31] as u64) << 56,
    );
}

#[inline(always)]
unsafe fn unpack_b8(input: &[u8], output: &mut [u32]) {
    let input = &input[..32];
    let output = &mut output[..32];
    output[0] = (load64(input, 0) & ((1u64 << 8) - 1)) as u32;
    output[1] = ((load64(input, 0) >> 8) & ((1u64 << 8) - 1)) as u32;
    output[2] = ((load64(input, 0) >> 16) & ((1u64 << 8) - 1)) as u32;
    output[3] = ((load64(input, 0) >> 24) & ((1u64 << 8) - 1)) as u32;
    output[4] = ((load64(input, 0) >> 32) & ((1u64 << 8) - 1)) as u32;
    output[5] = ((load64(input, 0) >> 40) & ((1u64 << 8) - 1)) as u32;
    output[6] = ((load64(input, 0) >> 48) & ((1u64 << 8) - 1)) as u32;
    output[7] = ((load64(input, 0) >> 56) & ((1u64 << 8) - 1)) as u32;
    output[8] = (load64(input, 8) & ((1u64 << 8) - 1)) as u32;
    output[9] = ((load64(input, 8) >> 8) & ((1u64 << 8) - 1)) as u32;
    output[10] = ((load64(input, 8) >> 16) & ((1u64 << 8) - 1)) as u32;
    output[11] = ((load64(input, 8) >> 24) & ((1u64 << 8) - 1)) as u32;
    output[12] = ((load64(input, 8) >> 32) & ((1u64 << 8) - 1)) as u32;
    output[13] = ((load64(input, 8) >> 40) & ((1u64 << 8) - 1)) as u32;
    output[14] = ((load64(input, 8) >> 48) & ((1u64 << 8) - 1)) as u32;
    output[15] = ((load64(input, 8) >> 56) & ((1u64 << 8) - 1)) as u32;
    output[16] = (load64(input, 16) & ((1u64 << 8) - 1)) as u32;
    output[17] = ((load64(input, 16) >> 8) & ((1u64 << 8) - 1)) as u32;
    output[18] = ((load64(input, 16) >> 16) & ((1u64 << 8) - 1)) as u32;
    output[19] = ((load64(input, 16) >> 24) & ((1u64 << 8) - 1)) as u32;
    output[20] = ((load64(input, 16) >> 32) & ((1u64 << 8) - 1)) as u32;
    output[21] = ((load64(input, 16) >> 40) & ((1u64 << 8) - 1)) as u32;
    output[22] = ((load64(input, 16) >> 48) & ((1u64 << 8) - 1)) as u32;
    output[23] = ((load64(input, 16) >> 56) & ((1u64 << 8) - 1)) as u32;
    output[24] = (load64(input, 24) & ((1u64 << 8) - 1)) as u32;
    output[25] = ((load64(input, 24) >> 8) & ((1u64 << 8) - 1)) as u32;
    output[26] = ((load64(input, 24) >> 16) & ((1u64 << 8) - 1)) as u32;
    output[27] = ((load64(input, 24) >> 24) & ((1u64 << 8) - 1)) as u32;
    output[28] = ((load64(input, 24) >> 32) & ((1u64 << 8) - 1)) as u32;
    output[29] = ((load64(input, 24) >> 40) & ((1u64 << 8) - 1)) as u32;
    output[30] = ((load64(input, 24) >> 48) & ((1u64 << 8) - 1)) as u32;
    output[31] = ((load64(input, 24) >> 56) & ((1u64 << 8) - 1)) as u32;
}

#[inline(always)]
unsafe fn pack_b9(input: &[u32], output: &mut [u8]) {
    let input = &input[..32];
    let output = &mut output[..36];
    store64(
        output,
        0,
        input[0] as u64
            | (input[1] as u64) << 9
            | (input[2] as u64) << 18
            | (input[3] as u64) << 27
            | (input[4] as u64) << 36
            | (input[5] as u64) << 45
            | (input[6] as u64) << 54
            | (input[7] as u64) << 63,
    );
    store64(
        output,
        8,
        (input[7] as u64) >> 1
            | (input[8] as u64) << 8
            | (input[9] as u64) << 17
            | (input[10] as u64) << 26
            | (input[11] as u64) << 35
            | (input[12] as u64) << 44
            | (input[13] as u64) << 53
            | (input[14] as u64) << 62,
    );
    store64(
        output,
        16,
        (input[14] as u64) >> 2
            | (input[15] as u64) << 7
            | (input[16] as u64) << 16
            | (input[17] as u64) << 25
            | (input[18] as u64) << 34
            | (input[19] as u64) << 43
            | (input[20] as u64) << 52
            | (input[21] as u64) << 61,
    );
    store64(
        output,
        24,
        (input[21] as u64) >> 3
            | (input[22] as u64) << 6
            | (input[23] as u64) << 15
            | (input[24] as u64) << 24
            | (input[25] as u64) << 33
            | (input[26] as u64) << 42
            | (input[27] as u64) << 51
            | (input[28] as u64) << 60,
    );
    store32(
        output,
        32,
        ((input[28] as u64) >> 4
            | (input[29] as u64) << 5
            | (input[30] as u64) << 14
            | (input[31] as u64) << 23) as u32,
    );
}

#[inline(always)]
unsafe fn unpack_b9(input: &[u8], output: &mut [u32]) {
    let input = &input[..36];
    let output = &mut output[..32];
    output[0] = (load64(input, 0) & ((1u64 << 9) - 1)) as u32;
    output[1] = ((load64(input, 0) >> 9) & ((1u64 << 9) - 1)) as u32;
    output[2] = ((load64(input, 0) >> 18) & ((1u64 << 9) - 1)) as u32;
    output[3] = ((load64(input, 0) >> 27) & ((1u64 << 9) - 1)) as u32;
    output[4] = ((load64(input, 0) >> 36) & ((1u64 << 9) - 1)) as u32;
    output[5] = ((load64(input, 0) >> 45) & ((1u64 << 9) - 1)) as u32;
    output[6] = ((load64(input, 0) >> 54) & ((1u64 << 9) - 1)) as u32;
    output[7] = (((load64(input, 0) >> 63) | (load64(input, 8) << 1)) & ((1u64 << 9) - 1)) as u32;
    output[8] = ((load64(input, 8) >> 8) & ((1u64 << 9) - 1)) as u32;
    output[9] = ((load64(input, 8) >> 17) & ((1u64 << 9) - 1)) as u32;
    output[10] = ((load64(input, 8) >> 26) & ((1u64 << 9) - 1)) as u32;
    output[11] = ((load64(input, 8) >> 35) & ((1u64 << 9) - 1)) as u32;
    output[12] = ((load64(input, 8) >> 44) & ((1u64 << 9) - 1)) as u32;
    output[13] = ((load64(input, 8) >> 53) & ((1u64 << 9) - 1)) as u32;
    output[14] = (((load64(input, 8) >> 62) | (load64(input, 16) << 2)) & ((1u64 << 9) - 1)) as u32;
    output[15] = ((load64(input, 16) >> 7) & ((1u64 << 9) - 1)) as u32;
    output[16] = ((load64(input, 16) >> 16) & ((1u64 << 9) - 1)) as u32;
    output[17] = ((load64(input, 16) >> 25) & ((1u64 << 9) - 1)) as u32;
    output[18] = ((load64(input, 16) >> 34) & ((1u64 << 9) - 1)) as u32;
    output[19] = ((load64(input, 16) >> 43) & ((1u64 << 9) - 1)) as u32;
    output[20] = ((load64(input, 16) >> 52) & ((1u64 << 9) - 1)) as u32;
    output[21] =
        (((load64(input, 16) >> 61) | (load64(input, 24) << 3)) & ((1u64 << 9) - 1)) as u32;
    output[22] = ((load64(input, 24) >> 6) & ((1u64 << 9) - 1)) as u32;
    output[23] = ((load64(input, 24) >> 15) & ((1u64 << 9) - 1)) as u32;
    output[24] = ((load64(input, 24) >> 24) & ((1u64 << 9) - 1)) as u32;
    output[25] = ((load64(input, 24) >> 33) & ((1u64 << 9) - 1)) as u32;
    output[26] = ((load64(input, 24) >> 42) & ((1u64 << 9) - 1)) as u32;
    output[27] = ((load64(input, 24) >> 51) & ((1u64 << 9) - 1)) as u32;
    output[28] =
        (((load64(input, 24) >> 60) | (load32(input, 32) << 4)) & ((1u64 << 9) - 1)) as u32;
    output[29] = ((load32(input, 32) >> 5) & ((1u64 << 9) - 1)) as u32;
    output[30] = ((load32(input, 32) >> 14) & ((1u64 << 9) - 1)) as u32;
    output[31] = ((load32(input, 32) >> 23) & ((1u64 << 9) - 1)) as u32;
}

#[inline(always)]
unsafe fn pack_b10(input: &[u32], output: &mut [u8]) {
    let input = &input[..32];
    let output = &mut output[..40];
    store64(
        output,
        0,
        input[0] as u64
            | (input[1] as u64) << 10
            | (input[2] as u64) << 20
            | (input[3] as u64) << 30
            | (input[4] as u64) << 40
            | (input[5] as u64) << 50
            | (input[6] as u64) << 60,
    );
    store64(
        output,
        8,
        (input[6] as u64) >> 4
            | (input[7] as u64) << 6
            | (input[8] as u64) << 16
            | (input[9] as u64) << 26
            | (input[10] as u64) << 36
            | (input[11] as u64) << 46
            | (input[12] as u64) << 56,
    );
    store64(
        output,
        16,
        (input[12] as u64) >> 8
            | (input[13] as u64) << 2
            | (input[14] as u64) << 12
            | (input[15] as u64) << 22
            | (input[16] as u64) << 32
            | (input[17] as u64) << 42
            | (input[18] as u64) << 52
            | (input[19] as u64) << 62,
    );
    store64(
        output,
        24,
        (input[19] as u64) >> 2
            | (input[20] as u64) << 8
            | (input[21] as u64) << 18
            | (input[22] as u64) << 28
            | (input[23] as u64) << 38
            | (input[24] as u64) << 48
            | (input[25] as u64) << 58,
    );
    store64(
        output,
        32,
        (input[25] as u64) >> 6
            | (input[26] as u64) << 4
            | (input[27] as u64) << 14
            | (input[28] as u64) << 24
            | (input[29] as u64) << 34
            | (input[30] as u64) << 44
            | (input[31] as u64) << 54,
    );
}

#[inline(always)]
unsafe fn unpack_b10(input: &[u8], output: &mut [u32]) {
    let input = &input[..40];
    let output = &mut output[..32];
    output[0] = (load64(input, 0) & ((1u64 << 10) - 1)) as u32;
    output[1] = ((load64(input, 0) >> 10) & ((1u64 << 10) - 1)) as u32;
    output[2] = ((load64(input, 0) >> 20) & ((1u64 << 10) - 1)) as u32;
    output[3] = ((load64(input, 0) >> 30) & ((1u64 << 10) - 1)) as u32;
    output[4] = ((load64(input, 0) >> 40) & ((1u64 << 10) - 1)) as u32;
    output[5] = ((load64(input, 0) >> 50) & ((1u64 << 10) - 1)) as u32;
    output[6] = (((load64(input, 0) >> 60) | (load64(input, 8) << 4)) & ((1u64 << 10) - 1)) as u32;
    output[7] = ((load64(input, 8) >> 6) & ((1u64 << 10) - 1)) as u32;
    output[8] = ((load64(input, 8) >> 16) & ((1u64 << 10) - 1)) as u32;
    output[9] = ((load64(input, 8) >> 26) & ((1u64 << 10) - 1)) as u32;
    output[10] = ((load64(input, 8) >> 36) & ((1u64 << 10) - 1)) as u32;
    output[11] = ((load64(input, 8) >> 46) & ((1u64 << 10) - 1)) as u32;
    output[12] =
        (((load64(input, 8) >> 56) | (load64(input, 16) << 8)) & ((1u64 << 10) - 1)) as u32;
    output[13] = ((load64(input, 16) >> 2) & ((1u64 << 10) - 1)) as u32;
    output[14] = ((load64(input, 16) >> 12) & ((1u64 << 10) - 1)) as u32;
    output[15] = ((load64(input, 16) >> 22) & ((1u64 << 10) - 1)) as u32;
    output[16] = ((load64(input, 16) >> 32) & ((1u64 << 10) - 1)) as u32;
    output[17] = ((load64(input, 16) >> 42) & ((1u64 << 10) - 1)) as u32;
    output[18] = ((load64(input, 16) >> 52) & ((1u64 << 10) - 1)) as u32;
    output[19] =
        (((load64(input, 16) >> 62) | (load64(input, 24) << 2)) & ((1u64 << 10) - 1)) as u32;
    output[20] = ((load64(input, 24) >> 8) & ((1u64 << 10) - 1)) as u32;
    output[21] = ((load64(input, 24) >> 18) & ((1u64 << 10) - 1)) as u32;
    output[22] = ((load64(input, 24) >> 28) & ((1u64 << 10) - 1)) as u32;
    output[23] = ((load64(input, 24) >> 38) & ((1u64 << 10) - 1)) as u32;
    output[24] = ((load64(input, 24) >> 48) & ((1u64 << 10) - 1)) as u32;
    output[25] =
        (((load64(input, 24) >> 58) | (load64(input, 32) << 6)) & ((1u64 << 10) - 1)) as u32;
    output[26] = ((load64(input, 32) >> 4) & ((1u64 << 10) - 1)) as u32;
    output[27] = ((load64(input, 32) >> 14) & ((1u64 << 10) - 1)) as u32;
    output[28] = ((load64(input, 32) >> 24) & ((1u64 << 10) - 1)) as u32;
    output[29] = ((load64(input, 32) >> 34) & ((1u64 << 10) - 1)) as u32;
    output[30] = ((load64(input, 32) >> 44) & ((1u64 << 10) - 1)) as u32;
    output[31] = ((load64(input, 32) >> 54) & ((1u64 << 10) - 1)) as u32;
}

#[inline(always)]
unsafe fn pack_b11(input: &[u32], output: &mut [u8]) {
    let input = &input[..32];
    let output = &mut output[..44];
    store64(
        output,
        0,
        input[0] as u64
            | (input[1] as u64) << 11
            | (input[2] as u64) << 22
            | (input[3] as u64) << 33
            | (input[4] as u64) << 44
            | (input[5] as u64) << 55,
    );
    store64(
        output,
        8,
        (input[5] as u64) >> 9
            | (input[6] as u64) << 2
            | (input[7] as u64) << 13
            | (input[8] as u64) << 24
            | (input[9] as u64) << 35
            | (input[10] as u64) << 46
            | (input[11] as u64) << 57,
    );
    store64(
        output,
        16,
        (input[11] as u64) >> 7
            | (input[12] as u64) << 4
            | (input[13] as u64) << 15
            | (input[14] as u64) << 26
            | (input[15] as u64) << 37
            | (input[16] as u64) << 48
            | (input[17] as u64) << 59,
    );
    store64(
        output,
        24,
        (input[17] as u64) >> 5
            | (input[18] as u64) << 6
            | (input[19] as u64) << 17
            | (input[20] as u64) << 28
            | (input[21] as u64) << 39
            | (input[22] as u64) << 50
            | (input[23] as u64) << 61,
    );
    store64(
        output,
        32,
        (input[23] as u64) >> 3
            | (input[24] as u64) << 8
            | (input[25] as u64) << 19
            | (input[26] as u64) << 30
            | (input[27] as u64) << 41
            | (input[28] as u64) << 52
            | (input[29] as u64) << 63,
    );
    store32(
        output,
        40,
        ((input[29] as u64) >> 1 | (input[30] as u64) << 10 | (input[31] as u64) << 21) as u32,
    );
}

#[inline(always)]
unsafe fn unpack_b11(input: &[u8], output: &mut [u32]) {
    let input = &input[..44];
    let output = &mut output[..32];
    output[0] = (load64(input, 0) & ((1u64 << 11) - 1)) as u32;
    output[1] = ((load64(input, 0) >> 11) & ((1u64 << 11) - 1)) as u32;
    output[2] = ((load64(input, 0) >> 22) & ((1u64 << 11) - 1)) as u32;
    output[3] = ((load64(input, 0) >> 33) & ((1u64 << 11) - 1)) as u32;
    output[4] = ((load64(input, 0) >> 44) & ((1u64 << 11) - 1)) as u32;
    output[5] = (((load64(input, 0) >> 55) | (load64(input, 8) << 9)) & ((1u64 << 11) - 1)) as u32;
    output[6] = ((load64(input, 8) >> 2) & ((1u64 << 11) - 1)) as u32;
    output[7] = ((load64(input, 8) >> 13) & ((1u64 << 11) - 1)) as u32;
    output[8] = ((load64(input, 8) >> 24) & ((1u64 << 11) - 1)) as u32;
    output[9] = ((load64(input, 8) >> 35) & ((1u64 << 11) - 1)) as u32;
    output[10] = ((load64(input, 8) >> 46) & ((1u64 << 11) - 1)) as u32;
    output[11] =
        (((load64(input, 8) >> 57) | (load64(input, 16) << 7)) & ((1u64 << 11) - 1)) as u32;
    output[12] = ((load64(input, 16) >> 4) & ((1u64 << 11) - 1)) as u32;
    output[13] = ((load64(input, 16) >> 15) & ((1u64 << 11) - 1)) as u32;
    output[14] = ((load64(input, 16) >> 26) & ((1u64 << 11) - 1)) as u32;
    output[15] = ((load64(input, 16) >> 37) & ((1u64 << 11) - 1)) as u32;
    output[16] = ((load64(input, 16) >> 48) & ((1u64 << 11) - 1)) as u32;
    output[17] =
        (((load64(input, 16) >> 59) | (load64(input, 24) << 5)) & ((1u64 << 11) - 1)) as u32;
    output[18] = ((load64(input, 24) >> 6) & ((1u64 << 11) - 1)) as u32;
    output[19] = ((load64(input, 24) >> 17) & ((1u64 << 11) - 1)) as u32;
    output[20] = ((load64(input, 24) >> 28) & ((1u64 << 11) - 1)) as u32;
    output[21] = ((load64(input, 24) >> 39) & ((1u64 << 11) - 1)) as u32;
    output[22] = ((load64(input, 24) >> 50) & ((1u64 << 11) - 1)) as u32;
    output[23] =
        (((load64(input, 24) >> 61) | (load64(input, 32) << 3)) & ((1u64 << 11) - 1)) as u32;
    output[24] = ((load64(input, 32) >> 8) & ((1u64 << 11) - 1)) as u32;
    output[25] = ((load64(input, 32) >> 19) & ((1u64 << 11) - 1)) as u32;
    output[26] = ((load64(input, 32) >> 30) & ((1u64 << 11) - 1)) as u32;
    output[27] = ((load64(input, 32) >> 41) & ((1u64 << 11) - 1)) as u32;
    output[28] = ((load64(input, 32) >> 52) & ((1u64 << 11) - 1)) as u32;
    output[29] =
        (((load64(input, 32) >> 63) | (load32(input, 40) << 1)) & ((1u64 << 11) - 1)) as u32;
    output[30] = ((load32(input, 40) >> 10) & ((1u64 << 11) - 1)) as u32;
    output[31] = ((load32(input, 40) >> 21) & ((1u64 << 11) - 1)) as u32;
}

#[inline(always)]
unsafe fn pack_b12(input: &[u32], output: &mut [u8]) {
    let input = &input[..32];
    let output = &mut output[..48];
    store64(
        output,
        0,
        input[0] as u64
            | (input[1] as u64) << 12
            | (input[2] as u64) << 24
            | (input[3] as u64) << 36
            | (input[4] as u64) << 48
            | (input[5] as u64) << 60,
    );
    store64(
        output,
        8,
        (input[5] as u64) >> 4
            | (input[6] as u64) << 8
            | (input[7] as u64) << 20
            | (input[8] as u64) << 32
            | (input[9] as u64) << 44
            | (input[10] as u64) << 56,
    );
    store64(
        output,
        16,
        (input[10] as u64) >> 8
            | (input[11] as u64) << 4
            | (input[12] as u64) << 16
            | (input[13] as u64) << 28
            | (input[14] as u64) << 40
            | (input[15] as u64) << 52,
    );
    store64(
        output,
        24,
        input[16] as u64
            | (input[17] as u64) << 12
            | (input[18] as u64) << 24
            | (input[19] as u64) << 36
            | (input[20] as u64) << 48
            | (input[21] as u64) << 60,
    );
    store64(
        output,
        32,
        (input[21] as u64) >> 4
            | (input[22] as u64) << 8
            | (input[23] as u64) << 20
            | (input[24] as u64) << 32
            | (input[25] as u64) << 44
            | (input[26] as u64) << 56,
    );
    store64(
        output,
        40,
        (input[26] as u64) >> 8
            | (input[27] as u64) << 4
            | (input[28] as u64) << 16
            | (input[29] as u64) << 28
            | (input[30] as u64) << 40
            | (input[31] as u64) << 52,
    );
}

#[inline(always)]
unsafe fn unpack_b12(input: &[u8], output: &mut [u32]) {
    let input = &input[..48];
    let output = &mut output[..32];
    output[0] = (load64(input, 0) & ((1u64 << 12) - 1)) as u32;
    output[1] = ((load64(input, 0) >> 12) & ((1u64 << 12) - 1)) as u32;
    output[2] = ((load64(input, 0) >> 24) & ((1u64 << 12) - 1)) as u32;
    output[3] = ((load64(input, 0) >> 36) & ((1u64 << 12) - 1)) as u32;
    output[4] = ((load64(input, 0) >> 48) & ((1u64 << 12) - 1)) as u32;
    output[5] = (((load64(input, 0) >> 60) | (load64(input, 8) << 4)) & ((1u64 << 12) - 1)) as u32;
    output[6] = ((load64(input, 8) >> 8) & ((1u64 << 12) - 1)) as u32;
    output[7] = ((load64(input, 8) >> 20) & ((1u64 << 12) - 1)) as u32;
    output[8] = ((load64(input, 8) >> 32) & ((1u64 << 12) - 1)) as u32;
    output[9] = ((load64(input, 8) >> 44) & ((1u64 << 12) - 1)) as u32;
    output[10] =
        (((load64(input, 8) >> 56) | (load64(input, 16) << 8)) & ((1u64 << 12) - 1)) as u32;
    output[11] = ((load64(input, 16) >> 4) & ((1u64 << 12) - 1)) as u32;
    output[12] = ((load64(input, 16) >> 16) & ((1u64 << 12) - 1)) as u32;
    output[13] = ((load64(input, 16) >> 28) & ((1u64 << 12) - 1)) as u32;
    output[14] = ((load64(input, 16) >> 40) & ((1u64 << 12) - 1)) as u32;
    output[15] = ((load64(input, 16) >> 52) & ((1u64 << 12) - 1)) as u32;
    output[16] = (load64(input, 24) & ((1u64 << 12) - 1)) as u32;
    output[17] = ((load64(input, 24) >> 12) & ((1u64 << 12) - 1)) as u32;
    output[18] = ((load64(input, 24) >> 24) & ((1u64 << 12) - 1)) as u32;
    output[19] = ((load64(input, 24) >> 36) & ((1u64 << 12) - 1)) as u32;
    output[20] = ((load64(input, 24) >> 48) & ((1u64 << 12) - 1)) as u32;
    output[21] =
        (((load64(input, 24) >> 60) | (load64(input, 32) << 4)) & ((1u64 << 12) - 1)) as u32;
    output[22] = ((load64(input, 32) >> 8) & ((1u64 << 12) - 1)) as u32;
    output[23] = ((load64(input, 32) >> 20) & ((1u64 << 12) - 1)) as u32;
    output[24] = ((load64(input, 32) >> 32) & ((1u64 << 12) - 1)) as u32;
    output[25] = ((load64(input, 32) >> 44) & ((1u64 << 12) - 1)) as u32;
    output[26] =
        (((load64(input, 32) >> 56) | (load64(input, 40) << 8)) & ((1u64 << 12) - 1)) as u32;
    output[27] = ((load64(input, 40) >> 4) & ((1u64 << 12) - 1)) as u32;
    output[28] = ((load64(input, 40) >> 16) & ((1u64 << 12) - 1)) as u32;
    output[29] = ((load64(input, 40) >> 28) & ((1u64 << 12) - 1)) as u32;
    output[30] = ((load64(input, 40) >> 40) & ((1u64 << 12) - 1)) as u32;
    output[31] = ((load64(input, 40) >> 52) & ((1u64 << 12) - 1)) as u32;
}

#[inline(always)]
unsafe fn pack_b13(input: &[u32], output: &mut [u8]) {
    let input = &input[..32];
    let output = &mut output[..52];
    store64(
        output,
        0,
        input[0] as u64
            | (input[1] as u64) << 13
            | (input[2] as u64) << 26
            | (input[3] as u64) << 39
            | (input[4] as u64) << 52,
    );
    store64(
        output,
        8,
        (input[4] as u64) >> 12
            | (input[5] as u64) << 1
            | (input[6] as u64) << 14
            | (input[7] as u64) << 27
            | (input[8] as u64) << 40
            | (input[9] as u64) << 53,
    );
    store64(
        output,
        16,
        (input[9] as u64) >> 11
            | (input[10] as u64) << 2
            | (input[11] as u64) << 15
            | (input[12] as u64) << 28
            | (input[13] as u64) << 41
            | (input[14] as u64) << 54,
    );
    store64(
        output,
        24,
        (input[14] as u64) >> 10
            | (input[15] as u64) << 3
            | (input[16] as u64) << 16
            | (input[17] as u64) << 29
            | (input[18] as u64) << 42
            | (input[19] as u64) << 55,
    );
    store64(
        output,
        32,
        (input[19] as u64) >> 9
            | (input[20] as u64) << 4
            | (input[21] as u64) << 17
            | (input[22] as u64) << 30
            | (input[23] as u64) << 43
            | (input[24] as u64) << 56,
    );
    store64(
        output,
        40,
        (input[24] as u64) >> 8
            | (input[25] as u64) << 5
            | (input[26] as u64) << 18
            | (input[27] as u64) << 31
            | (input[28] as u64) << 44
            | (input[29] as u64) << 57,
    );
    store32(
        output,
        48,
        ((input[29] as u64) >> 7 | (input[30] as u64) << 6 | (input[31] as u64) << 19) as u32,
    );
}

#[inline(always)]
unsafe fn unpack_b13(input: &[u8], output: &mut [u32]) {
    let input = &input[..52];
    let output = &mut output[..32];
    output[0] = (load64(input, 0) & ((1u64 << 13) - 1)) as u32;
    output[1] = ((load64(input, 0) >> 13) & ((1u64 << 13) - 1)) as u32;
    output[2] = ((load64(input, 0) >> 26) & ((1u64 << 13) - 1)) as u32;
    output[3] = ((load64(input, 0) >> 39) & ((1u64 << 13) - 1)) as u32;
    output[4] = (((load64(input, 0) >> 52) | (load64(input, 8) << 12)) & ((1u64 << 13) - 1)) as u32;
    output[5] = ((load64(input, 8) >> 1) & ((1u64 << 13) - 1)) as u32;
    output[6] = ((load64(input, 8) >> 14) & ((1u64 << 13) - 1)) as u32;
    output[7] = ((load64(input, 8) >> 27) & ((1u64 << 13) - 1)) as u32;
    output[8] = ((load64(input, 8) >> 40) & ((1u64 << 13) - 1)) as u32;
    output[9] =
        (((load64(input, 8) >> 53) | (load64(input, 16) << 11)) & ((1u64 << 13) - 1)) as u32;
    output[10] = ((load64(input, 16) >> 2) & ((1u64 << 13) - 1)) as u32;
    output[11] = ((load64(input, 16) >> 15) & ((1u64 << 13) - 1)) as u32;
    output[12] = ((load64(input, 16) >> 28) & ((1u64 << 13) - 1)) as u32;
    output[13] = ((load64(input, 16) >> 41) & ((1u64 << 13) - 1)) as u32;
    output[14] =
        (((load64(input, 16) >> 54) | (load64(input, 24) << 10)) & ((1u64 << 13) - 1)) as u32;
    output[15] = ((load64(input, 24) >> 3) & ((1u64 << 13) - 1)) as u32;
    output[16] = ((load64(input, 24) >> 16) & ((1u64 << 13) - 1)) as u32;
    output[17] = ((load64(input, 24) >> 29) & ((1u64 << 13) - 1)) as u32;
    output[18] = ((load64(input, 24) >> 42) & ((1u64 << 13) - 1)) as u32;
    output[19] =
        (((load64(input, 24) >> 55) | (load64(input, 32) << 9)) & ((1u64 << 13) - 1)) as u32;
    output[20] = ((load64(input, 32) >> 4) & ((1u64 << 13) - 1)) as u32;
    output[21] = ((load64(input, 32) >> 17) & ((1u64 << 13) - 1)) as u32;
    output[22] = ((load64(input, 32) >> 30) & ((1u64 << 13) - 1)) as u32;
    output[23] = ((load64(input, 32) >> 43) & ((1u64 << 13) - 1)) as u32;
    output[24] =
        (((load64(input, 32) >> 56) | (load64(input, 40) << 8)) & ((1u64 << 13) - 1)) as u32;
    output[25] = ((load64(input, 40) >> 5) & ((1u64 << 13) - 1)) as u32;
    output[26] = ((load64(input, 40) >> 18) & ((1u64 << 13) - 1)) as u32;
    output[27] = ((load64(input, 40) >> 31) & ((1u64 << 13) - 1)) as u32;
    output[28] = ((load64(input, 40) >> 44) & ((1u64 << 13) - 1)) as u32;
    output[29] =
        (((load64(input, 40) >> 57) | (load32(input, 48) << 7)) & ((1u64 << 13) - 1)) as u32;
    output[30] = ((load32(input, 48) >> 6) & ((1u64 << 13) - 1)) as u32;
    output[31] = ((load32(input, 48) >> 19) & ((1u64 << 13) - 1)) as u32;
}

#[inline(always)]
unsafe fn pack_b14(input: &[u32], output: &mut [u8]) {
    let input = &input[..32];
    let output = &mut output[..56];
    store64(
        output,
        0,
        input[0] as u64
            | (input[1] as u64) << 14
            | (input[2] as u64) << 28
            | (input[3] as u64) << 42
            | (input[4] as u64) << 56,
    );
    store64(
        output,
        8,
        (input[4] as u64) >> 8
            | (input[5] as u64) << 6
            | (input[6] as u64) << 20
            | (input[7] as u64) << 34
            | (input[8] as u64) << 48
            | (input[9] as u64) << 62,
    );
    store64(
        output,
        16,
        (input[9] as u64) >> 2
            | (input[10] as u64) << 12
            | (input[11] as u64) << 26
            | (input[12] as u64) << 40
            | (input[13] as u64) << 54,
    );
    store64(
        output,
        24,
        (input[13] as u64) >> 10
            | (input[14] as u64) << 4
            | (input[15] as u64) << 18
            | (input[16] as u64) << 32
            | (input[17] as u64) << 46
            | (input[18] as u64) << 60,
    );
    store64(
        output,
        32,
        (input[18] as u64) >> 4
            | (input[19] as u64) << 10
            | (input[20] as u64) << 24
            | (input[21] as u64) << 38
            | (input[22] as u64) << 52,
    );
    store64(
        output,
        40,
        (input[22] as u64) >> 12
            | (input[23] as u64) << 2
            | (input[24] as u64) << 16
            | (input[25] as u64) << 30
            | (input[26] as u64) << 44
            | (input[27] as u64) << 58,
    );
    store64(
        output,
        48,
        (input[27] as u64) >> 6
            | (input[28] as u64) << 8
            | (input[29] as u64) << 22
            | (input[30] as u64) << 36
            | (input[31] as u64) << 50,
    );
}

#[inline(always)]
unsafe fn unpack_b14(input: &[u8], output: &mut [u32]) {
    let input = &input[..56];
    let output = &mut output[..32];
    output[0] = (load64(input, 0) & ((1u64 << 14) - 1)) as u32;
    output[1] = ((load64(input, 0) >> 14) & ((1u64 << 14) - 1)) as u32;
    output[2] = ((load64(input, 0) >> 28) & ((1u64 << 14) - 1)) as u32;
    output[3] = ((load64(input, 0) >> 42) & ((1u64 << 14) - 1)) as u32;
    output[4] = (((load64(input, 0) >> 56) | (load64(input, 8) << 8)) & ((1u64 << 14) - 1)) as u32;
    output[5] = ((load64(input, 8) >> 6) & ((1u64 << 14) - 1)) as u32;
    output[6] = ((load64(input, 8) >> 20) & ((1u64 << 14) - 1)) as u32;
    output[7] = ((load64(input, 8) >> 34) & ((1u64 << 14) - 1)) as u32;
    output[8] = ((load64(input, 8) >> 48) & ((1u64 << 14) - 1)) as u32;
    output[9] = (((load64(input, 8) >> 62) | (load64(input, 16) << 2)) & ((1u64 << 14) - 1)) as u32;
    output[10] = ((load64(input, 16) >> 12) & ((1u64 << 14) - 1)) as u32;
    output[11] = ((load64(input, 16) >> 26) & ((1u64 << 14) - 1)) as u32;
    output[12] = ((load64(input, 16) >> 40) & ((1u64 << 14) - 1)) as u32;
    output[13] =
        (((load64(input, 16) >> 54) | (load64(input, 24) << 10)) & ((1u64 << 14) - 1)) as u32;
    output[14] = ((load64(input, 24) >> 4) & ((1u64 << 14) - 1)) as u32;
    output[15] = ((load64(input, 24) >> 18) & ((1u64 << 14) - 1)) as u32;
    output[16] = ((load64(input, 24) >> 32) & ((1u64 << 14) - 1)) as u32;
    output[17] = ((load64(input, 24) >> 46) & ((1u64 << 14) - 1)) as u32;
    output[18] =
        (((load64(input, 24) >> 60) | (load64(input, 32) << 4)) & ((1u64 << 14) - 1)) as u32;
    output[19] = ((load64(input, 32) >> 10) & ((1u64 << 14) - 1)) as u32;
    output[20] = ((load64(input, 32) >> 24) & ((1u64 << 14) - 1)) as u32;
    output[21] = ((load64(input, 32) >> 38) & ((1u64 << 14) - 1)) as u32;
    output[22] =
        (((load64(input, 32) >> 52) | (load64(input, 40) << 12)) & ((1u64 << 14) - 1)) as u32;
    output[23] = ((load64(input, 40) >> 2) & ((1u64 << 14) - 1)) as u32;
    output[24] = ((load64(input, 40) >> 16) & ((1u64 << 14) - 1)) as u32;
    output[25] = ((load64(input, 40) >> 30) & ((1u64 << 14) - 1)) as u32;
    output[26] = ((load64(input, 40) >> 44) & ((1u64 << 14) - 1)) as u32;
    output[27] =
        (((load64(input, 40) >> 58) | (load64(input, 48) << 6)) & ((1u64 << 14) - 1)) as u32;
    output[28] = ((load64(input, 48) >> 8) & ((1u64 << 14) - 1)) as u32;
    output[29] = ((load64(input, 48) >> 22) & ((1u64 << 14) - 1)) as u32;
    output[30] = ((load64(input, 48) >> 36) & ((1u64 << 14) - 1)) as u32;
    output[31] = ((load64(input, 48) >> 50) & ((1u64 << 14) - 1)) as u32;
}

#[inline(always)]
unsafe fn pack_b15(input: &[u32], output: &mut [u8]) {
    let input = &input[..32];
    let output = &mut output[..60];
    store64(
        output,
        0,
        input[0] as u64
            | (input[1] as u64) << 15
            | (input[2] as u64) << 30
            | (input[3] as u64) << 45
            | (input[4] as u64) << 60,
    );
    store64(
        output,
        8,
        (input[4] as u64) >> 4
            | (input[5] as u64) << 11
            | (input[6] as u64) << 26
            | (input[7] as u64) << 41
            | (input[8] as u64) << 56,
    );
    store64(
        output,
        16,
        (input[8] as u64) >> 8
            | (input[9] as u64) << 7
            | (input[10] as u64) << 22
            | (input[11] as u64) << 37
            | (input[12] as u64) << 52,
    );
    store64(
        output,
        24,
        (input[12] as u64) >> 12
            | (input[13] as u64) << 3
            | (input[14] as u64) << 18
            | (input[15] as u64) << 33
            | (input[16] as u64) << 48
            | (input[17] as u64) << 63,
    );
    store64(
        output,
        32,
        (input[17] as u64) >> 1
            | (input[18] as u64) << 14
            | (input[19] as u64) << 29
            | (input[20] as u64) << 44
            | (input[21] as u64) << 59,
    );
    store64(
        output,
        40,
        (input[21] as u64) >> 5
            | (input[22] as u64) << 10
            | (input[23] as u64) << 25
            | (input[24] as u64) << 40
            | (input[25] as u64) << 55,
    );
    store64(
        output,
        48,
        (input[25] as u64) >> 9
            | (input[26] as u64) << 6
            | (input[27] as u64) << 21
            | (input[28] as u64) << 36
            | (input[29] as u64) << 51,
    );
    store32(
        output,
        56,
        ((input[29] as u64) >> 13 | (input[30] as u64) << 2 | (input[31] as u64) << 17) as u32,
    );
}

#[inline(always)]
unsafe fn unpack_b15(input: &[u8], output: &mut [u32]) {
    let input = &input[..60];
    let output = &mut output[..32];
    output[0] = (load64(input, 0) & ((1u64 << 15) - 1)) as u32;
    output[1] = ((load64(input, 0) >> 15) & ((1u64 << 15) - 1)) as u32;
    output[2] = ((load64(input, 0) >> 30) & ((1u64 << 15) - 1)) as u32;
    output[3] = ((load64(input, 0) >> 45) & ((1u64 << 15) - 1)) as u32;
    output[4] = (((load64(input, 0) >> 60) | (load64(input, 8) << 4)) & ((1u64 << 15) - 1)) as u32;
    output[5] = ((load64(input, 8) >> 11) & ((1u64 << 15) - 1)) as u32;
    output[6] = ((load64(input, 8) >> 26) & ((1u64 << 15) - 1)) as u32;
    output[7] = ((load64(input, 8) >> 41) & ((1u64 << 15) - 1)) as u32;
    output[8] = (((load64(input, 8) >> 56) | (load64(input, 16) << 8)) & ((1u64 << 15) - 1)) as u32;
    output[9] = ((load64(input, 16) >> 7) & ((1u64 << 15) - 1)) as u32;
    output[10] = ((load64(input, 16) >> 22) & ((1u64 << 15) - 1)) as u32;
    output[11] = ((load64(input, 16) >> 37) & ((1u64 << 15) - 1)) as u32;
    output[12] =
        (((load64(input, 16) >> 52) | (load64(input, 24) << 12)) & ((1u64 << 15) - 1)) as u32;
    output[13] = ((load64(input, 24) >> 3) & ((1u64 << 15) - 1)) as u32;
    output[14] = ((load64(input, 24) >> 18) & ((1u64 << 15) - 1)) as u32;
    output[15] = ((load64(input, 24) >> 33) & ((1u64 << 15) - 1)) as u32;
    output[16] = ((load64(input, 24) >> 48) & ((1u64 << 15) - 1)) as u32;
    output[17] =
        (((load64(input, 24) >> 63) | (load64(input, 32) << 1)) & ((1u64 << 15) - 1)) as u32;
    output[18] = ((load64(input, 32) >> 14) & ((1u64 << 15) - 1)) as u32;
    output[19] = ((load64(input, 32) >> 29) & ((1u64 << 15) - 1)) as u32;
    output[20] = ((load64(input, 32) >> 44) & ((1u64 << 15) - 1)) as u32;
    output[21] =
        (((load64(input, 32) >> 59) | (load64(input, 40) << 5)) & ((1u64 << 15) - 1)) as u32;
    output[22] = ((load64(input, 40) >> 10) & ((1u64 << 15) - 1)) as u32;
    output[23] = ((load64(input, 40) >> 25) & ((1u64 << 15) - 1)) as u32;
    output[24] = ((load64(input, 40) >> 40) & ((1u64 << 15) - 1)) as u32;
    output[25] =
        (((load64(input, 40) >> 55) | (load64(input, 48) << 9)) & ((1u64 << 15) - 1)) as u32;
    output[26] = ((load64(input, 48) >> 6) & ((1u64 << 15) - 1)) as u32;
    output[27] = ((load64(input, 48) >> 21) & ((1u64 << 15) - 1)) as u32;
    output[28] = ((load64(input, 48) >> 36) & ((1u64 << 15) - 1)) as u32;
    output[29] =
        (((load64(input, 48) >> 51) | (load32(input, 56) << 13)) & ((1u64 << 15) - 1)) as u32;
    output[30] = ((load32(input, 56) >> 2) & ((1u64 << 15) - 1)) as u32;
    output[31] = ((load32(input, 56) >> 17) & ((1u64 << 15) - 1)) as u32;
}

#[inline(always)]
unsafe fn pack_b16(input: &[u32], output: &mut [u8]) {
    let input = &input[..32];
    let output = &mut output[..64];
    store64(
        output,
        0,
        input[0] as u64
            | (input[1] as u64) << 16
            | (input[2] as u64) << 32
            | (input[3] as u64) << 48,
    );
    store64(
        output,
        8,
        input[4] as u64
            | (input[5] as u64) << 16
            | (input[6] as u64) << 32
            | (input[7] as u64) << 48,
    );
    store64(
        output,
        16,
        input[8] as u64
            | (input[9] as u64) << 16
            | (input[10] as u64) << 32
            | (input[11] as u64) << 48,
    );
    store64(
        output,
        24,
        input[12] as u64
            | (input[13] as u64) << 16
            | (input[14] as u64) << 32
            | (input[15] as u64) << 48,
    );
    store64(
        output,
        32,
        input[16] as u64
            | (input[17] as u64) << 16
            | (input[18] as u64) << 32
            | (input[19] as u64) << 48,
    );
    store64(
        output,
        40,
        input[20] as u64
            | (input[21] as u64) << 16
            | (input[22] as u64) << 32
            | (input[23] as u64) << 48,
    );
    store64(
        output,
        48,
        input[24] as u64
            | (input[25] as u64) << 16
            | (input[26] as u64) << 32
            | (input[27] as u64) << 48,
    );
    store64(
        output,
        56,
        input[28] as u64
            | (input[29] as u64) << 16
            | (input[30] as u64) << 32
            | (input[31] as u64) << 48,
    );
}

#[inline(always)]
unsafe fn unpack_b16(input: &[u8], output: &mut [u32]) {
    let input = &input[..64];
    let output = &mut output[..32];
    output[0] = (load64(input, 0) & ((1u64 << 16) - 1)) as u32;
    output[1] = ((load64(input, 0) >> 16) & ((1u64 << 16) - 1)) as u32;
    output[2] = ((load64(input, 0) >> 32) & ((1u64 << 16) - 1)) as u32;
    output[3] = ((load64(input, 0) >> 48) & ((1u64 << 16) - 1)) as u32;
    output[4] = (load64(input, 8) & ((1u64 << 16) - 1)) as u32;
    output[5] = ((load64(input, 8) >> 16) & ((1u64 << 16) - 1)) as u32;
    output[6] = ((load64(input, 8) >> 32) & ((1u64 << 16) - 1)) as u32;
    output[7] = ((load64(input, 8) >> 48) & ((1u64 << 16) - 1)) as u32;
    output[8] = (load64(input, 16) & ((1u64 << 16) - 1)) as u32;
    output[9] = ((load64(input, 16) >> 16) & ((1u64 << 16) - 1)) as u32;
    output[10] = ((load64(input, 16) >> 32) & ((1u64 << 16) - 1)) as u32;
    output[11] = ((load64(input, 16) >> 48) & ((1u64 << 16) - 1)) as u32;
    output[12] = (load64(input, 24) & ((1u64 << 16) - 1)) as u32;
    output[13] = ((load64(input, 24) >> 16) & ((1u64 << 16) - 1)) as u32;
    output[14] = ((load64(input, 24) >> 32) & ((1u64 << 16) - 1)) as u32;
    output[15] = ((load64(input, 24) >> 48) & ((1u64 << 16) - 1)) as u32;
    output[16] = (load64(input, 32) & ((1u64 << 16) - 1)) as u32;
    output[17] = ((load64(input, 32) >> 16) & ((1u64 << 16) - 1)) as u32;
    output[18] = ((load64(input, 32) >> 32) & ((1u64 << 16) - 1)) as u32;
    output[19] = ((load64(input, 32) >> 48) & ((1u64 << 16) - 1)) as u32;
    output[20] = (load64(input, 40) & ((1u64 << 16) - 1)) as u32;
    output[21] = ((load64(input, 40) >> 16) & ((1u64 << 16) - 1)) as u32;
    output[22] = ((load64(input, 40) >> 32) & ((1u64 << 16) - 1)) as u32;
    output[23] = ((load64(input, 40) >> 48) & ((1u64 << 16) - 1)) as u32;
    output[24] = (load64(input, 48) & ((1u64 << 16) - 1)) as u32;
    output[25] = ((load64(input, 48) >> 16) & ((1u64 << 16) - 1)) as u32;
    output[26] = ((load64(input, 48) >> 32) & ((1u64 << 16) - 1)) as u32;
    output[27] = ((load64(input, 48) >> 48) & ((1u64 << 16) - 1)) as u32;
    output[28] = (load64(input, 56) & ((1u64 << 16) - 1)) as u32;
    output[29] = ((load64(input, 56) >> 16) & ((1u64 << 16) - 1)) as u32;
    output[30] = ((load64(input, 56) >> 32) & ((1u64 << 16) - 1)) as u32;
    output[31] = ((load64(input, 56) >> 48) & ((1u64 << 16) - 1)) as u32;
}

#[inline(always)]
unsafe fn pack_b17(input: &[u32], output: &mut [u8]) {
    let input = &input[..32];
    let output = &mut output[..68];
    store64(
        output,
        0,
        input[0] as u64
            | (input[1] as u64) << 17
            | (input[2] as u64) << 34
            | (input[3] as u64) << 51,
    );
    store64(
        output,
        8,
        (input[3] as u64) >> 13
            | (input[4] as u64) << 4
            | (input[5] as u64) << 21
            | (input[6] as u64) << 38
            | (input[7] as u64) << 55,
    );
    store64(
        output,
        16,
        (input[7] as u64) >> 9
            | (input[8] as u64) << 8
            | (input[9] as u64) << 25
            | (input[10] as u64) << 42
            | (input[11] as u64) << 59,
    );
    store64(
        output,
        24,
        (input[11] as u64) >> 5
            | (input[12] as u64) << 12
            | (input[13] as u64) << 29
            | (input[14] as u64) << 46
            | (input[15] as u64) << 63,
    );
    store64(
        output,
        32,
        (input[15] as u64) >> 1
            | (input[16] as u64) << 16
            | (input[17] as u64) << 33
            | (input[18] as u64) << 50,
    );
    store64(
        output,
        40,
        (input[18] as u64) >> 14
            | (input[19] as u64) << 3
            | (input[20] as u64) << 20
            | (input[21] as u64) << 37
            | (input[22] as u64) << 54,
    );
    store64(
        output,
        48,
        (input[22] as u64) >> 10
            | (input[23] as u64) << 7
            | (input[24] as u64) << 24
            | (input[25] as u64) << 41
            | (input[26] as u64) << 58,
    );
    store64(
        output,
        56,
        (input[26] as u64) >> 6
            | (input[27] as u64) << 11
            | (input[28] as u64) << 28
            | (input[29] as u64) << 45
            | (input[30] as u64) << 62,
    );
    store32(
        output,
        64,
        ((input[30] as u64) >> 2 | (input[31] as u64) << 15) as u32,
    );
}

#[inline(always)]
unsafe fn unpack_b17(input: &[u8], output: &mut [u32]) {
    let input = &input[..68];
    let output = &mut output[..32];
    output[0] = (load64(input, 0) & ((1u64 << 17) - 1)) as u32;
    output[1] = ((load64(input, 0) >> 17) & ((1u64 << 17) - 1)) as u32;
    output[2] = ((load64(input, 0) >> 34) & ((1u64 << 17) - 1)) as u32;
    output[3] = (((load64(input, 0) >> 51) | (load64(input, 8) << 13)) & ((1u64 << 17) - 1)) as u32;
    output[4] = ((load64(input, 8) >> 4) & ((1u64 << 17) - 1)) as u32;
    output[5] = ((load64(input, 8) >> 21) & ((1u64 << 17) - 1)) as u32;
    output[6] = ((load64(input, 8) >> 38) & ((1u64 << 17) - 1)) as u32;
    output[7] = (((load64(input, 8) >> 55) | (load64(input, 16) << 9)) & ((1u64 << 17) - 1)) as u32;
    output[8] = ((load64(input, 16) >> 8) & ((1u64 << 17) - 1)) as u32;
    output[9] = ((load64(input, 16) >> 25) & ((1u64 << 17) - 1)) as u32;
    output[10] = ((load64(input, 16) >> 42) & ((1u64 << 17) - 1)) as u32;
    output[11] =
        (((load64(input, 16) >> 59) | (load64(input, 24) << 5)) & ((1u64 << 17) - 1)) as u32;
    output[12] = ((load64(input, 24) >> 12) & ((1u64 << 17) - 1)) as u32;
    output[13] = ((load64(input, 24) >> 29) & ((1u64 << 17) - 1)) as u32;
    output[14] = ((load64(input, 24) >> 46) & ((1u64 << 17) - 1)) as u32;
    output[15] =
        (((load64(input, 24) >> 63) | (load64(input, 32) << 1)) & ((1u64 << 17) - 1)) as u32;
    output[16] = ((load64(input, 32) >> 16) & ((1u64 << 17) - 1)) as u32;
    output[17] = ((load64(input, 32) >> 33) & ((1u64 << 17) - 1)) as u32;
    output[18] =
        (((load64(input, 32) >> 50) | (load64(input, 40) << 14)) & ((1u64 << 17) - 1)) as u32;
    output[19] = ((load64(input, 40) >> 3) & ((1u64 << 17) - 1)) as u32;
    output[20] = ((load64(input, 40) >> 20) & ((1u64 << 17) - 1)) as u32;
    output[21] = ((load64(input, 40) >> 37) & ((1u64 << 17) - 1)) as u32;
    output[22] =
        (((load64(input, 40) >> 54) | (load64(input, 48) << 10)) & ((1u64 << 17) - 1)) as u32;
    output[23] = ((load64(input, 48) >> 7) & ((1u64 << 17) - 1)) as u32;
    output[24] = ((load64(input, 48) >> 24) & ((1u64 << 17) - 1)) as u32;
    output[25] = ((load64(input, 48) >> 41) & ((1u64 << 17) - 1)) as u32;
    output[26] =
        (((load64(input, 48) >> 58) | (load64(input, 56) << 6)) & ((1u64 << 17) - 1)) as u32;
    output[27] = ((load64(input, 56) >> 11) & ((1u64 << 17) - 1)) as u32;
    output[28] = ((load64(input, 56) >> 28) & ((1u64 << 17) - 1)) as u32;
    output[29] = ((load64(input, 56) >> 45) & ((1u64 << 17) - 1)) as u32;
    output[30] =
        (((load64(input, 56) >> 62) | (load32(input, 64) << 2)) & ((1u64 << 17) - 1)) as u32;
    output[31] = ((load32(input, 64) >> 15) & ((1u64 << 17) - 1)) as u32;
}

#[inline(always)]
unsafe fn pack_b18(input: &[u32], output: &mut [u8]) {
    let input = &input[..32];
    let output = &mut output[..72];
    store64(
        output,
        0,
        input[0] as u64
            | (input[1] as u64) << 18
            | (input[2] as u64) << 36
            | (input[3] as u64) << 54,
    );
    store64(
        output,
        8,
        (input[3] as u64) >> 10
            | (input[4] as u64) << 8
            | (input[5] as u64) << 26
            | (input[6] as u64) << 44
            | (input[7] as u64) << 62,
    );
    store64(
        output,
        16,
        (input[7] as u64) >> 2
            | (input[8] as u64) << 16
            | (input[9] as u64) << 34
            | (input[10] as u64) << 52,
    );
    store64(
        output,
        24,
        (input[10] as u64) >> 12
            | (input[11] as u64) << 6
            | (input[12] as u64) << 24
            | (input[13] as u64) << 42
            | (input[14] as u64) << 60,
    );
    store64(
        output,
        32,
        (input[14] as u64) >> 4
            | (input[15] as u64) << 14
            | (input[16] as u64) << 32
            | (input[17] as u64) << 50,
    );
    store64(
        output,
        40,
        (input[17] as u64) >> 14
            | (input[18] as u64) << 4
            | (input[19] as u64) << 22
            | (input[20] as u64) << 40
            | (input[21] as u64) << 58,
    );
    store64(
        output,
        48,
        (input[21] as u64) >> 6
            | (input[22] as u64) << 12
            | (input[23] as u64) << 30
            | (input[24] as u64) << 48,
    );
    store64(
        output,
        56,
        (input[24] as u64) >> 16
            | (input[25] as u64) << 2
            | (input[26] as u64) << 20
            | (input[27] as u64) << 38
            | (input[28] as u64) << 56,
    );
    store64(
        output,
        64,
        (input[28] as u64) >> 8
            | (input[29] as u64) << 10
            | (input[30] as u64) << 28
            | (input[31] as u64) << 46,
    );
}

#[inline(always)]
unsafe fn unpack_b18(input: &[u8], output: &mut [u32]) {
    let input = &input[..72];
    let output = &mut output[..32];
    output[0] = (load64(input, 0) & ((1u64 << 18) - 1)) as u32;
    output[1] = ((load64(input, 0) >> 18) & ((1u64 << 18) - 1)) as u32;
    output[2] = ((load64(input, 0) >> 36) & ((1u64 << 18) - 1)) as u32;
    output[3] = (((load64(input, 0) >> 54) | (load64(input, 8) << 10)) & ((1u64 << 18) - 1)) as u32;
    output[4] = ((load64(input, 8) >> 8) & ((1u64 << 18) - 1)) as u32;
    output[5] = ((load64(input, 8) >> 26) & ((1u64 << 18) - 1)) as u32;
    output[6] = ((load64(input, 8) >> 44) & ((1u64 << 18) - 1)) as u32;
    output[7] = (((load64(input, 8) >> 62) | (load64(input, 16) << 2)) & ((1u64 << 18) - 1)) as u32;
    output[8] = ((load64(input, 16) >> 16) & ((1u64 << 18) - 1)) as u32;
    output[9] = ((load64(input, 16) >> 34) & ((1u64 << 18) - 1)) as u32;
    output[10] =
        (((load64(input, 16) >> 52) | (load64(input, 24) << 12)) & ((1u64 << 18) - 1)) as u32;
    output[11] = ((load64(input, 24) >> 6) & ((1u64 << 18) - 1)) as u32;
    output[12] = ((load64(input, 24) >> 24) & ((1u64 << 18) - 1)) as u32;
    output[13] = ((load64(input, 24) >> 42) & ((1u64 << 18) - 1)) as u32;
    output[14] =
        (((load64(input, 24) >> 60) | (load64(input, 32) << 4)) & ((1u64 << 18) - 1)) as u32;
    output[15] = ((load64(input, 32) >> 14) & ((1u64 << 18) - 1)) as u32;
    output[16] = ((load64(input, 32) >> 32) & ((1u64 << 18) - 1)) as u32;
    output[17] =
        (((load64(input, 32) >> 50) | (load64(input, 40) << 14)) & ((1u64 << 18) - 1)) as u32;
    output[18] = ((load64(input, 40) >> 4) & ((1u64 << 18) - 1)) as u32;
    output[19] = ((load64(input, 40) >> 22) & ((1u64 << 18) - 1)) as u32;
    output[20] = ((load64(input, 40) >> 40) & ((1u64 << 18) - 1)) as u32;
    output[21] =
        (((load64(input, 40) >> 58) | (load64(input, 48) << 6)) & ((1u64 << 18) - 1)) as u32;
    output[22] = ((load64(input, 48) >> 12) & ((1u64 << 18) - 1)) as u32;
    output[23] = ((load64(input, 48) >> 30) & ((1u64 << 18) - 1)) as u32;
    output[24] =
        (((load64(input, 48) >> 48) | (load64(input, 56) << 16)) & ((1u64 << 18) - 1)) as u32;
    output[25] = ((load64(input, 56) >> 2) & ((1u64 << 18) - 1)) as u32;
    output[26] = ((load64(input, 56) >> 20) & ((1u64 << 18) - 1)) as u32;
    output[27] = ((load64(input, 56) >> 38) & ((1u64 << 18) - 1)) as u32;
    output[28] =
        (((load64(input, 56) >> 56) | (load64(input, 64) << 8)) & ((1u64 << 18) - 1)) as u32;
    output[29] = ((load64(input, 64) >> 10) & ((1u64 << 18) - 1)) as u32;
    output[30] = ((load64(input, 64) >> 28) & ((1u64 << 18) - 1)) as u32;
    output[31] = ((load64(input, 64) >> 46) & ((1u64 << 18) - 1)) as u32;
}

#[inline(always)]
unsafe fn pack_b19(input: &[u32], output: &mut [u8]) {
    let input = &input[..32];
    let output = &mut output[..76];
    store64(
        output,
        0,
        input[0] as u64
            | (input[1] as u64) << 19
            | (input[2] as u64) << 38
            | (input[3] as u64) << 57,
    );
    store64(
        output,
        8,
        (input[3] as u64) >> 7
            | (input[4] as u64) << 12
            | (input[5] as u64) << 31
            | (input[6] as u64) << 50,
    );
    store64(
        output,
        16,
        (input[6] as u64) >> 14
            | (input[7] as u64) << 5
            | (input[8] as u64) << 24
            | (input[9] as u64) << 43
            | (input[10] as u64) << 62,
    );
    store64(
        output,
        24,
        (input[10] as u64) >> 2
            | (input[11] as u64) << 17
            | (input[12] as u64) << 36
            | (input[13] as u64) << 55,
    );
    store64(
        output,
        32,
        (input[13] as u64) >> 9
            | (input[14] as u64) << 10
            | (input[15] as u64) << 29
            | (input[16] as u64) << 48,
    );
    store64(
        output,
        40,
        (input[16] as u64) >> 16
            | (input[17] as u64) << 3
            | (input[18] as u64) << 22
            | (input[19] as u64) << 41
            | (input[20] as u64) << 60,
    );
    store64(
        output,
        48,
        (input[20] as u64) >> 4
            | (input[21] as u64) << 15
            | (input[22] as u64) << 34
            | (input[23] as u64) << 53,
    );
    store64(
        output,
        56,
        (input[23] as u64) >> 11
            | (input[24] as u64) << 8
            | (input[25] as u64) << 27
            | (input[26] as u64) << 46,
    );
    store64(
        output,
        64,
        (input[26] as u64) >> 18
            | (input[27] as u64) << 1
            | (input[28] as u64) << 20
            | (input[29] as u64) << 39
            | (input[30] as u64) << 58,
    );
    store32(
        output,
        72,
        ((input[30] as u64) >> 6 | (input[31] as u64) << 13) as u32,
    );
}

#[inline(always)]
unsafe fn unpack_b19(input: &[u8], output: &mut [u32]) {
    let input = &input[..76];
    let output = &mut output[..32];
    output[0] = (load64(input, 0) & ((1u64 << 19) - 1)) as u32;
    output[1] = ((load64(input, 0) >> 19) & ((1u64 << 19) - 1)) as u32;
    output[2] = ((load64(input, 0) >> 38) & ((1u64 << 19) - 1)) as u32;
    output[3] = (((load64(input, 0) >> 57) | (load64(input, 8) << 7)) & ((1u64 << 19) - 1)) as u32;
    output[4] = ((load64(input, 8) >> 12) & ((1u64 << 19) - 1)) as u32;
    output[5] = ((load64(input, 8) >> 31) & ((1u64 << 19) - 1)) as u32;
    output[6] =
        (((load64(input, 8) >> 50) | (load64(input, 16) << 14)) & ((1u64 << 19) - 1)) as u32;
    output[7] = ((load64(input, 16) >> 5) & ((1u64 << 19) - 1)) as u32;
    output[8] = ((load64(input, 16) >> 24) & ((1u64 << 19) - 1)) as u32;
    output[9] = ((load64(input, 16) >> 43) & ((1u64 << 19) - 1)) as u32;
    output[10] =
        (((load64(input, 16) >> 62) | (load64(input, 24) << 2)) & ((1u64 << 19) - 1)) as u32;
    output[11] = ((load64(input, 24) >> 17) & ((1u64 << 19) - 1)) as u32;
    output[12] = ((load64(input, 24) >> 36) & ((1u64 << 19) - 1)) as u32;
    output[13] =
        (((load64(input, 24) >> 55) | (load64(input, 32) << 9)) & ((1u64 << 19) - 1)) as u32;
    output[14] = ((load64(input, 32) >> 10) & ((1u64 << 19) - 1)) as u32;
    output[15] = ((load64(input, 32) >> 29) & ((1u64 << 19) - 1)) as u32;
    output[16] =
        (((load64(input, 32) >> 48) | (load64(input, 40) << 16)) & ((1u64 << 19) - 1)) as u32;
    output[17] = ((load64(input, 40) >> 3) & ((1u64 << 19) - 1)) as u32;
    output[18] = ((load64(input, 40) >> 22) & ((1u64 << 19) - 1)) as u32;
    output[19] = ((load64(input, 40) >> 41) & ((1u64 << 19) - 1)) as u32;
    output[20] =
        (((load64(input, 40) >> 60) | (load64(input, 48) << 4)) & ((1u64 << 19) - 1)) as u32;
    output[21] = ((load64(input, 48) >> 15) & ((1u64 << 19) - 1)) as u32;
    output[22] = ((load64(input, 48) >> 34) & ((1u64 << 19) - 1)) as u32;
    output[23] =
        (((load64(input, 48) >> 53) | (load64(input, 56) << 11)) & ((1u64 << 19) - 1)) as u32;
    output[24] = ((load64(input, 56) >> 8) & ((1u64 << 19) - 1)) as u32;
    output[25] = ((load64(input, 56) >> 27) & ((1u64 << 19) - 1)) as u32;
    output[26] =
        (((load64(input, 56) >> 46) | (load64(input, 64) << 18)) & ((1u64 << 19) - 1)) as u32;
    output[27] = ((load64(input, 64) >> 1) & ((1u64 << 19) - 1)) as u32;
    output[28] = ((load64(input, 64) >> 20) & ((1u64 << 19) - 1)) as u32;
    output[29] = ((load64(input, 64) >> 39) & ((1u64 << 19) - 1)) as u32;
    output[30] =
        (((load64(input, 64) >> 58) | (load32(input, 72) << 6)) & ((1u64 << 19) - 1)) as u32;
    output[31] = ((load32(input, 72) >> 13) & ((1u64 << 19) - 1)) as u32;
}

#[inline(always)]
unsafe fn pack_b20(input: &[u32], output: &mut [u8]) {
    let input = &input[..32];
    let output = &mut output[..80];
    store64(
        output,
        0,
        input[0] as u64
            | (input[1] as u64) << 20
            | (input[2] as u64) << 40
            | (input[3] as u64) << 60,
    );
    store64(
        output,
        8,
        (input[3] as u64) >> 4
            | (input[4] as u64) << 16
            | (input[5] as u64) << 36
            | (input[6] as u64) << 56,
    );
    store64(
        output,
        16,
        (input[6] as u64) >> 8
            | (input[7] as u64) << 12
            | (input[8] as u64) << 32
            | (input[9] as u64) << 52,
    );
    store64(
        output,
        24,
        (input[9] as u64) >> 12
            | (input[10] as u64) << 8
            | (input[11] as u64) << 28
            | (input[12] as u64) << 48,
    );
    store64(
        output,
        32,
        (input[12] as u64) >> 16
            | (input[13] as u64) << 4
            | (input[14] as u64) << 24
            | (input[15] as u64) << 44,
    );
    store64(
        output,
        40,
        input[16] as u64
            | (input[17] as u64) << 20
            | (input[18] as u64) << 40
            | (input[19] as u64) << 60,
    );
    store64(
        output,
        48,
        (input[19] as u64) >> 4
            | (input[20] as u64) << 16
            | (input[21] as u64) << 36
            | (input[22] as u64) << 56,
    );
    store64(
        output,
        56,
        (input[22] as u64) >> 8
            | (input[23] as u64) << 12
            | (input[24] as u64) << 32
            | (input[25] as u64) << 52,
    );
    store64(
        output,
        64,
        (input[25] as u64) >> 12
            | (input[26] as u64) << 8
            | (input[27] as u64) << 28
            | (input[28] as u64) << 48,
    );
    store64(
        output,
        72,
        (input[28] as u64) >> 16
            | (input[29] as u64) << 4
            | (input[30] as u64) << 24
            | (input[31] as u64) << 44,
    );
}

#[inline(always)]
unsafe fn unpack_b20(input: &[u8], output: &mut [u32]) {
    let input = &input[..80];
    let output = &mut output[..32];
    output[0] = (load64(input, 0) & ((1u64 << 20) - 1)) as u32;
    output[1] = ((load64(input, 0) >> 20) & ((1u64 << 20) - 1)) as u32;
    output[2] = ((load64(input, 0) >> 40) & ((1u64 << 20) - 1)) as u32;
    output[3] = (((load64(input, 0) >> 60) | (load64(input, 8) << 4)) & ((1u64 << 20) - 1)) as u32;
    output[4] = ((load64(input, 8) >> 16) & ((1u64 << 20) - 1)) as u32;
    output[5] = ((load64(input, 8) >> 36) & ((1u64 << 20) - 1)) as u32;
    output[6] = (((load64(input, 8) >> 56) | (load64(input, 16) << 8)) & ((1u64 << 20) - 1)) as u32;
    output[7] = ((load64(input, 16) >> 12) & ((1u64 << 20) - 1)) as u32;
    output[8] = ((load64(input, 16) >> 32) & ((1u64 << 20) - 1)) as u32;
    output[9] =
        (((load64(input, 16) >> 52) | (load64(input, 24) << 12)) & ((1u64 << 20) - 1)) as u32;
    output[10] = ((load64(input, 24) >> 8) & ((1u64 << 20) - 1)) as u32;
    output[11] = ((load64(input, 24) >> 28) & ((1u64 << 20) - 1)) as u32;
    output[12] =
        (((load64(input, 24) >> 48) | (load64(input, 32) << 16)) & ((1u64 << 20) - 1)) as u32;
    output[13] = ((load64(input, 32) >> 4) & ((1u64 << 20) - 1)) as u32;
    output[14] = ((load64(input, 32) >> 24) & ((1u64 << 20) - 1)) as u32;
    output[15] = ((load64(input, 32) >> 44) & ((1u64 << 20) - 1)) as u32;
    output[16] = (load64(input, 40) & ((1u64 << 20) - 1)) as u32;
    output[17] = ((load64(input, 40) >> 20) & ((1u64 << 20) - 1)) as u32;
    output[18] = ((load64(input, 40) >> 40) & ((1u64 << 20) - 1)) as u32;
    output[19] =
        (((load64(input, 40) >> 60) | (load64(input, 48) << 4)) & ((1u64 << 20) - 1)) as u32;
    output[20] = ((load64(input, 48) >> 16) & ((1u64 << 20) - 1)) as u32;
    output[21] = ((load64(input, 48) >> 36) & ((1u64 << 20) - 1)) as u32;
    output[22] =
        (((load64(input, 48) >> 56) | (load64(input, 56) << 8)) & ((1u64 << 20) - 1)) as u32;
    output[23] = ((load64(input, 56) >> 12) & ((1u64 << 20) - 1)) as u32;
    output[24] = ((load64(input, 56) >> 32) & ((1u64 << 20) - 1)) as u32;
    output[25] =
        (((load64(input, 56) >> 52) | (load64(input, 64) << 12)) & ((1u64 << 20) - 1)) as u32;
    output[26] = ((load64(input, 64) >> 8) & ((1u64 << 20) - 1)) as u32;
    output[27] = ((load64(input, 64) >> 28) & ((1u64 << 20) - 1)) as u32;
    output[28] =
        (((load64(input, 64) >> 48) | (load64(input, 72) << 16)) & ((1u64 << 20) - 1)) as u32;
    output[29] = ((load64(input, 72) >> 4) & ((1u64 << 20) - 1)) as u32;
    output[30] = ((load64(input, 72) >> 24) & ((1u64 << 20) - 1)) as u32;
    output[31] = ((load64(input, 72) >> 44) & ((1u64 << 20) - 1)) as u32;
}

#[inline(always)]
unsafe fn pack_b21(input: &[u32], output: &mut [u8]) {
    let input = &input[..32];
    let output = &mut output[..84];
    store64(
        output,
        0,
        input[0] as u64
            | (input[1] as u64) << 21
            | (input[2] as u64) << 42
            | (input[3] as u64) << 63,
    );
    store64(
        output,
        8,
        (input[3] as u64) >> 1
            | (input[4] as u64) << 20
            | (input[5] as u64) << 41
            | (input[6] as u64) << 62,
    );
    store64(
        output,
        16,
        (input[6] as u64) >> 2
            | (input[7] as u64) << 19
            | (input[8] as u64) << 40
            | (input[9] as u64) << 61,
    );
    store64(
        output,
        24,
        (input[9] as u64) >> 3
            | (input[10] as u64) << 18
            | (input[11] as u64) << 39
            | (input[12] as u64) << 60,
    );
    store64(
        output,
        32,
        (input[12] as u64) >> 4
            | (input[13] as u64) << 17
            | (input[14] as u64) << 38
            | (input[15] as u64) << 59,
    );
    store64(
        output,
        40,
        (input[15] as u64) >> 5
            | (input[16] as u64) << 16
            | (input[17] as u64) << 37
            | (input[18] as u64) << 58,
    );
    store64(
        output,
        48,
        (input[18] as u64) >> 6
            | (input[19] as u64) << 15
            | (input[20] as u64) << 36
            | (input[21] as u64) << 57,
    );
    store64(
        output,
        56,
        (input[21] as u64) >> 7
            | (input[22] as u64) << 14
            | (input[23] as u64) << 35
            | (input[24] as u64) << 56,
    );
    store64(
        output,
        64,
        (input[24] as u64) >> 8
            | (input[25] as u64) << 13
            | (input[26] as u64) << 34
            | (input[27] as u64) << 55,
    );
    store64(
        output,
        72,
        (input[27] as u64) >> 9
            | (input[28] as u64) << 12
            | (input[29] as u64) << 33
            | (input[30] as u64) << 54,
    );
    store32(
        output,
        80,
        ((input[30] as u64) >> 10 | (input[31] as u64) << 11) as u32,
    );
}

#[inline(always)]
unsafe fn unpack_b21(input: &[u8], output: &mut [u32]) {
    let input = &input[..84];
    let output = &mut output[..32];
    output[0] = (load64(input, 0) & ((1u64 << 21) - 1)) as u32;
    output[1] = ((load64(input, 0) >> 21) & ((1u64 << 21) - 1)) as u32;
    output[2] = ((load64(input, 0) >> 42) & ((1u64 << 21) - 1)) as u32;
    output[3] = (((load64(input, 0) >> 63) | (load64(input, 8) << 1)) & ((1u64 << 21) - 1)) as u32;
    output[4] = ((load64(input, 8) >> 20) & ((1u64 << 21) - 1)) as u32;
    output[5] = ((load64(input, 8) >> 41) & ((1u64 << 21) - 1)) as u32;
    output[6] = (((load64(input, 8) >> 62) | (load64(input, 16) << 2)) & ((1u64 << 21) - 1)) as u32;
    output[7] = ((load64(input, 16) >> 19) & ((1u64 << 21) - 1)) as u32;
    output[8] = ((load64(input, 16) >> 40) & ((1u64 << 21) - 1)) as u32;
    output[9] =
        (((load64(input, 16) >> 61) | (load64(input, 24) << 3)) & ((1u64 << 21) - 1)) as u32;
    output[10] = ((load64(input, 24) >> 18) & ((1u64 << 21) - 1)) as u32;
    output[11] = ((load64(input, 24) >> 39) & ((1u64 << 21) - 1)) as u32;
    output[12] =
        (((load64(input, 24) >> 60) | (load64(input, 32) << 4)) & ((1u64 << 21) - 1)) as u32;
    output[13] = ((load64(input, 32) >> 17) & ((1u64 << 21) - 1)) as u32;
    output[14] = ((load64(input, 32) >> 38) & ((1u64 << 21) - 1)) as u32;
    output[15] =
        (((load64(input, 32) >> 59) | (load64(input, 40) << 5)) & ((1u64 << 21) - 1)) as u32;
    output[16] = ((load64(input, 40) >> 16) & ((1u64 << 21) - 1)) as u32;
    output[17] = ((load64(input, 40) >> 37) & ((1u64 << 21) - 1)) as u32;
    output[18] =
        (((load64(input, 40) >> 58) | (load64(input, 48) << 6)) & ((1u64 << 21) - 1)) as u32;
    output[19] = ((load64(input, 48) >> 15) & ((1u64 << 21) - 1)) as u32;
    output[20] = ((load64(input, 48) >> 36) & ((1u64 << 21) - 1)) as u32;
    output[21] =
        (((load64(input, 48) >> 57) | (load64(input, 56) << 7)) & ((1u64 << 21) - 1)) as u32;
    output[22] = ((load64(input, 56) >> 14) & ((1u64 << 21) - 1)) as u32;
    output[23] = ((load64(input, 56) >> 35) & ((1u64 << 21) - 1)) as u32;
    output[24] =
        (((load64(input, 56) >> 56) | (load64(input, 64) << 8)) & ((1u64 << 21) - 1)) as u32;
    output[25] = ((load64(input, 64) >> 13) & ((1u64 << 21) - 1)) as u32;
    output[26] = ((load64(input, 64) >> 34) & ((1u64 << 21) - 1)) as u32;
    output[27] =
        (((load64(input, 64) >> 55) | (load64(input, 72) << 9)) & ((1u64 << 21) - 1)) as u32;
    output[28] = ((load64(input, 72) >> 12) & ((1u64 << 21) - 1)) as u32;
    output[29] = ((load64(input, 72) >> 33) & ((1u64 << 21) - 1)) as u32;
    output[30] =
        (((load64(input, 72) >> 54) | (load32(input, 80) << 10)) & ((1u64 << 21) - 1)) as u32;
    output[31] = ((load32(input, 80) >> 11) & ((1u64 << 21) - 1)) as u32;
}

#[inline(always)]
unsafe fn pack_b22(input: &[u32], output: &mut [u8]) {
    let input = &input[..32];
    let output = &mut output[..88];
    store64(
        output,
        0,
        input[0] as u64 | (input[1] as u64) << 22 | (input[2] as u64) << 44,
    );
    store64(
        output,
        8,
        (input[2] as u64) >> 20
            | (input[3] as u64) << 2
            | (input[4] as u64) << 24
            | (input[5] as u64) << 46,
    );
    store64(
        output,
        16,
        (input[5] as u64) >> 18
            | (input[6] as u64) << 4
            | (input[7] as u64) << 26
            | (input[8] as u64) << 48,
    );
    store64(
        output,
        24,
        (input[8] as u64) >> 16
            | (input[9] as u64) << 6
            | (input[10] as u64) << 28
            | (input[11] as u64) << 50,
    );
    store64(
        output,
        32,
        (input[11] as u64) >> 14
            | (input[12] as u64) << 8
            | (input[13] as u64) << 30
            | (input[14] as u64) << 52,
    );
    store64(
        output,
        40,
        (input[14] as u64) >> 12
            | (input[15] as u64) << 10
            | (input[16] as u64) << 32
            | (input[17] as u64) << 54,
    );
    store64(
        output,
        48,
        (input[17] as u64) >> 10
            | (input[18] as u64) << 12
            | (input[19] as u64) << 34
            | (input[20] as u64) << 56,
    );
    store64(
        output,
        56,
        (input[20] as u64) >> 8
            | (input[21] as u64) << 14
            | (input[22] as u64) << 36
            | (input[23] as u64) << 58,
    );
    store64(
        output,
        64,
        (input[23] as u64) >> 6
            | (input[24] as u64) << 16
            | (input[25] as u64) << 38
            | (input[26] as u64) << 60,
    );
    store64(
        output,
        72,
        (input[26] as u64) >> 4
            | (input[27] as u64) << 18
            | (input[28] as u64) << 40
            | (input[29] as u64) << 62,
    );
    store64(
        output,
        80,
        (input[29] as u64) >> 2 | (input[30] as u64) << 20 | (input[31] as u64) << 42,
    );
}

#[inline(always)]
unsafe fn unpack_b22(input: &[u8], output: &mut [u32]) {
    let input = &input[..88];
    let output = &mut output[..32];
    output[0] = (load64(input, 0) & ((1u64 << 22) - 1)) as u32;
    output[1] = ((load64(input, 0) >> 22) & ((1u64 << 22) - 1)) as u32;
    output[2] = (((load64(input, 0) >> 44) | (load64(input, 8) << 20)) & ((1u64 << 22) - 1)) as u32;
    output[3] = ((load64(input, 8) >> 2) & ((1u64 << 22) - 1)) as u32;
    output[4] = ((load64(input, 8) >> 24) & ((1u64 << 22) - 1)) as u32;
    output[5] =
        (((load64(input, 8) >> 46) | (load64(input, 16) << 18)) & ((1u64 << 22) - 1)) as u32;
    output[6] = ((load64(input, 16) >> 4) & ((1u64 << 22) - 1)) as u32;
    output[7] = ((load64(input, 16) >> 26) & ((1u64 << 22) - 1)) as u32;
    output[8] =
        (((load64(input, 16) >> 48) | (load64(input, 24) << 16)) & ((1u64 << 22) - 1)) as u32;
    output[9] = ((load64(input, 24) >> 6) & ((1u64 << 22) - 1)) as u32;
    output[10] = ((load64(input, 24) >> 28) & ((1u64 << 22) - 1)) as u32;
    output[11] =
        (((load64(input, 24) >> 50) | (load64(input, 32) << 14)) & ((1u64 << 22) - 1)) as u32;
    output[12] = ((load64(input, 32) >> 8) & ((1u64 << 22) - 1)) as u32;
    output[13] = ((load64(input, 32) >> 30) & ((1u64 << 22) - 1)) as u32;
    output[14] =
        (((load64(input, 32) >> 52) | (load64(input, 40) << 12)) & ((1u64 << 22) - 1)) as u32;
    output[15] = ((load64(input, 40) >> 10) & ((1u64 << 22) - 1)) as u32;
    output[16] = ((load64(input, 40) >> 32) & ((1u64 << 22) - 1)) as u32;
    output[17] =
        (((load64(input, 40) >> 54) | (load64(input, 48) << 10)) & ((1u64 << 22) - 1)) as u32;
    output[18] = ((load64(input, 48) >> 12) & ((1u64 << 22) - 1)) as u32;
    output[19] = ((load64(input, 48) >> 34) & ((1u64 << 22) - 1)) as u32;
    output[20] =
        (((load64(input, 48) >> 56) | (load64(input, 56) << 8)) & ((1u64 << 22) - 1)) as u32;
    output[21] = ((load64(input, 56) >> 14) & ((1u64 << 22) - 1)) as u32;
    output[22] = ((load64(input, 56) >> 36) & ((1u64 << 22) - 1)) as u32;
    output[23] =
        (((load64(input, 56) >> 58) | (load64(input, 64) << 6)) & ((1u64 << 22) - 1)) as u32;
    output[24] = ((load64(input, 64) >> 16) & ((1u64 << 22) - 1)) as u32;
    output[25] = ((load64(input, 64) >> 38) & ((1u64 << 22) - 1)) as u32;
    output[26] =
        (((load64(input, 64) >> 60) | (load64(input, 72) << 4)) & ((1u64 << 22) - 1)) as u32;
    output[27] = ((load64(input, 72) >> 18) & ((1u64 << 22) - 1)) as u32;
    output[28] = ((load64(input, 72) >> 40) & ((1u64 << 22) - 1)) as u32;
    output[29] =
        (((load64(input, 72) >> 62) | (load64(input, 80) << 2)) & ((1u64 << 22) - 1)) as u32;
    output[30] = ((load64(input, 80) >> 20) & ((1u64 << 22) - 1)) as u32;
    output[31] = ((load64(input, 80) >> 42) & ((1u64 << 22) - 1)) as u32;
}

#[inline(always)]
unsafe fn pack_b23(input: &[u32], output: &mut [u8]) {
    let input = &input[..32];
    let output = &mut output[..92];
    store64(
        output,
        0,
        input[0] as u64 | (input[1] as u64) << 23 | (input[2] as u64) << 46,
    );
    store64(
        output,
        8,
        (input[2] as u64) >> 18
            | (input[3] as u64) << 5
            | (input[4] as u64) << 28
            | (input[5] as u64) << 51,
    );
    store64(
        output,
        16,
        (input[5] as u64) >> 13
            | (input[6] as u64) << 10
            | (input[7] as u64) << 33
            | (input[8] as u64) << 56,
    );
    store64(
        output,
        24,
        (input[8] as u64) >> 8
            | (input[9] as u64) << 15
            | (input[10] as u64) << 38
            | (input[11] as u64) << 61,
    );
    store64(
        output,
        32,
        (input[11] as u64) >> 3 | (input[12] as u64) << 20 | (input[13] as u64) << 43,
    );
    store64(
        output,
        40,
        (input[13] as u64) >> 21
            | (input[14] as u64) << 2
            | (input[15] as u64) << 25
            | (input[16] as u64) << 48,
    );
    store64(
        output,
        48,
        (input[16] as u64) >> 16
            | (input[17] as u64) << 7
            | (input[18] as u64) << 30
            | (input[19] as u64) << 53,
    );
    store64(
        output,
        56,
        (input[19] as u64) >> 11
            | (input[20] as u64) << 12
            | (input[21] as u64) << 35
            | (input[22] as u64) << 58,
    );
    store64(
        output,
        64,
        (input[22] as u64) >> 6
            | (input[23] as u64) << 17
            | (input[24] as u64) << 40
            | (input[25] as u64) << 63,
    );
    store64(
        output,
        72,
        (input[25] as u64) >> 1 | (input[26] as u64) << 22 | (input[27] as u64) << 45,
    );
    store64(
        output,
        80,
        (input[27] as u64) >> 19
            | (input[28] as u64) << 4
            | (input[29] as u64) << 27
            | (input[30] as u64) << 50,
    );
    store32(
        output,
        88,
        ((input[30] as u64) >> 14 | (input[31] as u64) << 9) as u32,
    );
}

#[inline(always)]
unsafe fn unpack_b23(input: &[u8], output: &mut [u32]) {
    let input = &input[..92];
    let output = &mut output[..32];
    output[0] = (load64(input, 0) & ((1u64 << 23) - 1)) as u32;
    output[1] = ((load64(input, 0) >> 23) & ((1u64 << 23) - 1)) as u32;
    output[2] = (((load64(input, 0) >> 46) | (load64(input, 8) << 18)) & ((1u64 << 23) - 1)) as u32;
    output[3] = ((load64(input, 8) >> 5) & ((1u64 << 23) - 1)) as u32;
    output[4] = ((load64(input, 8) >> 28) & ((1u64 << 23) - 1)) as u32;
    output[5] =
        (((load64(input, 8) >> 51) | (load64(input, 16) << 13)) & ((1u64 << 23) - 1)) as u32;
    output[6] = ((load64(input, 16) >> 10) & ((1u64 << 23) - 1)) as u32;
    output[7] = ((load64(input, 16) >> 33) & ((1u64 << 23) - 1)) as u32;
    output[8] =
        (((load64(input, 16) >> 56) | (load64(input, 24) << 8)) & ((1u64 << 23) - 1)) as u32;
    output[9] = ((load64(input, 24) >> 15) & ((1u64 << 23) - 1)) as u32;
    output[10] = ((load64(input, 24) >> 38) & ((1u64 << 23) - 1)) as u32;
    output[11] =
        (((load64(input, 24) >> 61) | (load64(input, 32) << 3)) & ((1u64 << 23) - 1)) as u32;
    output[12] = ((load64(input, 32) >> 20) & ((1u64 << 23) - 1)) as u32;
    output[13] =
        (((load64(input, 32) >> 43) | (load64(input, 40) << 21)) & ((1u64 << 23) - 1)) as u32;
    output[14] = ((load64(input, 40) >> 2) & ((1u64 << 23) - 1)) as u32;
    output[15] = ((load64(input, 40) >> 25) & ((1u64 << 23) - 1)) as u32;
    output[16] =
        (((load64(input, 40) >> 48) | (load64(input, 48) << 16)) & ((1u64 << 23) - 1)) as u32;
    output[17] = ((load64(input, 48) >> 7) & ((1u64 << 23) - 1)) as u32;
    output[18] = ((load64(input, 48) >> 30) & ((1u64 << 23) - 1)) as u32;
    output[19] =
        (((load64(input, 48) >> 53) | (load64(input, 56) << 11)) & ((1u64 << 23) - 1)) as u32;
    output[20] = ((load64(input, 56) >> 12) & ((1u64 << 23) - 1)) as u32;
    output[21] = ((load64(input, 56) >> 35) & ((1u64 << 23) - 1)) as u32;
    output[22] =
        (((load64(input, 56) >> 58) | (load64(input, 64) << 6)) & ((1u64 << 23) - 1)) as u32;
    output[23] = ((load64(input, 64) >> 17) & ((1u64 << 23) - 1)) as u32;
    output[24] = ((load64(input, 64) >> 40) & ((1u64 << 23) - 1)) as u32;
    output[25] =
        (((load64(input, 64) >> 63) | (load64(input, 72) << 1)) & ((1u64 << 23) - 1)) as u32;
    output[26] = ((load64(input, 72) >> 22) & ((1u64 << 23) - 1)) as u32;
    output[27] =
        (((load64(input, 72) >> 45) | (load64(input, 80) << 19)) & ((1u64 << 23) - 1)) as u32;
    output[28] = ((load64(input, 80) >> 4) & ((1u64 << 23) - 1)) as u32;
    output[29] = ((load64(input, 80) >> 27) & ((1u64 << 23) - 1)) as u32;
    output[30] =
        (((load64(input, 80) >> 50) | (load32(input, 88) << 14)) & ((1u64 << 23) - 1)) as u32;
    output[31] = ((load32(input, 88) >> 9) & ((1u64 << 23) - 1)) as u32;
}

#[inline(always)]
unsafe fn pack_b24(input: &[u32], output: &mut [u8]) {
    let input = &input[..32];
    let output = &mut output[..96];
    store64(
        output,
        0,
        input[0] as u64 | (input[1] as u64) << 24 | (input[2] as u64) << 48,
    );
    store64(
        output,
        8,
        (input[2] as u64) >> 16
            | (input[3] as u64) << 8
            | (input[4] as u64) << 32
            | (input[5] as u64) << 56,
    );
    store64(
        output,
        16,
        (input[5] as u64) >> 8 | (input[6] as u64) << 16 | (input[7] as u64) << 40,
    );
    store64(
        output,
        24,
        input[8] as u64 | (input[9] as u64) << 24 | (input[10] as u64) << 48,
    );
    store64(
        output,
        32,
        (input[10] as u64) >> 16
            | (input[11] as u64) << 8
            | (input[12] as u64) << 32
            | (input[13] as u64) << 56,
    );
    store64(
        output,
        40,
        (input[13] as u64) >> 8 | (input[14] as u64) << 16 | (input[15] as u64) << 40,
    );
    store64(
        output,
        48,
        input[16] as u64 | (input[17] as u64) << 24 | (input[18] as u64) << 48,
    );
    store64(
        output,
        56,
        (input[18] as u64) >> 16
            | (input[19] as u64) << 8
            | (input[20] as u64) << 32
            | (input[21] as u64) << 56,
    );
    store64(
        output,
        64,
        (input[21] as u64) >> 8 | (input[22] as u64) << 16 | (input[23] as u64) << 40,
    );
    store64(
        output,
        72,
        input[24] as u64 | (input[25] as u64) << 24 | (input[26] as u64) << 48,
    );
    store64(
        output,
        80,
        (input[26] as u64) >> 16
            | (input[27] as u64) << 8
            | (input[28] as u64) << 32
            | (input[29] as u64) << 56,
    );
    store64(
        output,
        88,
        (input[29] as u64) >> 8 | (input[30] as u64) << 16 | (input[31] as u64) << 40,
    );
}

#[inline(always)]
unsafe fn unpack_b24(input: &[u8], output: &mut [u32]) {
    let input = &input[..96];
    let output = &mut output[..32];
    output[0] = (load64(input, 0) & ((1u64 << 24) - 1)) as u32;
    output[1] = ((load64(input, 0) >> 24) & ((1u64 << 24) - 1)) as u32;
    output[2] = (((load64(input, 0) >> 48) | (load64(input, 8) << 16)) & ((1u64 << 24) - 1)) as u32;
    output[3] = ((load64(input, 8) >> 8) & ((1u64 << 24) - 1)) as u32;
    output[4] = ((load64(input, 8) >> 32) & ((1u64 << 24) - 1)) as u32;
    output[5] = (((load64(input, 8) >> 56) | (load64(input, 16) << 8)) & ((1u64 << 24) - 1)) as u32;
    output[6] = ((load64(input, 16) >> 16) & ((1u64 << 24) - 1)) as u32;
    output[7] = ((load64(input, 16) >> 40) & ((1u64 << 24) - 1)) as u32;
    output[8] = (load64(input, 24) & ((1u64 << 24) - 1)) as u32;
    output[9] = ((load64(input, 24) >> 24) & ((1u64 << 24) - 1)) as u32;
    output[10] =
        (((load64(input, 24) >> 48) | (load64(input, 32) << 16)) & ((1u64 << 24) - 1)) as u32;
    output[11] = ((load64(input, 32) >> 8) & ((1u64 << 24) - 1)) as u32;
    output[12] = ((load64(input, 32) >> 32) & ((1u64 << 24) - 1)) as u32;
    output[13] =
        (((load64(input, 32) >> 56) | (load64(input, 40) << 8)) & ((1u64 << 24) - 1)) as u32;
    output[14] = ((load64(input, 40) >> 16) & ((1u64 << 24) - 1)) as u32;
    output[15] = ((load64(input, 40) >> 40) & ((1u64 << 24) - 1)) as u32;
    output[16] = (load64(input, 48) & ((1u64 << 24) - 1)) as u32;
    output[17] = ((load64(input, 48) >> 24) & ((1u64 << 24) - 1)) as u32;
    output[18] =
        (((load64(input, 48) >> 48) | (load64(input, 56) << 16)) & ((1u64 << 24) - 1)) as u32;
    output[19] = ((load64(input, 56) >> 8) & ((1u64 << 24) - 1)) as u32;
    output[20] = ((load64(input, 56) >> 32) & ((1u64 << 24) - 1)) as u32;
    output[21] =
        (((load64(input, 56) >> 56) | (load64(input, 64) << 8)) & ((1u64 << 24) - 1)) as u32;
    output[22] = ((load64(input, 64) >> 16) & ((1u64 << 24) - 1)) as u32;
    output[23] = ((load64(input, 64) >> 40) & ((1u64 << 24) - 1)) as u32;
    output[24] = (load64(input, 72) & ((1u64 << 24) - 1)) as u32;
    output[25] = ((load64(input, 72) >> 24) & ((1u64 << 24) - 1)) as u32;
    output[26] =
        (((load64(input, 72) >> 48) | (load64(input, 80) << 16)) & ((1u64 << 24) - 1)) as u32;
    output[27] = ((load64(input, 80) >> 8) & ((1u64 << 24) - 1)) as u32;
    output[28] = ((load64(input, 80) >> 32) & ((1u64 << 24) - 1)) as u32;
    output[29] =
        (((load64(input, 80) >> 56) | (load64(input, 88) << 8)) & ((1u64 << 24) - 1)) as u32;
    output[30] = ((load64(input, 88) >> 16) & ((1u64 << 24) - 1)) as u32;
    output[31] = ((load64(input, 88) >> 40) & ((1u64 << 24) - 1)) as u32;
}

#[inline(always)]
unsafe fn pack_b25(input: &[u32], output: &mut [u8]) {
    let input = &input[..32];
    let output = &mut output[..100];
    store64(
        output,
        0,
        input[0] as u64 | (input[1] as u64) << 25 | (input[2] as u64) << 50,
    );
    store64(
        output,
        8,
        (input[2] as u64) >> 14
            | (input[3] as u64) << 11
            | (input[4] as u64) << 36
            | (input[5] as u64) << 61,
    );
    store64(
        output,
        16,
        (input[5] as u64) >> 3 | (input[6] as u64) << 22 | (input[7] as u64) << 47,
    );
    store64(
        output,
        24,
        (input[7] as u64) >> 17
            | (input[8] as u64) << 8
            | (input[9] as u64) << 33
            | (input[10] as u64) << 58,
    );
    store64(
        output,
        32,
        (input[10] as u64) >> 6 | (input[11] as u64) << 19 | (input[12] as u64) << 44,
    );
    store64(
        output,
        40,
        (input[12] as u64) >> 20
            | (input[13] as u64) << 5
            | (input[14] as u64) << 30
            | (input[15] as u64) << 55,
    );
    store64(
        output,
        48,
        (input[15] as u64) >> 9 | (input[16] as u64) << 16 | (input[17] as u64) << 41,
    );
    store64(
        output,
        56,
        (input[17] as u64) >> 23
            | (input[18] as u64) << 2
            | (input[19] as u64) << 27
            | (input[20] as u64) << 52,
    );
    store64(
        output,
        64,
        (input[20] as u64) >> 12
            | (input[21] as u64) << 13
            | (input[22] as u64) << 38
            | (input[23] as u64) << 63,
    );
    store64(
        output,
        72,
        (input[23] as u64) >> 1 | (input[24] as u64) << 24 | (input[25] as u64) << 49,
    );
    store64(
        output,
        80,
        (input[25] as u64) >> 15
            | (input[26] as u64) << 10
            | (input[27] as u64) << 35
            | (input[28] as u64) << 60,
    );
    store64(
        output,
        88,
        (input[28] as u64) >> 4 | (input[29] as u64) << 21 | (input[30] as u64) << 46,
    );
    store32(
        output,
        96,
        ((input[30] as u64) >> 18 | (input[31] as u64) << 7) as u32,
    );
}

#[inline(always)]
unsafe fn unpack_b25(input: &[u8], output: &mut [u32]) {
    let input = &input[..100];
    let output = &mut output[..32];
    output[0] = (load64(input, 0) & ((1u64 << 25) - 1)) as u32;
    output[1] = ((load64(input, 0) >> 25) & ((1u64 << 25) - 1)) as u32;
    output[2] = (((load64(input, 0) >> 50) | (load64(input, 8) << 14)) & ((1u64 << 25) - 1)) as u32;
    output[3] = ((load64(input, 8) >> 11) & ((1u64 << 25) - 1)) as u32;
    output[4] = ((load64(input, 8) >> 36) & ((1u64 << 25) - 1)) as u32;
    output[5] = (((load64(input, 8) >> 61) | (load64(input, 16) << 3)) & ((1u64 << 25) - 1)) as u32;
    output[6] = ((load64(input, 16) >> 22) & ((1u64 << 25) - 1)) as u32;
    output[7] =
        (((load64(input, 16) >> 47) | (load64(input, 24) << 17)) & ((1u64 << 25) - 1)) as u32;
    output[8] = ((load64(input, 24) >> 8) & ((1u64 << 25) - 1)) as u32;
    output[9] = ((load64(input, 24) >> 33) & ((1u64 << 25) - 1)) as u32;
    output[10] =
        (((load64(input, 24) >> 58) | (load64(input, 32) << 6)) & ((1u64 << 25) - 1)) as u32;
    output[11] = ((load64(input, 32) >> 19) & ((1u64 << 25) - 1)) as u32;
    output[12] =
        (((load64(input, 32) >> 44) | (load64(input, 40) << 20)) & ((1u64 << 25) - 1)) as u32;
    output[13] = ((load64(input, 40) >> 5) & ((1u64 << 25) - 1)) as u32;
    output[14] = ((load64(input, 40) >> 30) & ((1u64 << 25) - 1)) as u32;
    output[15] =
        (((load64(input, 40) >> 55) | (load64(input, 48) << 9)) & ((1u64 << 25) - 1)) as u32;
    output[16] = ((load64(input, 48) >> 16) & ((1u64 << 25) - 1)) as u32;
    output[17] =
        (((load64(input, 48) >> 41) | (load64(input, 56) << 23)) & ((1u64 << 25) - 1)) as u32;
    output[18] = ((load64(input, 56) >> 2) & ((1u64 << 25) - 1)) as u32;
    output[19] = ((load64(input, 56) >> 27) & ((1u64 << 25) - 1)) as u32;
    output[20] =
        (((load64(input, 56) >> 52) | (load64(input, 64) << 12)) & ((1u64 << 25) - 1)) as u32;
    output[21] = ((load64(input, 64) >> 13) & ((1u64 << 25) - 1)) as u32;
    output[22] = ((load64(input, 64) >> 38) & ((1u64 << 25) - 1)) as u32;
    output[23] =
        (((load64(input, 64) >> 63) | (load64(input, 72) << 1)) & ((1u64 << 25) - 1)) as u32;
    output[24] = ((load64(input, 72) >> 24) & ((1u64 << 25) - 1)) as u32;
    output[25] =
        (((load64(input, 72) >> 49) | (load64(input, 80) << 15)) & ((1u64 << 25) - 1)) as u32;
    output[26] = ((load64(input, 80) >> 10) & ((1u64 << 25) - 1)) as u32;
    output[27] = ((load64(input, 80) >> 35) & ((1u64 << 25) - 1)) as u32;
    output[28] =
        (((load64(input, 80) >> 60) | (load64(input, 88) << 4)) & ((1u64 << 25) - 1)) as u32;
    output[29] = ((load64(input, 88) >> 21) & ((1u64 << 25) - 1)) as u32;
    output[30] =
        (((load64(input, 88) >> 46) | (load32(input, 96) << 18)) & ((1u64 << 25) - 1)) as u32;
    output[31] = ((load32(input, 96) >> 7) & ((1u64 << 25) - 1)) as u32;
}

#[inline(always)]
unsafe fn pack_b26(input: &[u32], output: &mut [u8]) {
    let input = &input[..32];
    let output = &mut output[..104];
    store64(
        output,
        0,
        input[0] as u64 | (input[1] as u64) << 26 | (input[2] as u64) << 52,
    );
    store64(
        output,
        8,
        (input[2] as u64) >> 12 | (input[3] as u64) << 14 | (input[4] as u64) << 40,
    );
    store64(
        output,
        16,
        (input[4] as u64) >> 24
            | (input[5] as u64) << 2
            | (input[6] as u64) << 28
            | (input[7] as u64) << 54,
    );
    store64(
        output,
        24,
        (input[7] as u64) >> 10 | (input[8] as u64) << 16 | (input[9] as u64) << 42,
    );
    store64(
        output,
        32,
        (input[9] as u64) >> 22
            | (input[10] as u64) << 4
            | (input[11] as u64) << 30
            | (input[12] as u64) << 56,
    );
    store64(
        output,
        40,
        (input[12] as u64) >> 8 | (input[13] as u64) << 18 | (input[14] as u64) << 44,
    );
    store64(
        output,
        48,
        (input[14] as u64) >> 20
            | (input[15] as u64) << 6
            | (input[16] as u64) << 32
            | (input[17] as u64) << 58,
    );
    store64(
        output,
        56,
        (input[17] as u64) >> 6 | (input[18] as u64) << 20 | (input[19] as u64) << 46,
    );
    store64(
        output,
        64,
        (input[19] as u64) >> 18
            | (input[20] as u64) << 8
            | (input[21] as u64) << 34
            | (input[22] as u64) << 60,
    );
    store64(
        output,
        72,
        (input[22] as u64) >> 4 | (input[23] as u64) << 22 | (input[24] as u64) << 48,
    );
    store64(
        output,
        80,
        (input[24] as u64) >> 16
            | (input[25] as u64) << 10
            | (input[26] as u64) << 36
            | (input[27] as u64) << 62,
    );
    store64(
        output,
        88,
        (input[27] as u64) >> 2 | (input[28] as u64) << 24 | (input[29] as u64) << 50,
    );
    store64(
        output,
        96,
        (input[29] as u64) >> 14 | (input[30] as u64) << 12 | (input[31] as u64) << 38,
    );
}

#[inline(always)]
unsafe fn unpack_b26(input: &[u8], output: &mut [u32]) {
    let input = &input[..104];
    let output = &mut output[..32];
    output[0] = (load64(input, 0) & ((1u64 << 26) - 1)) as u32;
    output[1] = ((load64(input, 0) >> 26) & ((1u64 << 26) - 1)) as u32;
    output[2] = (((load64(input, 0) >> 52) | (load64(input, 8) << 12)) & ((1u64 << 26) - 1)) as u32;
    output[3] = ((load64(input, 8) >> 14) & ((1u64 << 26) - 1)) as u32;
    output[4] =
        (((load64(input, 8) >> 40) | (load64(input, 16) << 24)) & ((1u64 << 26) - 1)) as u32;
    output[5] = ((load64(input, 16) >> 2) & ((1u64 << 26) - 1)) as u32;
    output[6] = ((load64(input, 16) >> 28) & ((1u64 << 26) - 1)) as u32;
    output[7] =
        (((load64(input, 16) >> 54) | (load64(input, 24) << 10)) & ((1u64 << 26) - 1)) as u32;
    output[8] = ((load64(input, 24) >> 16) & ((1u64 << 26) - 1)) as u32;
    output[9] =
        (((load64(input, 24) >> 42) | (load64(input, 32) << 22)) & ((1u64 << 26) - 1)) as u32;
    output[10] = ((load64(input, 32) >> 4) & ((1u64 << 26) - 1)) as u32;
    output[11] = ((load64(input, 32) >> 30) & ((1u64 << 26) - 1)) as u32;
    output[12] =
        (((load64(input, 32) >> 56) | (load64(input, 40) << 8)) & ((1u64 << 26) - 1)) as u32;
    output[13] = ((load64(input, 40) >> 18) & ((1u64 << 26) - 1)) as u32;
    output[14] =
        (((load64(input, 40) >> 44) | (load64(input, 48) << 20)) & ((1u64 << 26) - 1)) as u32;
    output[15] = ((load64(input, 48) >> 6) & ((1u64 << 26) - 1)) as u32;
    output[16] = ((load64(input, 48) >> 32) & ((1u64 << 26) - 1)) as u32;
    output[17] =
        (((load64(input, 48) >> 58) | (load64(input, 56) << 6)) & ((1u64 << 26) - 1)) as u32;
    output[18] = ((load64(input, 56) >> 20) & ((1u64 << 26) - 1)) as u32;
    output[19] =
        (((load64(input, 56) >> 46) | (load64(input, 64) << 18)) & ((1u64 << 26) - 1)) as u32;
    output[20] = ((load64(input, 64) >> 8) & ((1u64 << 26) - 1)) as u32;
    output[21] = ((load64(input, 64) >> 34) & ((1u64 << 26) - 1)) as u32;
    output[22] =
        (((load64(input, 64) >> 60) | (load64(input, 72) << 4)) & ((1u64 << 26) - 1)) as u32;
    output[23] = ((load64(input, 72) >> 22) & ((1u64 << 26) - 1)) as u32;
    output[24] =
        (((load64(input, 72) >> 48) | (load64(input, 80) << 16)) & ((1u64 << 26) - 1)) as u32;
    output[25] = ((load64(input, 80) >> 10) & ((1u64 << 26) - 1)) as u32;
    output[26] = ((load64(input, 80) >> 36) & ((1u64 << 26) - 1)) as u32;
    output[27] =
        (((load64(input, 80) >> 62) | (load64(input, 88) << 2)) & ((1u64 << 26) - 1)) as u32;
    output[28] = ((load64(input, 88) >> 24) & ((1u64 << 26) - 1)) as u32;
    output[29] =
        (((load64(input, 88) >> 50) | (load64(input, 96) << 14)) & ((1u64 << 26) - 1)) as u32;
    output[30] = ((load64(input, 96) >> 12) & ((1u64 << 26) - 1)) as u32;
    output[31] = ((load64(input, 96) >> 38) & ((1u64 << 26) - 1)) as u32;
}

#[inline(always)]
unsafe fn pack_b27(input: &[u32], output: &mut [u8]) {
    let input = &input[..32];
    let output = &mut output[..108];
    store64(
        output,
        0,
        input[0] as u64 | (input[1] as u64) << 27 | (input[2] as u64) << 54,
    );
    store64(
        output,
        8,
        (input[2] as u64) >> 10 | (input[3] as u64) << 17 | (input[4] as u64) << 44,
    );
    store64(
        output,
        16,
        (input[4] as u64) >> 20
            | (input[5] as u64) << 7
            | (input[6] as u64) << 34
            | (input[7] as u64) << 61,
    );
    store64(
        output,
        24,
        (input[7] as u64) >> 3 | (input[8] as u64) << 24 | (input[9] as u64) << 51,
    );
    store64(
        output,
        32,
        (input[9] as u64) >> 13 | (input[10] as u64) << 14 | (input[11] as u64) << 41,
    );
    store64(
        output,
        40,
        (input[11] as u64) >> 23
            | (input[12] as u64) << 4
            | (input[13] as u64) << 31
            | (input[14] as u64) << 58,
    );
    store64(
        output,
        48,
        (input[14] as u64) >> 6 | (input[15] as u64) << 21 | (input[16] as u64) << 48,
    );
    store64(
        output,
        56,
        (input[16] as u64) >> 16 | (input[17] as u64) << 11 | (input[18] as u64) << 38,
    );
    store64(
        output,
        64,
        (input[18] as u64) >> 26
            | (input[19] as u64) << 1
            | (input[20] as u64) << 28
            | (input[21] as u64) << 55,
    );
    store64(
        output,
        72,
        (input[21] as u64) >> 9 | (input[22] as u64) << 18 | (input[23] as u64) << 45,
    );
    store64(
        output,
        80,
        (input[23] as u64) >> 19
            | (input[24] as u64) << 8
            | (input[25] as u64) << 35
            | (input[26] as u64) << 62,
    );
    store64(
        output,
        88,
        (input[26] as u64) >> 2 | (input[27] as u64) << 25 | (input[28] as u64) << 52,
    );
    store64(
        output,
        96,
        (input[28] as u64) >> 12 | (input[29] as u64) << 15 | (input[30] as u64) << 42,
    );
    store32(
        output,
        104,
        ((input[30] as u64) >> 22 | (input[31] as u64) << 5) as u32,
    );
}

#[inline(always)]
unsafe fn unpack_b27(input: &[u8], output: &mut [u32]) {
    let input = &input[..108];
    let output = &mut output[..32];
    output[0] = (load64(input, 0) & ((1u64 << 27) - 1)) as u32;
    output[1] = ((load64(input, 0) >> 27) & ((1u64 << 27) - 1)) as u32;
    output[2] = (((load64(input, 0) >> 54) | (load64(input, 8) << 10)) & ((1u64 << 27) - 1)) as u32;
    output[3] = ((load64(input, 8) >> 17) & ((1u64 << 27) - 1)) as u32;
    output[4] =
        (((load64(input, 8) >> 44) | (load64(input, 16) << 20)) & ((1u64 << 27) - 1)) as u32;
    output[5] = ((load64(input, 16) >> 7) & ((1u64 << 27) - 1)) as u32;
    output[6] = ((load64(input, 16) >> 34) & ((1u64 << 27) - 1)) as u32;
    output[7] =
        (((load64(input, 16) >> 61) | (load64(input, 24) << 3)) & ((1u64 << 27) - 1)) as u32;
    output[8] = ((load64(input, 24) >> 24) & ((1u64 << 27) - 1)) as u32;
    output[9] =
        (((load64(input, 24) >> 51) | (load64(input, 32) << 13)) & ((1u64 << 27) - 1)) as u32;
    output[10] = ((load64(input, 32) >> 14) & ((1u64 << 27) - 1)) as u32;
    output[11] =
        (((load64(input, 32) >> 41) | (load64(input, 40) << 23)) & ((1u64 << 27) - 1)) as u32;
    output[12] = ((load64(input, 40) >> 4) & ((1u64 << 27) - 1)) as u32;
    output[13] = ((load64(input, 40) >> 31) & ((1u64 << 27) - 1)) as u32;
    output[14] =
        (((load64(input, 40) >> 58) | (load64(input, 48) << 6)) & ((1u64 << 27) - 1)) as u32;
    output[15] = ((load64(input, 48) >> 21) & ((1u64 << 27) - 1)) as u32;
    output[16] =
        (((load64(input, 48) >> 48) | (load64(input, 56) << 16)) & ((1u64 << 27) - 1)) as u32;
    output[17] = ((load64(input, 56) >> 11) & ((1u64 << 27) - 1)) as u32;
    output[18] =
        (((load64(input, 56) >> 38) | (load64(input, 64) << 26)) & ((1u64 << 27) - 1)) as u32;
    output[19] = ((load64(input, 64) >> 1) & ((1u64 << 27) - 1)) as u32;
    output[20] = ((load64(input, 64) >> 28) & ((1u64 << 27) - 1)) as u32;
    output[21] =
        (((load64(input, 64) >> 55) | (load64(input, 72) << 9)) & ((1u64 << 27) - 1)) as u32;
    output[22] = ((load64(input, 72) >> 18) & ((1u64 << 27) - 1)) as u32;
    output[23] =
        (((load64(input, 72) >> 45) | (load64(input, 80) << 19)) & ((1u64 << 27) - 1)) as u32;
    output[24] = ((load64(input, 80) >> 8) & ((1u64 << 27) - 1)) as u32;
    output[25] = ((load64(input, 80) >> 35) & ((1u64 << 27) - 1)) as u32;
    output[26] =
        (((load64(input, 80) >> 62) | (load64(input, 88) << 2)) & ((1u64 << 27) - 1)) as u32;
    output[27] = ((load64(input, 88) >> 25) & ((1u64 << 27) - 1)) as u32;
    output[28] =
        (((load64(input, 88) >> 52) | (load64(input, 96) << 12)) & ((1u64 << 27) - 1)) as u32;
    output[29] = ((load64(input, 96) >> 15) & ((1u64 << 27) - 1)) as u32;
    output[30] =
        (((load64(input, 96) >> 42) | (load32(input, 104) << 22)) & ((1u64 << 27) - 1)) as u32;
    output[31] = ((load32(input, 104) >> 5) & ((1u64 << 27) - 1)) as u32;
}

#[inline(always)]
unsafe fn pack_b28(input: &[u32], output: &mut [u8]) {
    let input = &input[..32];
    let output = &mut output[..112];
    store64(
        output,
        0,
        input[0] as u64 | (input[1] as u64) << 28 | (input[2] as u64) << 56,
    );
    store64(
        output,
        8,
        (input[2] as u64) >> 8 | (input[3] as u64) << 20 | (input[4] as u64) << 48,
    );
    store64(
        output,
        16,
        (input[4] as u64) >> 16 | (input[5] as u64) << 12 | (input[6] as u64) << 40,
    );
    store64(
        output,
        24,
        (input[6] as u64) >> 24
            | (input[7] as u64) << 4
            | (input[8] as u64) << 32
            | (input[9] as u64) << 60,
    );
    store64(
        output,
        32,
        (input[9] as u64) >> 4 | (input[10] as u64) << 24 | (input[11] as u64) << 52,
    );
    store64(
        output,
        40,
        (input[11] as u64) >> 12 | (input[12] as u64) << 16 | (input[13] as u64) << 44,
    );
    store64(
        output,
        48,
        (input[13] as u64) >> 20 | (input[14] as u64) << 8 | (input[15] as u64) << 36,
    );
    store64(
        output,
        56,
        input[16] as u64 | (input[17] as u64) << 28 | (input[18] as u64) << 56,
    );
    store64(
        output,
        64,
        (input[18] as u64) >> 8 | (input[19] as u64) << 20 | (input[20] as u64) << 48,
    );
    store64(
        output,
        72,
        (input[20] as u64) >> 16 | (input[21] as u64) << 12 | (input[22] as u64) << 40,
    );
    store64(
        output,
        80,
        (input[22] as u64) >> 24
            | (input[23] as u64) << 4
            | (input[24] as u64) << 32
            | (input[25] as u64) << 60,
    );
    store64(
        output,
        88,
        (input[25] as u64) >> 4 | (input[26] as u64) << 24 | (input[27] as u64) << 52,
    );
    store64(
        output,
        96,
        (input[27] as u64) >> 12 | (input[28] as u64) << 16 | (input[29] as u64) << 44,
    );
    store64(
        output,
        104,
        (input[29] as u64) >> 20 | (input[30] as u64) << 8 | (input[31] as u64) << 36,
    );
}

#[inline(always)]
unsafe fn unpack_b28(input: &[u8], output: &mut [u32]) {
    let input = &input[..112];
    let output = &mut output[..32];
    output[0] = (load64(input, 0) & ((1u64 << 28) - 1)) as u32;
    output[1] = ((load64(input, 0) >> 28) & ((1u64 << 28) - 1)) as u32;
    output[2] = (((load64(input, 0) >> 56) | (load64(input, 8) << 8)) & ((1u64 << 28) - 1)) as u32;
    output[3] = ((load64(input, 8) >> 20) & ((1u64 << 28) - 1)) as u32;
    output[4] =
        (((load64(input, 8) >> 48) | (load64(input, 16) << 16)) & ((1u64 << 28) - 1)) as u32;
    output[5] = ((load64(input, 16) >> 12) & ((1u64 << 28) - 1)) as u32;
    output[6] =
        (((load64(input, 16) >> 40) | (load64(input, 24) << 24)) & ((1u64 << 28) - 1)) as u32;
    output[7] = ((load64(input, 24) >> 4) & ((1u64 << 28) - 1)) as u32;
    output[8] = ((load64(input, 24) >> 32) & ((1u64 << 28) - 1)) as u32;
    output[9] =
        (((load64(input, 24) >> 60) | (load64(input, 32) << 4)) & ((1u64 << 28) - 1)) as u32;
    output[10] = ((load64(input, 32) >> 24) & ((1u64 << 28) - 1)) as u32;
    output[11] =
        (((load64(input, 32) >> 52) | (load64(input, 40) << 12)) & ((1u64 << 28) - 1)) as u32;
    output[12] = ((load64(input, 40) >> 16) & ((1u64 << 28) - 1)) as u32;
    output[13] =
        (((load64(input, 40) >> 44) | (load64(input, 48) << 20)) & ((1u64 << 28) - 1)) as u32;
    output[14] = ((load64(input, 48) >> 8) & ((1u64 << 28) - 1)) as u32;
    output[15] = ((load64(input, 48) >> 36) & ((1u64 << 28) - 1)) as u32;
    output[16] = (load64(input, 56) & ((1u64 << 28) - 1)) as u32;
    output[17] = ((load64(input, 56) >> 28) & ((1u64 << 28) - 1)) as u32;
    output[18] =
        (((load64(input, 56) >> 56) | (load64(input, 64) << 8)) & ((1u64 << 28) - 1)) as u32;
    output[19] = ((load64(input, 64) >> 20) & ((1u64 << 28) - 1)) as u32;
    output[20] =
        (((load64(input, 64) >> 48) | (load64(input, 72) << 16)) & ((1u64 << 28) - 1)) as u32;
    output[21] = ((load64(input, 72) >> 12) & ((1u64 << 28) - 1)) as u32;
    output[22] =
        (((load64(input, 72) >> 40) | (load64(input, 80) << 24)) & ((1u64 << 28) - 1)) as u32;
    output[23] = ((load64(input, 80) >> 4) & ((1u64 << 28) - 1)) as u32;
    output[24] = ((load64(input, 80) >> 32) & ((1u64 << 28) - 1)) as u32;
    output[25] =
        (((load64(input, 80) >> 60) | (load64(input, 88) << 4)) & ((1u64 << 28) - 1)) as u32;
    output[26] = ((load64(input, 88) >> 24) & ((1u64 << 28) - 1)) as u32;
    output[27] =
        (((load64(input, 88) >> 52) | (load64(input, 96) << 12)) & ((1u64 << 28) - 1)) as u32;
    output[28] = ((load64(input, 96) >> 16) & ((1u64 << 28) - 1)) as u32;
    output[29] =
        (((load64(input, 96) >> 44) | (load64(input, 104) << 20)) & ((1u64 << 28) - 1)) as u32;
    output[30] = ((load64(input, 104) >> 8) & ((1u64 << 28) - 1)) as u32;
    output[31] = ((load64(input, 104) >> 36) & ((1u64 << 28) - 1)) as u32;
}

#[inline(always)]
unsafe fn pack_b29(input: &[u32], output: &mut [u8]) {
    let input = &input[..32];
    let output = &mut output[..116];
    store64(
        output,
        0,
        input[0] as u64 | (input[1] as u64) << 29 | (input[2] as u64) << 58,
    );
    store64(
        output,
        8,
        (input[2] as u64) >> 6 | (input[3] as u64) << 23 | (input[4] as u64) << 52,
    );
    store64(
        output,
        16,
        (input[4] as u64) >> 12 | (input[5] as u64) << 17 | (input[6] as u64) << 46,
    );
    store64(
        output,
        24,
        (input[6] as u64) >> 18 | (input[7] as u64) << 11 | (input[8] as u64) << 40,
    );
    store64(
        output,
        32,
        (input[8] as u64) >> 24
            | (input[9] as u64) << 5
            | (input[10] as u64) << 34
            | (input[11] as u64) << 63,
    );
    store64(
        output,
        40,
        (input[11] as u64) >> 1 | (input[12] as u64) << 28 | (input[13] as u64) << 57,
    );
    store64(
        output,
        48,
        (input[13] as u64) >> 7 | (input[14] as u64) << 22 | (input[15] as u64) << 51,
    );
    store64(
        output,
        56,
        (input[15] as u64) >> 13 | (input[16] as u64) << 16 | (input[17] as u64) << 45,
    );
    store64(
        output,
        64,
        (input[17] as u64) >> 19 | (input[18] as u64) << 10 | (input[19] as u64) << 39,
    );
    store64(
        output,
        72,
        (input[19] as u64) >> 25
            | (input[20] as u64) << 4
            | (input[21] as u64) << 33
            | (input[22] as u64) << 62,
    );
    store64(
        output,
        80,
        (input[22] as u64) >> 2 | (input[23] as u64) << 27 | (input[24] as u64) << 56,
    );
    store64(
        output,
        88,
        (input[24] as u64) >> 8 | (input[25] as u64) << 21 | (input[26] as u64) << 50,
    );
    store64(
        output,
        96,
        (input[26] as u64) >> 14 | (input[27] as u64) << 15 | (input[28] as u64) << 44,
    );
    store64(
        output,
        104,
        (input[28] as u64) >> 20 | (input[29] as u64) << 9 | (input[30] as u64) << 38,
    );
    store32(
        output,
        112,
        ((input[30] as u64) >> 26 | (input[31] as u64) << 3) as u32,
    );
}

#[inline(always)]
unsafe fn unpack_b29(input: &[u8], output: &mut [u32]) {
    let input = &input[..116];
    let output = &mut output[..32];
    output[0] = (load64(input, 0) & ((1u64 << 29) - 1)) as u32;
    output[1] = ((load64(input, 0) >> 29) & ((1u64 << 29) - 1)) as u32;
    output[2] = (((load64(input, 0) >> 58) | (load64(input, 8) << 6)) & ((1u64 << 29) - 1)) as u32;
    output[3] = ((load64(input, 8) >> 23) & ((1u64 << 29) - 1)) as u32;
    output[4] =
        (((load64(input, 8) >> 52) | (load64(input, 16) << 12)) & ((1u64 << 29) - 1)) as u32;
    output[5] = ((load64(input, 16) >> 17) & ((1u64 << 29) - 1)) as u32;
    output[6] =
        (((load64(input, 16) >> 46) | (load64(input, 24) << 18)) & ((1u64 << 29) - 1)) as u32;
    output[7] = ((load64(input, 24) >> 11) & ((1u64 << 29) - 1)) as u32;
    output[8] =
        (((load64(input, 24) >> 40) | (load64(input, 32) << 24)) & ((1u64 << 29) - 1)) as u32;
    output[9] = ((load64(input, 32) >> 5) & ((1u64 << 29) - 1)) as u32;
    output[10] = ((load64(input, 32) >> 34) & ((1u64 << 29) - 1)) as u32;
    output[11] =
        (((load64(input, 32) >> 63) | (load64(input, 40) << 1)) & ((1u64 << 29) - 1)) as u32;
    output[12] = ((load64(input, 40) >> 28) & ((1u64 << 29) - 1)) as u32;
    output[13] =
        (((load64(input, 40) >> 57) | (load64(input, 48) << 7)) & ((1u64 << 29) - 1)) as u32;
    output[14] = ((load64(input, 48) >> 22) & ((1u64 << 29) - 1)) as u32;
    output[15] =
        (((load64(input, 48) >> 51) | (load64(input, 56) << 13)) & ((1u64 << 29) - 1)) as u32;
    output[16] = ((load64(input, 56) >> 16) & ((1u64 << 29) - 1)) as u32;
    output[17] =
        (((load64(input, 56) >> 45) | (load64(input, 64) << 19)) & ((1u64 << 29) - 1)) as u32;
    output[18] = ((load64(input, 64) >> 10) & ((1u64 << 29) - 1)) as u32;
    output[19] =
        (((load64(input, 64) >> 39) | (load64(input, 72) << 25)) & ((1u64 << 29) - 1)) as u32;
    output[20] = ((load64(input, 72) >> 4) & ((1u64 << 29) - 1)) as u32;
    output[21] = ((load64(input, 72) >> 33) & ((1u64 << 29) - 1)) as u32;
    output[22] =
        (((load64(input, 72) >> 62) | (load64(input, 80) << 2)) & ((1u64 << 29) - 1)) as u32;
    output[23] = ((load64(input, 80) >> 27) & ((1u64 << 29) - 1)) as u32;
    output[24] =
        (((load64(input, 80) >> 56) | (load64(input, 88) << 8)) & ((1u64 << 29) - 1)) as u32;
    output[25] = ((load64(input, 88) >> 21) & ((1u64 << 29) - 1)) as u32;
    output[26] =
        (((load64(input, 88) >> 50) | (load64(input, 96) << 14)) & ((1u64 << 29) - 1)) as u32;
    output[27] = ((load64(input, 96) >> 15) & ((1u64 << 29) - 1)) as u32;
    output[28] =
        (((load64(input, 96) >> 44) | (load64(input, 104) << 20)) & ((1u64 << 29) - 1)) as u32;
    output[29] = ((load64(input, 104) >> 9) & ((1u64 << 29) - 1)) as u32;
    output[30] =
        (((load64(input, 104) >> 38) | (load32(input, 112) << 26)) & ((1u64 << 29) - 1)) as u32;
    output[31] = ((load32(input, 112) >> 3) & ((1u64 << 29) - 1)) as u32;
}

#[inline(always)]
unsafe fn pack_b30(input: &[u32], output: &mut [u8]) {
    let input = &input[..32];
    let output = &mut output[..120];
    store64(
        output,
        0,
        input[0] as u64 | (input[1] as u64) << 30 | (input[2] as u64) << 60,
    );
    store64(
        output,
        8,
        (input[2] as u64) >> 4 | (input[3] as u64) << 26 | (input[4] as u64) << 56,
    );
    store64(
        output,
        16,
        (input[4] as u64) >> 8 | (input[5] as u64) << 22 | (input[6] as u64) << 52,
    );
    store64(
        output,
        24,
        (input[6] as u64) >> 12 | (input[7] as u64) << 18 | (input[8] as u64) << 48,
    );
    store64(
        output,
        32,
        (input[8] as u64) >> 16 | (input[9] as u64) << 14 | (input[10] as u64) << 44,
    );
    store64(
        output,
        40,
        (input[10] as u64) >> 20 | (input[11] as u64) << 10 | (input[12] as u64) << 40,
    );
    store64(
        output,
        48,
        (input[12] as u64) >> 24 | (input[13] as u64) << 6 | (input[14] as u64) << 36,
    );
    store64(
        output,
        56,
        (input[14] as u64) >> 28
            | (input[15] as u64) << 2
            | (input[16] as u64) << 32
            | (input[17] as u64) << 62,
    );
    store64(
        output,
        64,
        (input[17] as u64) >> 2 | (input[18] as u64) << 28 | (input[19] as u64) << 58,
    );
    store64(
        output,
        72,
        (input[19] as u64) >> 6 | (input[20] as u64) << 24 | (input[21] as u64) << 54,
    );
    store64(
        output,
        80,
        (input[21] as u64) >> 10 | (input[22] as u64) << 20 | (input[23] as u64) << 50,
    );
    store64(
        output,
        88,
        (input[23] as u64) >> 14 | (input[24] as u64) << 16 | (input[25] as u64) << 46,
    );
    store64(
        output,
        96,
        (input[25] as u64) >> 18 | (input[26] as u64) << 12 | (input[27] as u64) << 42,
    );
    store64(
        output,
        104,
        (input[27] as u64) >> 22 | (input[28] as u64) << 8 | (input[29] as u64) << 38,
    );
    store64(
        output,
        112,
        (input[29] as u64) >> 26 | (input[30] as u64) << 4 | (input[31] as u64) << 34,
    );
}

#[inline(always)]
unsafe fn unpack_b30(input: &[u8], output: &mut [u32]) {
    let input = &input[..120];
    let output = &mut output[..32];
    output[0] = (load64(input, 0) & ((1u64 << 30) - 1)) as u32;
    output[1] = ((load64(input, 0) >> 30) & ((1u64 << 30) - 1)) as u32;
    output[2] = (((load64(input, 0) >> 60) | (load64(input, 8) << 4)) & ((1u64 << 30) - 1)) as u32;
    output[3] = ((load64(input, 8) >> 26) & ((1u64 << 30) - 1)) as u32;
    output[4] = (((load64(input, 8) >> 56) | (load64(input, 16) << 8)) & ((1u64 << 30) - 1)) as u32;
    output[5] = ((load64(input, 16) >> 22) & ((1u64 << 30) - 1)) as u32;
    output[6] =
        (((load64(input, 16) >> 52) | (load64(input, 24) << 12)) & ((1u64 << 30) - 1)) as u32;
    output[7] = ((load64(input, 24) >> 18) & ((1u64 << 30) - 1)) as u32;
    output[8] =
        (((load64(input, 24) >> 48) | (load64(input, 32) << 16)) & ((1u64 << 30) - 1)) as u32;
    output[9] = ((load64(input, 32) >> 14) & ((1u64 << 30) - 1)) as u32;
    output[10] =
        (((load64(input, 32) >> 44) | (load64(input, 40) << 20)) & ((1u64 << 30) - 1)) as u32;
    output[11] = ((load64(input, 40) >> 10) & ((1u64 << 30) - 1)) as u32;
    output[12] =
        (((load64(input, 40) >> 40) | (load64(input, 48) << 24)) & ((1u64 << 30) - 1)) as u32;
    output[13] = ((load64(input, 48) >> 6) & ((1u64 << 30) - 1)) as u32;
    output[14] =
        (((load64(input, 48) >> 36) | (load64(input, 56) << 28)) & ((1u64 << 30) - 1)) as u32;
    output[15] = ((load64(input, 56) >> 2) & ((1u64 << 30) - 1)) as u32;
    output[16] = ((load64(input, 56) >> 32) & ((1u64 << 30) - 1)) as u32;
    output[17] =
        (((load64(input, 56) >> 62) | (load64(input, 64) << 2)) & ((1u64 << 30) - 1)) as u32;
    output[18] = ((load64(input, 64) >> 28) & ((1u64 << 30) - 1)) as u32;
    output[19] =
        (((load64(input, 64) >> 58) | (load64(input, 72) << 6)) & ((1u64 << 30) - 1)) as u32;
    output[20] = ((load64(input, 72) >> 24) & ((1u64 << 30) - 1)) as u32;
    output[21] =
        (((load64(input, 72) >> 54) | (load64(input, 80) << 10)) & ((1u64 << 30) - 1)) as u32;
    output[22] = ((load64(input, 80) >> 20) & ((1u64 << 30) - 1)) as u32;
    output[23] =
        (((load64(input, 80) >> 50) | (load64(input, 88) << 14)) & ((1u64 << 30) - 1)) as u32;
    output[24] = ((load64(input, 88) >> 16) & ((1u64 << 30) - 1)) as u32;
    output[25] =
        (((load64(input, 88) >> 46) | (load64(input, 96) << 18)) & ((1u64 << 30) - 1)) as u32;
    output[26] = ((load64(input, 96) >> 12) & ((1u64 << 30) - 1)) as u32;
    output[27] =
        (((load64(input, 96) >> 42) | (load64(input, 104) << 22)) & ((1u64 << 30) - 1)) as u32;
    output[28] = ((load64(input, 104) >> 8) & ((1u64 << 30) - 1)) as u32;
    output[29] =
        (((load64(input, 104) >> 38) | (load64(input, 112) << 26)) & ((1u64 << 30) - 1)) as u32;
    output[30] = ((load64(input, 112) >> 4) & ((1u64 << 30) - 1)) as u32;
    output[31] = ((load64(input, 112) >> 34) & ((1u64 << 30) - 1)) as u32;
}

#[inline(always)]
unsafe fn pack_b31(input: &[u32], output: &mut [u8]) {
    let input = &input[..32];
    let output = &mut output[..124];
    store64(
        output,
        0,
        input[0] as u64 | (input[1] as u64) << 31 | (input[2] as u64) << 62,
    );
    store64(
        output,
        8,
        (input[2] as u64) >> 2 | (input[3] as u64) << 29 | (input[4] as u64) << 60,
    );
    store64(
        output,
        16,
        (input[4] as u64) >> 4 | (input[5] as u64) << 27 | (input[6] as u64) << 58,
    );
    store64(
        output,
        24,
        (input[6] as u64) >> 6 | (input[7] as u64) << 25 | (input[8] as u64) << 56,
    );
    store64(
        output,
        32,
        (input[8] as u64) >> 8 | (input[9] as u64) << 23 | (input[10] as u64) << 54,
    );
    store64(
        output,
        40,
        (input[10] as u64) >> 10 | (input[11] as u64) << 21 | (input[12] as u64) << 52,
    );
    store64(
        output,
        48,
        (input[12] as u64) >> 12 | (input[13] as u64) << 19 | (input[14] as u64) << 50,
    );
    store64(
        output,
        56,
        (input[14] as u64) >> 14 | (input[15] as u64) << 17 | (input[16] as u64) << 48,
    );
    store64(
        output,
        64,
        (input[16] as u64) >> 16 | (input[17] as u64) << 15 | (input[18] as u64) << 46,
    );
    store64(
        output,
        72,
        (input[18] as u64) >> 18 | (input[19] as u64) << 13 | (input[20] as u64) << 44,
    );
    store64(
        output,
        80,
        (input[20] as u64) >> 20 | (input[21] as u64) << 11 | (input[22] as u64) << 42,
    );
    store64(
        output,
        88,
        (input[22] as u64) >> 22 | (input[23] as u64) << 9 | (input[24] as u64) << 40,
    );
    store64(
        output,
        96,
        (input[24] as u64) >> 24 | (input[25] as u64) << 7 | (input[26] as u64) << 38,
    );
    store64(
        output,
        104,
        (input[26] as u64) >> 26 | (input[27] as u64) << 5 | (input[28] as u64) << 36,
    );
    store64(
        output,
        112,
        (input[28] as u64) >> 28 | (input[29] as u64) << 3 | (input[30] as u64) << 34,
    );
    store32(
        output,
        120,
        ((input[30] as u64) >> 30 | (input[31] as u64) << 1) as u32,
    );
}

#[inline(always)]
unsafe fn unpack_b31(input: &[u8], output: &mut [u32]) {
    let input = &input[..124];
    let output = &mut output[..32];
    output[0] = (load64(input, 0) & ((1u64 << 31) - 1)) as u32;
    output[1] = ((load64(input, 0) >> 31) & ((1u64 << 31) - 1)) as u32;
    output[2] = (((load64(input, 0) >> 62) | (load64(input, 8) << 2)) & ((1u64 << 31) - 1)) as u32;
    output[3] = ((load64(input, 8) >> 29) & ((1u64 << 31) - 1)) as u32;
    output[4] = (((load64(input, 8) >> 60) | (load64(input, 16) << 4)) & ((1u64 << 31) - 1)) as u32;
    output[5] = ((load64(input, 16) >> 27) & ((1u64 << 31) - 1)) as u32;
    output[6] =
        (((load64(input, 16) >> 58) | (load64(input, 24) << 6)) & ((1u64 << 31) - 1)) as u32;
    output[7] = ((load64(input, 24) >> 25) & ((1u64 << 31) - 1)) as u32;
    output[8] =
        (((load64(input, 24) >> 56) | (load64(input, 32) << 8)) & ((1u64 << 31) - 1)) as u32;
    output[9] = ((load64(input, 32) >> 23) & ((1u64 << 31) - 1)) as u32;
    output[10] =
        (((load64(input, 32) >> 54) | (load64(input, 40) << 10)) & ((1u64 << 31) - 1)) as u32;
    output[11] = ((load64(input, 40) >> 21) & ((1u64 << 31) - 1)) as u32;
    output[12] =
        (((load64(input, 40) >> 52) | (load64(input, 48) << 12)) & ((1u64 << 31) - 1)) as u32;
    output[13] = ((load64(input, 48) >> 19) & ((1u64 << 31) - 1)) as u32;
    output[14] =
        (((load64(input, 48) >> 50) | (load64(input, 56) << 14)) & ((1u64 << 31) - 1)) as u32;
    output[15] = ((load64(input, 56) >> 17) & ((1u64 << 31) - 1)) as u32;
    output[16] =
        (((load64(input, 56) >> 48) | (load64(input, 64) << 16)) & ((1u64 << 31) - 1)) as u32;
    output[17] = ((load64(input, 64) >> 15) & ((1u64 << 31) - 1)) as u32;
    output[18] =
        (((load64(input, 64) >> 46) | (load64(input, 72) << 18)) & ((1u64 << 31) - 1)) as u32;
    output[19] = ((load64(input, 72) >> 13) & ((1u64 << 31) - 1)) as u32;
    output[20] =
        (((load64(input, 72) >> 44) | (load64(input, 80) << 20)) & ((1u64 << 31) - 1)) as u32;
    output[21] = ((load64(input, 80) >> 11) & ((1u64 << 31) - 1)) as u32;
    output[22] =
        (((load64(input, 80) >> 42) | (load64(input, 88) << 22)) & ((1u64 << 31) - 1)) as u32;
    output[23] = ((load64(input, 88) >> 9) & ((1u64 << 31) - 1)) as u32;
    output[24] =
        (((load64(input, 88) >> 40) | (load64(input, 96) << 24)) & ((1u64 << 31) - 1)) as u32;
    output[25] = ((load64(input, 96) >> 7) & ((1u64 << 31) - 1)) as u32;
    output[26] =
        (((load64(input, 96) >> 38) | (load64(input, 104) << 26)) & ((1u64 << 31) - 1)) as u32;
    output[27] = ((load64(input, 104) >> 5) & ((1u64 << 31) - 1)) as u32;
    output[28] =
        (((load64(input, 104) >> 36) | (load64(input, 112) << 28)) & ((1u64 << 31) - 1)) as u32;
    output[29] = ((load64(input, 112) >> 3) & ((1u64 << 31) - 1)) as u32;
    output[30] =
        (((load64(input, 112) >> 34) | (load32(input, 120) << 30)) & ((1u64 << 31) - 1)) as u32;
    output[31] = ((load32(input, 120) >> 1) & ((1u64 << 31) - 1)) as u32;
}

#[inline(always)]
pub unsafe fn pack_slices<const B: u32>(input: &[u32], output: &mut [u8]) {
    if B == 0 {
        return;
    }
    if B == 32 {
        core::ptr::copy_nonoverlapping(input.as_ptr().cast(), output.as_mut_ptr(), 128);
        return;
    }
    match B {
        26 | 29 => return pack_compact::<B>(input, output),
        1 | 30 => return pack_words::<B>(input, output),
        11 | 19 | 21 => return pack_output_words::<B>(input, output),
        22 | 23 => return pack_output_words_unrolled::<B>(input, output),
        _ => {}
    }
    match B {
        1 => pack_b1(input, output),
        2 => pack_b2(input, output),
        3 => pack_b3(input, output),
        4 => pack_b4(input, output),
        5 => pack_b5(input, output),
        6 => pack_b6(input, output),
        7 => pack_b7(input, output),
        8 => pack_b8(input, output),
        9 => pack_b9(input, output),
        10 => pack_b10(input, output),
        11 => pack_b11(input, output),
        12 => pack_b12(input, output),
        13 => pack_b13(input, output),
        14 => pack_b14(input, output),
        15 => pack_b15(input, output),
        16 => pack_b16(input, output),
        17 => pack_b17(input, output),
        18 => pack_b18(input, output),
        19 => pack_b19(input, output),
        20 => pack_b20(input, output),
        21 => pack_b21(input, output),
        22 => pack_b22(input, output),
        23 => pack_b23(input, output),
        24 => pack_b24(input, output),
        25 => pack_b25(input, output),
        26 => pack_b26(input, output),
        27 => pack_b27(input, output),
        28 => pack_b28(input, output),
        29 => pack_b29(input, output),
        30 => pack_b30(input, output),
        31 => pack_b31(input, output),
        _ => unreachable!("horizontal bit width must be <= 32"),
    }
}

/// Pack one exact non-overlapping block.
#[inline(always)]
unsafe fn pack_block<const B: u32>(input: &[u32; 32], output: &mut [u8]) {
    debug_assert_eq!(output.len(), B as usize * 4);
    pack_slices::<B>(input, output);
}

/// Pack a complete stream while keeping vectorization within each 32-value block.
#[inline(never)]
pub unsafe fn pack_stream<const B: u32>(input: &[u32], output: &mut [u8]) {
    debug_assert!(B > 0 && B < 32);
    debug_assert_eq!(output.len(), input.len() * B as usize / 8);
    debug_assert_eq!(input.len() % 32, 0);
    #[cfg(target_arch = "x86_64")]
    if B == 1 && std::arch::is_x86_feature_detected!("avx2") {
        super::horizontal_x86::pack_b1_stream(input, output);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if B == 12 && std::arch::is_x86_feature_detected!("avx512f") {
        super::horizontal_x86::pack_b12_stream(input, output);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if matches!(B, 19 | 21 | 22) && std::arch::is_x86_feature_detected!("avx512f") {
        super::horizontal_x86::pack_high_stream::<B>(input, output);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if B == 23 && std::arch::is_x86_feature_detected!("avx512f") {
        super::horizontal_x86::pack_b23_stream(input, output);
        return;
    }
    let block_bytes = B as usize * 4;
    for block in 0..input.len() / 32 {
        let block = core::hint::black_box(block);
        let block_input = &*input.as_ptr().add(block * 32).cast::<[u32; 32]>();
        let block_output = core::slice::from_raw_parts_mut(
            output.as_mut_ptr().add(block * block_bytes),
            block_bytes,
        );
        pack_block::<B>(block_input, block_output);
    }
}

#[inline(always)]
pub unsafe fn unpack_slices<const B: u32>(input: &[u8], output: &mut [u32]) {
    if B == 0 {
        output[..32].fill(0);
        return;
    }
    if B == 32 {
        core::ptr::copy_nonoverlapping(input.as_ptr(), output.as_mut_ptr().cast(), 128);
        return;
    }
    debug_assert!(B < 32);
    match B {
        2 => return unpack_b2(input, output),
        3 => return unpack_b3(input, output),
        5 => return unpack_b5(input, output),
        6 => return unpack_b6(input, output),
        12 => return unpack_b12(input, output),
        24 => return unpack_b24(input, output),
        _ => {}
    }
    let input = &input[..B as usize * 4];
    let output = &mut output[..32];
    let mask = (1u32 << B) - 1;
    macro_rules! unpack_item {
        ($index:literal) => {{
            const INDEX: usize = $index;
            let bit = INDEX * B as usize;
            let word = bit / 32;
            let shift = bit & 31;
            let low = u32::from_le(input.as_ptr().add(word * 4).cast::<u32>().read_unaligned());
            let decoded = if shift + B as usize <= 32 {
                low >> shift
            } else {
                let high = u32::from_le(
                    input
                        .as_ptr()
                        .add((word + 1) * 4)
                        .cast::<u32>()
                        .read_unaligned(),
                );
                (low >> shift) | (high << (32 - shift))
            };
            output[INDEX] = decoded & mask;
        }};
    }
    for_each_32!(unpack_item);
}

/// Unpack one exact non-overlapping block.
#[inline(always)]
unsafe fn unpack_block<const B: u32>(input: &[u8], output: &mut [u32; 32]) {
    debug_assert_eq!(input.len(), B as usize * 4);
    unpack_slices::<B>(input, output);
}

/// Unpack a complete stream while keeping vectorization within each 32-value block.
#[inline(never)]
pub unsafe fn unpack_stream<const B: u32>(input: &[u8], output: &mut [u32]) {
    debug_assert!(B > 0 && B < 32);
    debug_assert_eq!(input.len(), output.len() * B as usize / 8);
    debug_assert_eq!(output.len() % 32, 0);
    #[cfg(target_arch = "x86_64")]
    if matches!(B, 3 | 5 | 11 | 12 | 13 | 24) && std::arch::is_x86_feature_detected!("avx2") {
        super::horizontal_x86::unpack_stream::<B>(input, output);
        return;
    }
    let block_bytes = B as usize * 4;
    for block in 0..output.len() / 32 {
        let block = core::hint::black_box(block);
        let block_input =
            core::slice::from_raw_parts(input.as_ptr().add(block * block_bytes), block_bytes);
        let block_output = &mut *output.as_mut_ptr().add(block * 32).cast::<[u32; 32]>();
        unpack_block::<B>(block_input, block_output);
    }
}

#[inline(always)]
pub unsafe fn pack<const B: u32>(input: *const u32, output: *mut u32) {
    let input = core::slice::from_raw_parts(input, 32);
    let output = core::slice::from_raw_parts_mut(output.cast::<u8>(), B as usize * 4);
    pack_slices::<B>(input, output)
}

#[inline(always)]
pub unsafe fn unpack<const B: u32>(input: *const u32, output: *mut u32) {
    let input = core::slice::from_raw_parts(input.cast::<u8>(), B as usize * 4);
    let output = core::slice::from_raw_parts_mut(output, 32);
    unpack_slices::<B>(input, output)
}
