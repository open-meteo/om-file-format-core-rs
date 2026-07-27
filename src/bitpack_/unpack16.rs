//! Fully-unrolled per-bitwidth u16 unpack functions.
//! Generated: preload NBITS words into locals, then 32 flat assignments.
//! Slice-narrowing at the top eliminates all bounds checks.

#[inline(always)]
pub unsafe fn unpack_b1(inp: *const u32, out: *mut u16) {
    let inp = core::slice::from_raw_parts(inp, 1);
    let out = core::slice::from_raw_parts_mut(out, 32);
    let w0 = inp[0];
    out[0] = (w0 & 0x1) as u16;
    out[1] = ((w0 >> 1) & 0x1) as u16;
    out[2] = ((w0 >> 2) & 0x1) as u16;
    out[3] = ((w0 >> 3) & 0x1) as u16;
    out[4] = ((w0 >> 4) & 0x1) as u16;
    out[5] = ((w0 >> 5) & 0x1) as u16;
    out[6] = ((w0 >> 6) & 0x1) as u16;
    out[7] = ((w0 >> 7) & 0x1) as u16;
    out[8] = ((w0 >> 8) & 0x1) as u16;
    out[9] = ((w0 >> 9) & 0x1) as u16;
    out[10] = ((w0 >> 10) & 0x1) as u16;
    out[11] = ((w0 >> 11) & 0x1) as u16;
    out[12] = ((w0 >> 12) & 0x1) as u16;
    out[13] = ((w0 >> 13) & 0x1) as u16;
    out[14] = ((w0 >> 14) & 0x1) as u16;
    out[15] = ((w0 >> 15) & 0x1) as u16;
    out[16] = ((w0 >> 16) & 0x1) as u16;
    out[17] = ((w0 >> 17) & 0x1) as u16;
    out[18] = ((w0 >> 18) & 0x1) as u16;
    out[19] = ((w0 >> 19) & 0x1) as u16;
    out[20] = ((w0 >> 20) & 0x1) as u16;
    out[21] = ((w0 >> 21) & 0x1) as u16;
    out[22] = ((w0 >> 22) & 0x1) as u16;
    out[23] = ((w0 >> 23) & 0x1) as u16;
    out[24] = ((w0 >> 24) & 0x1) as u16;
    out[25] = ((w0 >> 25) & 0x1) as u16;
    out[26] = ((w0 >> 26) & 0x1) as u16;
    out[27] = ((w0 >> 27) & 0x1) as u16;
    out[28] = ((w0 >> 28) & 0x1) as u16;
    out[29] = ((w0 >> 29) & 0x1) as u16;
    out[30] = ((w0 >> 30) & 0x1) as u16;
    out[31] = ((w0 >> 31) & 0x1) as u16;
}

#[inline(always)]
pub unsafe fn unpack_b2(inp: *const u32, out: *mut u16) {
    let inp = core::slice::from_raw_parts(inp, 2);
    let out = core::slice::from_raw_parts_mut(out, 32);
    let w0 = inp[0];
    let w1 = inp[1];
    out[0] = (w0 & 0x3) as u16;
    out[1] = ((w0 >> 2) & 0x3) as u16;
    out[2] = ((w0 >> 4) & 0x3) as u16;
    out[3] = ((w0 >> 6) & 0x3) as u16;
    out[4] = ((w0 >> 8) & 0x3) as u16;
    out[5] = ((w0 >> 10) & 0x3) as u16;
    out[6] = ((w0 >> 12) & 0x3) as u16;
    out[7] = ((w0 >> 14) & 0x3) as u16;
    out[8] = ((w0 >> 16) & 0x3) as u16;
    out[9] = ((w0 >> 18) & 0x3) as u16;
    out[10] = ((w0 >> 20) & 0x3) as u16;
    out[11] = ((w0 >> 22) & 0x3) as u16;
    out[12] = ((w0 >> 24) & 0x3) as u16;
    out[13] = ((w0 >> 26) & 0x3) as u16;
    out[14] = ((w0 >> 28) & 0x3) as u16;
    out[15] = ((w0 >> 30) & 0x3) as u16;
    out[16] = (w1 & 0x3) as u16;
    out[17] = ((w1 >> 2) & 0x3) as u16;
    out[18] = ((w1 >> 4) & 0x3) as u16;
    out[19] = ((w1 >> 6) & 0x3) as u16;
    out[20] = ((w1 >> 8) & 0x3) as u16;
    out[21] = ((w1 >> 10) & 0x3) as u16;
    out[22] = ((w1 >> 12) & 0x3) as u16;
    out[23] = ((w1 >> 14) & 0x3) as u16;
    out[24] = ((w1 >> 16) & 0x3) as u16;
    out[25] = ((w1 >> 18) & 0x3) as u16;
    out[26] = ((w1 >> 20) & 0x3) as u16;
    out[27] = ((w1 >> 22) & 0x3) as u16;
    out[28] = ((w1 >> 24) & 0x3) as u16;
    out[29] = ((w1 >> 26) & 0x3) as u16;
    out[30] = ((w1 >> 28) & 0x3) as u16;
    out[31] = ((w1 >> 30) & 0x3) as u16;
}

#[inline(always)]
pub unsafe fn unpack_b3(inp: *const u32, out: *mut u16) {
    let inp = core::slice::from_raw_parts(inp, 3);
    let out = core::slice::from_raw_parts_mut(out, 32);
    let w0 = inp[0];
    let w1 = inp[1];
    let w2 = inp[2];
    out[0] = (w0 & 0x7) as u16;
    out[1] = ((w0 >> 3) & 0x7) as u16;
    out[2] = ((w0 >> 6) & 0x7) as u16;
    out[3] = ((w0 >> 9) & 0x7) as u16;
    out[4] = ((w0 >> 12) & 0x7) as u16;
    out[5] = ((w0 >> 15) & 0x7) as u16;
    out[6] = ((w0 >> 18) & 0x7) as u16;
    out[7] = ((w0 >> 21) & 0x7) as u16;
    out[8] = ((w0 >> 24) & 0x7) as u16;
    out[9] = ((w0 >> 27) & 0x7) as u16;
    out[10] = (((w0 >> 30) | (w1 << 2)) & 0x7) as u16;
    out[11] = ((w1 >> 1) & 0x7) as u16;
    out[12] = ((w1 >> 4) & 0x7) as u16;
    out[13] = ((w1 >> 7) & 0x7) as u16;
    out[14] = ((w1 >> 10) & 0x7) as u16;
    out[15] = ((w1 >> 13) & 0x7) as u16;
    out[16] = ((w1 >> 16) & 0x7) as u16;
    out[17] = ((w1 >> 19) & 0x7) as u16;
    out[18] = ((w1 >> 22) & 0x7) as u16;
    out[19] = ((w1 >> 25) & 0x7) as u16;
    out[20] = ((w1 >> 28) & 0x7) as u16;
    out[21] = (((w1 >> 31) | (w2 << 1)) & 0x7) as u16;
    out[22] = ((w2 >> 2) & 0x7) as u16;
    out[23] = ((w2 >> 5) & 0x7) as u16;
    out[24] = ((w2 >> 8) & 0x7) as u16;
    out[25] = ((w2 >> 11) & 0x7) as u16;
    out[26] = ((w2 >> 14) & 0x7) as u16;
    out[27] = ((w2 >> 17) & 0x7) as u16;
    out[28] = ((w2 >> 20) & 0x7) as u16;
    out[29] = ((w2 >> 23) & 0x7) as u16;
    out[30] = ((w2 >> 26) & 0x7) as u16;
    out[31] = ((w2 >> 29) & 0x7) as u16;
}

#[inline(always)]
pub unsafe fn unpack_b4(inp: *const u32, out: *mut u16) {
    let inp = core::slice::from_raw_parts(inp, 4);
    let out = core::slice::from_raw_parts_mut(out, 32);
    let w0 = inp[0];
    let w1 = inp[1];
    let w2 = inp[2];
    let w3 = inp[3];
    out[0] = (w0 & 0xf) as u16;
    out[1] = ((w0 >> 4) & 0xf) as u16;
    out[2] = ((w0 >> 8) & 0xf) as u16;
    out[3] = ((w0 >> 12) & 0xf) as u16;
    out[4] = ((w0 >> 16) & 0xf) as u16;
    out[5] = ((w0 >> 20) & 0xf) as u16;
    out[6] = ((w0 >> 24) & 0xf) as u16;
    out[7] = ((w0 >> 28) & 0xf) as u16;
    out[8] = (w1 & 0xf) as u16;
    out[9] = ((w1 >> 4) & 0xf) as u16;
    out[10] = ((w1 >> 8) & 0xf) as u16;
    out[11] = ((w1 >> 12) & 0xf) as u16;
    out[12] = ((w1 >> 16) & 0xf) as u16;
    out[13] = ((w1 >> 20) & 0xf) as u16;
    out[14] = ((w1 >> 24) & 0xf) as u16;
    out[15] = ((w1 >> 28) & 0xf) as u16;
    out[16] = (w2 & 0xf) as u16;
    out[17] = ((w2 >> 4) & 0xf) as u16;
    out[18] = ((w2 >> 8) & 0xf) as u16;
    out[19] = ((w2 >> 12) & 0xf) as u16;
    out[20] = ((w2 >> 16) & 0xf) as u16;
    out[21] = ((w2 >> 20) & 0xf) as u16;
    out[22] = ((w2 >> 24) & 0xf) as u16;
    out[23] = ((w2 >> 28) & 0xf) as u16;
    out[24] = (w3 & 0xf) as u16;
    out[25] = ((w3 >> 4) & 0xf) as u16;
    out[26] = ((w3 >> 8) & 0xf) as u16;
    out[27] = ((w3 >> 12) & 0xf) as u16;
    out[28] = ((w3 >> 16) & 0xf) as u16;
    out[29] = ((w3 >> 20) & 0xf) as u16;
    out[30] = ((w3 >> 24) & 0xf) as u16;
    out[31] = ((w3 >> 28) & 0xf) as u16;
}

#[inline(always)]
pub unsafe fn unpack_b5(inp: *const u32, out: *mut u16) {
    let inp = core::slice::from_raw_parts(inp, 5);
    let out = core::slice::from_raw_parts_mut(out, 32);
    let w0 = inp[0];
    let w1 = inp[1];
    let w2 = inp[2];
    let w3 = inp[3];
    let w4 = inp[4];
    out[0] = (w0 & 0x1f) as u16;
    out[1] = ((w0 >> 5) & 0x1f) as u16;
    out[2] = ((w0 >> 10) & 0x1f) as u16;
    out[3] = ((w0 >> 15) & 0x1f) as u16;
    out[4] = ((w0 >> 20) & 0x1f) as u16;
    out[5] = ((w0 >> 25) & 0x1f) as u16;
    out[6] = (((w0 >> 30) | (w1 << 2)) & 0x1f) as u16;
    out[7] = ((w1 >> 3) & 0x1f) as u16;
    out[8] = ((w1 >> 8) & 0x1f) as u16;
    out[9] = ((w1 >> 13) & 0x1f) as u16;
    out[10] = ((w1 >> 18) & 0x1f) as u16;
    out[11] = ((w1 >> 23) & 0x1f) as u16;
    out[12] = (((w1 >> 28) | (w2 << 4)) & 0x1f) as u16;
    out[13] = ((w2 >> 1) & 0x1f) as u16;
    out[14] = ((w2 >> 6) & 0x1f) as u16;
    out[15] = ((w2 >> 11) & 0x1f) as u16;
    out[16] = ((w2 >> 16) & 0x1f) as u16;
    out[17] = ((w2 >> 21) & 0x1f) as u16;
    out[18] = ((w2 >> 26) & 0x1f) as u16;
    out[19] = (((w2 >> 31) | (w3 << 1)) & 0x1f) as u16;
    out[20] = ((w3 >> 4) & 0x1f) as u16;
    out[21] = ((w3 >> 9) & 0x1f) as u16;
    out[22] = ((w3 >> 14) & 0x1f) as u16;
    out[23] = ((w3 >> 19) & 0x1f) as u16;
    out[24] = ((w3 >> 24) & 0x1f) as u16;
    out[25] = (((w3 >> 29) | (w4 << 3)) & 0x1f) as u16;
    out[26] = ((w4 >> 2) & 0x1f) as u16;
    out[27] = ((w4 >> 7) & 0x1f) as u16;
    out[28] = ((w4 >> 12) & 0x1f) as u16;
    out[29] = ((w4 >> 17) & 0x1f) as u16;
    out[30] = ((w4 >> 22) & 0x1f) as u16;
    out[31] = ((w4 >> 27) & 0x1f) as u16;
}

#[inline(always)]
pub unsafe fn unpack_b6(inp: *const u32, out: *mut u16) {
    let inp = core::slice::from_raw_parts(inp, 6);
    let out = core::slice::from_raw_parts_mut(out, 32);
    let w0 = inp[0];
    let w1 = inp[1];
    let w2 = inp[2];
    let w3 = inp[3];
    let w4 = inp[4];
    let w5 = inp[5];
    out[0] = (w0 & 0x3f) as u16;
    out[1] = ((w0 >> 6) & 0x3f) as u16;
    out[2] = ((w0 >> 12) & 0x3f) as u16;
    out[3] = ((w0 >> 18) & 0x3f) as u16;
    out[4] = ((w0 >> 24) & 0x3f) as u16;
    out[5] = (((w0 >> 30) | (w1 << 2)) & 0x3f) as u16;
    out[6] = ((w1 >> 4) & 0x3f) as u16;
    out[7] = ((w1 >> 10) & 0x3f) as u16;
    out[8] = ((w1 >> 16) & 0x3f) as u16;
    out[9] = ((w1 >> 22) & 0x3f) as u16;
    out[10] = (((w1 >> 28) | (w2 << 4)) & 0x3f) as u16;
    out[11] = ((w2 >> 2) & 0x3f) as u16;
    out[12] = ((w2 >> 8) & 0x3f) as u16;
    out[13] = ((w2 >> 14) & 0x3f) as u16;
    out[14] = ((w2 >> 20) & 0x3f) as u16;
    out[15] = ((w2 >> 26) & 0x3f) as u16;
    out[16] = (w3 & 0x3f) as u16;
    out[17] = ((w3 >> 6) & 0x3f) as u16;
    out[18] = ((w3 >> 12) & 0x3f) as u16;
    out[19] = ((w3 >> 18) & 0x3f) as u16;
    out[20] = ((w3 >> 24) & 0x3f) as u16;
    out[21] = (((w3 >> 30) | (w4 << 2)) & 0x3f) as u16;
    out[22] = ((w4 >> 4) & 0x3f) as u16;
    out[23] = ((w4 >> 10) & 0x3f) as u16;
    out[24] = ((w4 >> 16) & 0x3f) as u16;
    out[25] = ((w4 >> 22) & 0x3f) as u16;
    out[26] = (((w4 >> 28) | (w5 << 4)) & 0x3f) as u16;
    out[27] = ((w5 >> 2) & 0x3f) as u16;
    out[28] = ((w5 >> 8) & 0x3f) as u16;
    out[29] = ((w5 >> 14) & 0x3f) as u16;
    out[30] = ((w5 >> 20) & 0x3f) as u16;
    out[31] = ((w5 >> 26) & 0x3f) as u16;
}

#[inline(always)]
pub unsafe fn unpack_b7(inp: *const u32, out: *mut u16) {
    let inp = core::slice::from_raw_parts(inp, 7);
    let out = core::slice::from_raw_parts_mut(out, 32);
    let w0 = inp[0];
    let w1 = inp[1];
    let w2 = inp[2];
    let w3 = inp[3];
    let w4 = inp[4];
    let w5 = inp[5];
    let w6 = inp[6];
    out[0] = (w0 & 0x7f) as u16;
    out[1] = ((w0 >> 7) & 0x7f) as u16;
    out[2] = ((w0 >> 14) & 0x7f) as u16;
    out[3] = ((w0 >> 21) & 0x7f) as u16;
    out[4] = (((w0 >> 28) | (w1 << 4)) & 0x7f) as u16;
    out[5] = ((w1 >> 3) & 0x7f) as u16;
    out[6] = ((w1 >> 10) & 0x7f) as u16;
    out[7] = ((w1 >> 17) & 0x7f) as u16;
    out[8] = ((w1 >> 24) & 0x7f) as u16;
    out[9] = (((w1 >> 31) | (w2 << 1)) & 0x7f) as u16;
    out[10] = ((w2 >> 6) & 0x7f) as u16;
    out[11] = ((w2 >> 13) & 0x7f) as u16;
    out[12] = ((w2 >> 20) & 0x7f) as u16;
    out[13] = (((w2 >> 27) | (w3 << 5)) & 0x7f) as u16;
    out[14] = ((w3 >> 2) & 0x7f) as u16;
    out[15] = ((w3 >> 9) & 0x7f) as u16;
    out[16] = ((w3 >> 16) & 0x7f) as u16;
    out[17] = ((w3 >> 23) & 0x7f) as u16;
    out[18] = (((w3 >> 30) | (w4 << 2)) & 0x7f) as u16;
    out[19] = ((w4 >> 5) & 0x7f) as u16;
    out[20] = ((w4 >> 12) & 0x7f) as u16;
    out[21] = ((w4 >> 19) & 0x7f) as u16;
    out[22] = (((w4 >> 26) | (w5 << 6)) & 0x7f) as u16;
    out[23] = ((w5 >> 1) & 0x7f) as u16;
    out[24] = ((w5 >> 8) & 0x7f) as u16;
    out[25] = ((w5 >> 15) & 0x7f) as u16;
    out[26] = ((w5 >> 22) & 0x7f) as u16;
    out[27] = (((w5 >> 29) | (w6 << 3)) & 0x7f) as u16;
    out[28] = ((w6 >> 4) & 0x7f) as u16;
    out[29] = ((w6 >> 11) & 0x7f) as u16;
    out[30] = ((w6 >> 18) & 0x7f) as u16;
    out[31] = ((w6 >> 25) & 0x7f) as u16;
}

#[inline(always)]
pub unsafe fn unpack_b8(inp: *const u32, out: *mut u16) {
    let inp = core::slice::from_raw_parts(inp, 8);
    let out = core::slice::from_raw_parts_mut(out, 32);
    let w0 = inp[0];
    let w1 = inp[1];
    let w2 = inp[2];
    let w3 = inp[3];
    let w4 = inp[4];
    let w5 = inp[5];
    let w6 = inp[6];
    let w7 = inp[7];
    out[0] = (w0 & 0xff) as u16;
    out[1] = ((w0 >> 8) & 0xff) as u16;
    out[2] = ((w0 >> 16) & 0xff) as u16;
    out[3] = ((w0 >> 24) & 0xff) as u16;
    out[4] = (w1 & 0xff) as u16;
    out[5] = ((w1 >> 8) & 0xff) as u16;
    out[6] = ((w1 >> 16) & 0xff) as u16;
    out[7] = ((w1 >> 24) & 0xff) as u16;
    out[8] = (w2 & 0xff) as u16;
    out[9] = ((w2 >> 8) & 0xff) as u16;
    out[10] = ((w2 >> 16) & 0xff) as u16;
    out[11] = ((w2 >> 24) & 0xff) as u16;
    out[12] = (w3 & 0xff) as u16;
    out[13] = ((w3 >> 8) & 0xff) as u16;
    out[14] = ((w3 >> 16) & 0xff) as u16;
    out[15] = ((w3 >> 24) & 0xff) as u16;
    out[16] = (w4 & 0xff) as u16;
    out[17] = ((w4 >> 8) & 0xff) as u16;
    out[18] = ((w4 >> 16) & 0xff) as u16;
    out[19] = ((w4 >> 24) & 0xff) as u16;
    out[20] = (w5 & 0xff) as u16;
    out[21] = ((w5 >> 8) & 0xff) as u16;
    out[22] = ((w5 >> 16) & 0xff) as u16;
    out[23] = ((w5 >> 24) & 0xff) as u16;
    out[24] = (w6 & 0xff) as u16;
    out[25] = ((w6 >> 8) & 0xff) as u16;
    out[26] = ((w6 >> 16) & 0xff) as u16;
    out[27] = ((w6 >> 24) & 0xff) as u16;
    out[28] = (w7 & 0xff) as u16;
    out[29] = ((w7 >> 8) & 0xff) as u16;
    out[30] = ((w7 >> 16) & 0xff) as u16;
    out[31] = ((w7 >> 24) & 0xff) as u16;
}

#[inline(always)]
pub unsafe fn unpack_b9(inp: *const u32, out: *mut u16) {
    let inp = core::slice::from_raw_parts(inp, 9);
    let out = core::slice::from_raw_parts_mut(out, 32);
    let w0 = inp[0];
    let w1 = inp[1];
    let w2 = inp[2];
    let w3 = inp[3];
    let w4 = inp[4];
    let w5 = inp[5];
    let w6 = inp[6];
    let w7 = inp[7];
    let w8 = inp[8];
    out[0] = (w0 & 0x1ff) as u16;
    out[1] = ((w0 >> 9) & 0x1ff) as u16;
    out[2] = ((w0 >> 18) & 0x1ff) as u16;
    out[3] = (((w0 >> 27) | (w1 << 5)) & 0x1ff) as u16;
    out[4] = ((w1 >> 4) & 0x1ff) as u16;
    out[5] = ((w1 >> 13) & 0x1ff) as u16;
    out[6] = ((w1 >> 22) & 0x1ff) as u16;
    out[7] = (((w1 >> 31) | (w2 << 1)) & 0x1ff) as u16;
    out[8] = ((w2 >> 8) & 0x1ff) as u16;
    out[9] = ((w2 >> 17) & 0x1ff) as u16;
    out[10] = (((w2 >> 26) | (w3 << 6)) & 0x1ff) as u16;
    out[11] = ((w3 >> 3) & 0x1ff) as u16;
    out[12] = ((w3 >> 12) & 0x1ff) as u16;
    out[13] = ((w3 >> 21) & 0x1ff) as u16;
    out[14] = (((w3 >> 30) | (w4 << 2)) & 0x1ff) as u16;
    out[15] = ((w4 >> 7) & 0x1ff) as u16;
    out[16] = ((w4 >> 16) & 0x1ff) as u16;
    out[17] = (((w4 >> 25) | (w5 << 7)) & 0x1ff) as u16;
    out[18] = ((w5 >> 2) & 0x1ff) as u16;
    out[19] = ((w5 >> 11) & 0x1ff) as u16;
    out[20] = ((w5 >> 20) & 0x1ff) as u16;
    out[21] = (((w5 >> 29) | (w6 << 3)) & 0x1ff) as u16;
    out[22] = ((w6 >> 6) & 0x1ff) as u16;
    out[23] = ((w6 >> 15) & 0x1ff) as u16;
    out[24] = (((w6 >> 24) | (w7 << 8)) & 0x1ff) as u16;
    out[25] = ((w7 >> 1) & 0x1ff) as u16;
    out[26] = ((w7 >> 10) & 0x1ff) as u16;
    out[27] = ((w7 >> 19) & 0x1ff) as u16;
    out[28] = (((w7 >> 28) | (w8 << 4)) & 0x1ff) as u16;
    out[29] = ((w8 >> 5) & 0x1ff) as u16;
    out[30] = ((w8 >> 14) & 0x1ff) as u16;
    out[31] = ((w8 >> 23) & 0x1ff) as u16;
}

#[inline(always)]
pub unsafe fn unpack_b10(inp: *const u32, out: *mut u16) {
    let inp = core::slice::from_raw_parts(inp, 10);
    let out = core::slice::from_raw_parts_mut(out, 32);
    let w0 = inp[0];
    let w1 = inp[1];
    let w2 = inp[2];
    let w3 = inp[3];
    let w4 = inp[4];
    let w5 = inp[5];
    let w6 = inp[6];
    let w7 = inp[7];
    let w8 = inp[8];
    let w9 = inp[9];
    out[0] = (w0 & 0x3ff) as u16;
    out[1] = ((w0 >> 10) & 0x3ff) as u16;
    out[2] = ((w0 >> 20) & 0x3ff) as u16;
    out[3] = (((w0 >> 30) | (w1 << 2)) & 0x3ff) as u16;
    out[4] = ((w1 >> 8) & 0x3ff) as u16;
    out[5] = ((w1 >> 18) & 0x3ff) as u16;
    out[6] = (((w1 >> 28) | (w2 << 4)) & 0x3ff) as u16;
    out[7] = ((w2 >> 6) & 0x3ff) as u16;
    out[8] = ((w2 >> 16) & 0x3ff) as u16;
    out[9] = (((w2 >> 26) | (w3 << 6)) & 0x3ff) as u16;
    out[10] = ((w3 >> 4) & 0x3ff) as u16;
    out[11] = ((w3 >> 14) & 0x3ff) as u16;
    out[12] = (((w3 >> 24) | (w4 << 8)) & 0x3ff) as u16;
    out[13] = ((w4 >> 2) & 0x3ff) as u16;
    out[14] = ((w4 >> 12) & 0x3ff) as u16;
    out[15] = ((w4 >> 22) & 0x3ff) as u16;
    out[16] = (w5 & 0x3ff) as u16;
    out[17] = ((w5 >> 10) & 0x3ff) as u16;
    out[18] = ((w5 >> 20) & 0x3ff) as u16;
    out[19] = (((w5 >> 30) | (w6 << 2)) & 0x3ff) as u16;
    out[20] = ((w6 >> 8) & 0x3ff) as u16;
    out[21] = ((w6 >> 18) & 0x3ff) as u16;
    out[22] = (((w6 >> 28) | (w7 << 4)) & 0x3ff) as u16;
    out[23] = ((w7 >> 6) & 0x3ff) as u16;
    out[24] = ((w7 >> 16) & 0x3ff) as u16;
    out[25] = (((w7 >> 26) | (w8 << 6)) & 0x3ff) as u16;
    out[26] = ((w8 >> 4) & 0x3ff) as u16;
    out[27] = ((w8 >> 14) & 0x3ff) as u16;
    out[28] = (((w8 >> 24) | (w9 << 8)) & 0x3ff) as u16;
    out[29] = ((w9 >> 2) & 0x3ff) as u16;
    out[30] = ((w9 >> 12) & 0x3ff) as u16;
    out[31] = ((w9 >> 22) & 0x3ff) as u16;
}

#[inline(always)]
pub unsafe fn unpack_b11(inp: *const u32, out: *mut u16) {
    let inp = core::slice::from_raw_parts(inp, 11);
    let out = core::slice::from_raw_parts_mut(out, 32);
    let w0 = inp[0];
    let w1 = inp[1];
    let w2 = inp[2];
    let w3 = inp[3];
    let w4 = inp[4];
    let w5 = inp[5];
    let w6 = inp[6];
    let w7 = inp[7];
    let w8 = inp[8];
    let w9 = inp[9];
    let w10 = inp[10];
    out[0] = (w0 & 0x7ff) as u16;
    out[1] = ((w0 >> 11) & 0x7ff) as u16;
    out[2] = (((w0 >> 22) | (w1 << 10)) & 0x7ff) as u16;
    out[3] = ((w1 >> 1) & 0x7ff) as u16;
    out[4] = ((w1 >> 12) & 0x7ff) as u16;
    out[5] = (((w1 >> 23) | (w2 << 9)) & 0x7ff) as u16;
    out[6] = ((w2 >> 2) & 0x7ff) as u16;
    out[7] = ((w2 >> 13) & 0x7ff) as u16;
    out[8] = (((w2 >> 24) | (w3 << 8)) & 0x7ff) as u16;
    out[9] = ((w3 >> 3) & 0x7ff) as u16;
    out[10] = ((w3 >> 14) & 0x7ff) as u16;
    out[11] = (((w3 >> 25) | (w4 << 7)) & 0x7ff) as u16;
    out[12] = ((w4 >> 4) & 0x7ff) as u16;
    out[13] = ((w4 >> 15) & 0x7ff) as u16;
    out[14] = (((w4 >> 26) | (w5 << 6)) & 0x7ff) as u16;
    out[15] = ((w5 >> 5) & 0x7ff) as u16;
    out[16] = ((w5 >> 16) & 0x7ff) as u16;
    out[17] = (((w5 >> 27) | (w6 << 5)) & 0x7ff) as u16;
    out[18] = ((w6 >> 6) & 0x7ff) as u16;
    out[19] = ((w6 >> 17) & 0x7ff) as u16;
    out[20] = (((w6 >> 28) | (w7 << 4)) & 0x7ff) as u16;
    out[21] = ((w7 >> 7) & 0x7ff) as u16;
    out[22] = ((w7 >> 18) & 0x7ff) as u16;
    out[23] = (((w7 >> 29) | (w8 << 3)) & 0x7ff) as u16;
    out[24] = ((w8 >> 8) & 0x7ff) as u16;
    out[25] = ((w8 >> 19) & 0x7ff) as u16;
    out[26] = (((w8 >> 30) | (w9 << 2)) & 0x7ff) as u16;
    out[27] = ((w9 >> 9) & 0x7ff) as u16;
    out[28] = ((w9 >> 20) & 0x7ff) as u16;
    out[29] = (((w9 >> 31) | (w10 << 1)) & 0x7ff) as u16;
    out[30] = ((w10 >> 10) & 0x7ff) as u16;
    out[31] = ((w10 >> 21) & 0x7ff) as u16;
}

#[inline(always)]
pub unsafe fn unpack_b12(inp: *const u32, out: *mut u16) {
    let inp = core::slice::from_raw_parts(inp, 12);
    let out = core::slice::from_raw_parts_mut(out, 32);
    let w0 = inp[0];
    let w1 = inp[1];
    let w2 = inp[2];
    let w3 = inp[3];
    let w4 = inp[4];
    let w5 = inp[5];
    let w6 = inp[6];
    let w7 = inp[7];
    let w8 = inp[8];
    let w9 = inp[9];
    let w10 = inp[10];
    let w11 = inp[11];
    out[0] = (w0 & 0xfff) as u16;
    out[1] = ((w0 >> 12) & 0xfff) as u16;
    out[2] = (((w0 >> 24) | (w1 << 8)) & 0xfff) as u16;
    out[3] = ((w1 >> 4) & 0xfff) as u16;
    out[4] = ((w1 >> 16) & 0xfff) as u16;
    out[5] = (((w1 >> 28) | (w2 << 4)) & 0xfff) as u16;
    out[6] = ((w2 >> 8) & 0xfff) as u16;
    out[7] = ((w2 >> 20) & 0xfff) as u16;
    out[8] = (w3 & 0xfff) as u16;
    out[9] = ((w3 >> 12) & 0xfff) as u16;
    out[10] = (((w3 >> 24) | (w4 << 8)) & 0xfff) as u16;
    out[11] = ((w4 >> 4) & 0xfff) as u16;
    out[12] = ((w4 >> 16) & 0xfff) as u16;
    out[13] = (((w4 >> 28) | (w5 << 4)) & 0xfff) as u16;
    out[14] = ((w5 >> 8) & 0xfff) as u16;
    out[15] = ((w5 >> 20) & 0xfff) as u16;
    out[16] = (w6 & 0xfff) as u16;
    out[17] = ((w6 >> 12) & 0xfff) as u16;
    out[18] = (((w6 >> 24) | (w7 << 8)) & 0xfff) as u16;
    out[19] = ((w7 >> 4) & 0xfff) as u16;
    out[20] = ((w7 >> 16) & 0xfff) as u16;
    out[21] = (((w7 >> 28) | (w8 << 4)) & 0xfff) as u16;
    out[22] = ((w8 >> 8) & 0xfff) as u16;
    out[23] = ((w8 >> 20) & 0xfff) as u16;
    out[24] = (w9 & 0xfff) as u16;
    out[25] = ((w9 >> 12) & 0xfff) as u16;
    out[26] = (((w9 >> 24) | (w10 << 8)) & 0xfff) as u16;
    out[27] = ((w10 >> 4) & 0xfff) as u16;
    out[28] = ((w10 >> 16) & 0xfff) as u16;
    out[29] = (((w10 >> 28) | (w11 << 4)) & 0xfff) as u16;
    out[30] = ((w11 >> 8) & 0xfff) as u16;
    out[31] = ((w11 >> 20) & 0xfff) as u16;
}

#[inline(always)]
pub unsafe fn unpack_b13(inp: *const u32, out: *mut u16) {
    let inp = core::slice::from_raw_parts(inp, 13);
    let out = core::slice::from_raw_parts_mut(out, 32);
    let w0 = inp[0];
    let w1 = inp[1];
    let w2 = inp[2];
    let w3 = inp[3];
    let w4 = inp[4];
    let w5 = inp[5];
    let w6 = inp[6];
    let w7 = inp[7];
    let w8 = inp[8];
    let w9 = inp[9];
    let w10 = inp[10];
    let w11 = inp[11];
    let w12 = inp[12];
    out[0] = (w0 & 0x1fff) as u16;
    out[1] = ((w0 >> 13) & 0x1fff) as u16;
    out[2] = (((w0 >> 26) | (w1 << 6)) & 0x1fff) as u16;
    out[3] = ((w1 >> 7) & 0x1fff) as u16;
    out[4] = (((w1 >> 20) | (w2 << 12)) & 0x1fff) as u16;
    out[5] = ((w2 >> 1) & 0x1fff) as u16;
    out[6] = ((w2 >> 14) & 0x1fff) as u16;
    out[7] = (((w2 >> 27) | (w3 << 5)) & 0x1fff) as u16;
    out[8] = ((w3 >> 8) & 0x1fff) as u16;
    out[9] = (((w3 >> 21) | (w4 << 11)) & 0x1fff) as u16;
    out[10] = ((w4 >> 2) & 0x1fff) as u16;
    out[11] = ((w4 >> 15) & 0x1fff) as u16;
    out[12] = (((w4 >> 28) | (w5 << 4)) & 0x1fff) as u16;
    out[13] = ((w5 >> 9) & 0x1fff) as u16;
    out[14] = (((w5 >> 22) | (w6 << 10)) & 0x1fff) as u16;
    out[15] = ((w6 >> 3) & 0x1fff) as u16;
    out[16] = ((w6 >> 16) & 0x1fff) as u16;
    out[17] = (((w6 >> 29) | (w7 << 3)) & 0x1fff) as u16;
    out[18] = ((w7 >> 10) & 0x1fff) as u16;
    out[19] = (((w7 >> 23) | (w8 << 9)) & 0x1fff) as u16;
    out[20] = ((w8 >> 4) & 0x1fff) as u16;
    out[21] = ((w8 >> 17) & 0x1fff) as u16;
    out[22] = (((w8 >> 30) | (w9 << 2)) & 0x1fff) as u16;
    out[23] = ((w9 >> 11) & 0x1fff) as u16;
    out[24] = (((w9 >> 24) | (w10 << 8)) & 0x1fff) as u16;
    out[25] = ((w10 >> 5) & 0x1fff) as u16;
    out[26] = ((w10 >> 18) & 0x1fff) as u16;
    out[27] = (((w10 >> 31) | (w11 << 1)) & 0x1fff) as u16;
    out[28] = ((w11 >> 12) & 0x1fff) as u16;
    out[29] = (((w11 >> 25) | (w12 << 7)) & 0x1fff) as u16;
    out[30] = ((w12 >> 6) & 0x1fff) as u16;
    out[31] = ((w12 >> 19) & 0x1fff) as u16;
}

#[inline(always)]
pub unsafe fn unpack_b14(inp: *const u32, out: *mut u16) {
    let inp = core::slice::from_raw_parts(inp, 14);
    let out = core::slice::from_raw_parts_mut(out, 32);
    let w0 = inp[0];
    let w1 = inp[1];
    let w2 = inp[2];
    let w3 = inp[3];
    let w4 = inp[4];
    let w5 = inp[5];
    let w6 = inp[6];
    let w7 = inp[7];
    let w8 = inp[8];
    let w9 = inp[9];
    let w10 = inp[10];
    let w11 = inp[11];
    let w12 = inp[12];
    let w13 = inp[13];
    out[0] = (w0 & 0x3fff) as u16;
    out[1] = ((w0 >> 14) & 0x3fff) as u16;
    out[2] = (((w0 >> 28) | (w1 << 4)) & 0x3fff) as u16;
    out[3] = ((w1 >> 10) & 0x3fff) as u16;
    out[4] = (((w1 >> 24) | (w2 << 8)) & 0x3fff) as u16;
    out[5] = ((w2 >> 6) & 0x3fff) as u16;
    out[6] = (((w2 >> 20) | (w3 << 12)) & 0x3fff) as u16;
    out[7] = ((w3 >> 2) & 0x3fff) as u16;
    out[8] = ((w3 >> 16) & 0x3fff) as u16;
    out[9] = (((w3 >> 30) | (w4 << 2)) & 0x3fff) as u16;
    out[10] = ((w4 >> 12) & 0x3fff) as u16;
    out[11] = (((w4 >> 26) | (w5 << 6)) & 0x3fff) as u16;
    out[12] = ((w5 >> 8) & 0x3fff) as u16;
    out[13] = (((w5 >> 22) | (w6 << 10)) & 0x3fff) as u16;
    out[14] = ((w6 >> 4) & 0x3fff) as u16;
    out[15] = ((w6 >> 18) & 0x3fff) as u16;
    out[16] = (w7 & 0x3fff) as u16;
    out[17] = ((w7 >> 14) & 0x3fff) as u16;
    out[18] = (((w7 >> 28) | (w8 << 4)) & 0x3fff) as u16;
    out[19] = ((w8 >> 10) & 0x3fff) as u16;
    out[20] = (((w8 >> 24) | (w9 << 8)) & 0x3fff) as u16;
    out[21] = ((w9 >> 6) & 0x3fff) as u16;
    out[22] = (((w9 >> 20) | (w10 << 12)) & 0x3fff) as u16;
    out[23] = ((w10 >> 2) & 0x3fff) as u16;
    out[24] = ((w10 >> 16) & 0x3fff) as u16;
    out[25] = (((w10 >> 30) | (w11 << 2)) & 0x3fff) as u16;
    out[26] = ((w11 >> 12) & 0x3fff) as u16;
    out[27] = (((w11 >> 26) | (w12 << 6)) & 0x3fff) as u16;
    out[28] = ((w12 >> 8) & 0x3fff) as u16;
    out[29] = (((w12 >> 22) | (w13 << 10)) & 0x3fff) as u16;
    out[30] = ((w13 >> 4) & 0x3fff) as u16;
    out[31] = ((w13 >> 18) & 0x3fff) as u16;
}

#[inline(always)]
pub unsafe fn unpack_b15(inp: *const u32, out: *mut u16) {
    let inp = core::slice::from_raw_parts(inp, 15);
    let out = core::slice::from_raw_parts_mut(out, 32);
    let w0 = inp[0];
    let w1 = inp[1];
    let w2 = inp[2];
    let w3 = inp[3];
    let w4 = inp[4];
    let w5 = inp[5];
    let w6 = inp[6];
    let w7 = inp[7];
    let w8 = inp[8];
    let w9 = inp[9];
    let w10 = inp[10];
    let w11 = inp[11];
    let w12 = inp[12];
    let w13 = inp[13];
    let w14 = inp[14];
    out[0] = (w0 & 0x7fff) as u16;
    out[1] = ((w0 >> 15) & 0x7fff) as u16;
    out[2] = (((w0 >> 30) | (w1 << 2)) & 0x7fff) as u16;
    out[3] = ((w1 >> 13) & 0x7fff) as u16;
    out[4] = (((w1 >> 28) | (w2 << 4)) & 0x7fff) as u16;
    out[5] = ((w2 >> 11) & 0x7fff) as u16;
    out[6] = (((w2 >> 26) | (w3 << 6)) & 0x7fff) as u16;
    out[7] = ((w3 >> 9) & 0x7fff) as u16;
    out[8] = (((w3 >> 24) | (w4 << 8)) & 0x7fff) as u16;
    out[9] = ((w4 >> 7) & 0x7fff) as u16;
    out[10] = (((w4 >> 22) | (w5 << 10)) & 0x7fff) as u16;
    out[11] = ((w5 >> 5) & 0x7fff) as u16;
    out[12] = (((w5 >> 20) | (w6 << 12)) & 0x7fff) as u16;
    out[13] = ((w6 >> 3) & 0x7fff) as u16;
    out[14] = (((w6 >> 18) | (w7 << 14)) & 0x7fff) as u16;
    out[15] = ((w7 >> 1) & 0x7fff) as u16;
    out[16] = ((w7 >> 16) & 0x7fff) as u16;
    out[17] = (((w7 >> 31) | (w8 << 1)) & 0x7fff) as u16;
    out[18] = ((w8 >> 14) & 0x7fff) as u16;
    out[19] = (((w8 >> 29) | (w9 << 3)) & 0x7fff) as u16;
    out[20] = ((w9 >> 12) & 0x7fff) as u16;
    out[21] = (((w9 >> 27) | (w10 << 5)) & 0x7fff) as u16;
    out[22] = ((w10 >> 10) & 0x7fff) as u16;
    out[23] = (((w10 >> 25) | (w11 << 7)) & 0x7fff) as u16;
    out[24] = ((w11 >> 8) & 0x7fff) as u16;
    out[25] = (((w11 >> 23) | (w12 << 9)) & 0x7fff) as u16;
    out[26] = ((w12 >> 6) & 0x7fff) as u16;
    out[27] = (((w12 >> 21) | (w13 << 11)) & 0x7fff) as u16;
    out[28] = ((w13 >> 4) & 0x7fff) as u16;
    out[29] = (((w13 >> 19) | (w14 << 13)) & 0x7fff) as u16;
    out[30] = ((w14 >> 2) & 0x7fff) as u16;
    out[31] = ((w14 >> 17) & 0x7fff) as u16;
}

#[inline(always)]
pub unsafe fn unpack_b16(inp: *const u32, out: *mut u16) {
    let inp = core::slice::from_raw_parts(inp, 16);
    let out = core::slice::from_raw_parts_mut(out, 32);
    let w0 = inp[0];
    let w1 = inp[1];
    let w2 = inp[2];
    let w3 = inp[3];
    let w4 = inp[4];
    let w5 = inp[5];
    let w6 = inp[6];
    let w7 = inp[7];
    let w8 = inp[8];
    let w9 = inp[9];
    let w10 = inp[10];
    let w11 = inp[11];
    let w12 = inp[12];
    let w13 = inp[13];
    let w14 = inp[14];
    let w15 = inp[15];
    out[0] = (w0 & 0xffff) as u16;
    out[1] = ((w0 >> 16) & 0xffff) as u16;
    out[2] = (w1 & 0xffff) as u16;
    out[3] = ((w1 >> 16) & 0xffff) as u16;
    out[4] = (w2 & 0xffff) as u16;
    out[5] = ((w2 >> 16) & 0xffff) as u16;
    out[6] = (w3 & 0xffff) as u16;
    out[7] = ((w3 >> 16) & 0xffff) as u16;
    out[8] = (w4 & 0xffff) as u16;
    out[9] = ((w4 >> 16) & 0xffff) as u16;
    out[10] = (w5 & 0xffff) as u16;
    out[11] = ((w5 >> 16) & 0xffff) as u16;
    out[12] = (w6 & 0xffff) as u16;
    out[13] = ((w6 >> 16) & 0xffff) as u16;
    out[14] = (w7 & 0xffff) as u16;
    out[15] = ((w7 >> 16) & 0xffff) as u16;
    out[16] = (w8 & 0xffff) as u16;
    out[17] = ((w8 >> 16) & 0xffff) as u16;
    out[18] = (w9 & 0xffff) as u16;
    out[19] = ((w9 >> 16) & 0xffff) as u16;
    out[20] = (w10 & 0xffff) as u16;
    out[21] = ((w10 >> 16) & 0xffff) as u16;
    out[22] = (w11 & 0xffff) as u16;
    out[23] = ((w11 >> 16) & 0xffff) as u16;
    out[24] = (w12 & 0xffff) as u16;
    out[25] = ((w12 >> 16) & 0xffff) as u16;
    out[26] = (w13 & 0xffff) as u16;
    out[27] = ((w13 >> 16) & 0xffff) as u16;
    out[28] = (w14 & 0xffff) as u16;
    out[29] = ((w14 >> 16) & 0xffff) as u16;
    out[30] = (w15 & 0xffff) as u16;
    out[31] = ((w15 >> 16) & 0xffff) as u16;
}

/// Dispatch to the appropriate fully-unrolled unpack function.
/// `inp` must point to `b * 4` readable bytes; `out` must have space for 32 u16s.
/// Returns a pointer past the consumed input bytes.
#[inline(always)]
pub unsafe fn unpack16_block(inp: *const u32, out: *mut u16, b: u32) -> *const u32 {
    match b {
        1 => unpack_b1(inp, out),
        2 => unpack_b2(inp, out),
        3 => unpack_b3(inp, out),
        4 => unpack_b4(inp, out),
        5 => unpack_b5(inp, out),
        6 => unpack_b6(inp, out),
        7 => unpack_b7(inp, out),
        8 => unpack_b8(inp, out),
        9 => unpack_b9(inp, out),
        10 => unpack_b10(inp, out),
        11 => unpack_b11(inp, out),
        12 => unpack_b12(inp, out),
        13 => unpack_b13(inp, out),
        14 => unpack_b14(inp, out),
        15 => unpack_b15(inp, out),
        16 => unpack_b16(inp, out),
        _ => unreachable!("unpack16_block: b must be 1..=16"),
    }
    inp.add(b as usize)
}

/// High-level: unpack `n` u16 values from `inp` using `b` bits each, writing directly to `out`.
/// Handles full 32-element blocks with fully-unrolled per-bitwidth functions,
/// and a scalar remainder loop.
///
/// # Safety
/// `inp` valid for `ceil(n*b/8)` bytes; `out` valid for `n` u16 writes.
pub unsafe fn bitunpack16(inp: *const u8, n: usize, out: *mut u16, b: u32) -> *const u8 {
    if b == 0 {
        for j in 0..n {
            out.add(j).write_unaligned(0);
        }
        return inp;
    }
    debug_assert!(b <= 16);
    let full_blocks = n / 32;
    let remainder = n % 32;
    let mut ip = inp as *const u32;

    for block in 0..full_blocks {
        // VP4 headers are byte-sized, so a packed block is not necessarily
        // u32-aligned. Keep the generated kernels aligned and load the exact
        // input words explicitly here.
        let mut aligned = [0u32; 16];
        for (word, slot) in aligned.iter_mut().enumerate().take(b as usize) {
            *slot = ip.add(word).read_unaligned();
        }
        unpack16_block(aligned.as_ptr(), out.add(block * 32), b);
        ip = ip.add(b as usize);
    }

    if remainder > 0 {
        let bits_consumed = remainder * b as usize;
        let bytes_needed = bits_consumed.div_ceil(8);
        let mut tmp_in = [0u32; 17];
        core::ptr::copy_nonoverlapping(
            ip.cast::<u8>(),
            tmp_in.as_mut_ptr().cast::<u8>(),
            bytes_needed,
        );
        let mut tmp_out = [0u16; 32];
        unpack16_block(tmp_in.as_ptr(), tmp_out.as_mut_ptr(), b);
        core::ptr::copy_nonoverlapping(tmp_out.as_ptr(), out.add(full_blocks * 32), remainder);
        ip = (ip as *const u8).add(bytes_needed) as *const u32;
    }

    ip as *const u8
}
