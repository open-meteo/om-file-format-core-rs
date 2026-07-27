#![allow(dead_code)]

use std::collections::BTreeMap;

pub const GUARD: u8 = 0xa5;

pub struct GuardedBytes {
    storage: Vec<u8>,
    start: usize,
    len: usize,
}

impl GuardedBytes {
    pub fn unaligned(len: usize) -> Self {
        Self {
            storage: vec![GUARD; len + 2],
            start: 1,
            len,
        }
    }

    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        // SAFETY: `start` is one and storage has `len + 2` elements.
        unsafe { self.storage.as_mut_ptr().add(self.start) }
    }

    pub fn bytes(&self) -> &[u8] {
        &self.storage[self.start..self.start + self.len]
    }

    pub fn assert_guards(&self) {
        assert_eq!(self.storage[0], GUARD);
        assert_eq!(*self.storage.last().unwrap(), GUARD);
    }
}

pub fn mask32(width: u32) -> u32 {
    match width {
        0 => 0,
        32 => u32::MAX,
        _ => (1u32 << width) - 1,
    }
}

pub fn corpus_u32(len: usize, width: u32) -> Vec<u32> {
    let mask = mask32(width);
    let mut state = 0x9e37_79b9u32;
    (0..len)
        .map(|index| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            match index % 7 {
                0 => 0,
                1 => mask,
                2 => index as u32 & mask,
                _ => state & mask,
            }
        })
        .collect()
}

pub fn fixture(name: &str) -> (usize, Vec<u8>) {
    let fixtures: BTreeMap<_, _> = include_str!("../../fixtures/wire-v1.txt")
        .lines()
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
        .map(|line| {
            let mut fields = line.split('|');
            let name = fields.next().unwrap();
            let cursor = fields.next().unwrap().parse::<usize>().unwrap();
            let hex = fields.next().unwrap();
            assert!(fields.next().is_none());
            assert_eq!(hex.len() % 2, 0);
            let bytes = hex
                .as_bytes()
                .chunks_exact(2)
                .map(|pair| u8::from_str_radix(std::str::from_utf8(pair).unwrap(), 16).unwrap())
                .collect();
            (name, (cursor, bytes))
        })
        .collect();
    fixtures.get(name).cloned().expect("known fixture")
}
