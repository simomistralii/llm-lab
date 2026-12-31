#!/usr/bin/env python3
"""Writes src/unicode.blood from Python's Unicode tables."""
import sys, unicodedata

NAMES = {"Lu": 1, "Lt": 1, "Ll": 2, "Lm": 3, "Lo": 3, "Mn": 4, "Mc": 4, "Me": 4, "Nd": 5, "Nl": 5, "No": 5}
SPACE = [*range(9, 14), 0x20, 0x85, 0xA0, 0x1680, *range(0x2000, 0x200B), 0x2028, 0x2029, 0x202F, 0x205F, 0x3000]
table, last = [], None
for cp in range(0x110000):
    k = 6 if cp in SPACE else NAMES.get(unicodedata.category(chr(cp)), 0)
    if k != last:
        table.append(cp << 3 | k)
        last = k
lines = [", ".join(str(x) for x in table[i:i + 16]) for i in range(0, len(table), 16)]
print(f"""/// Kinds of characters, from Unicode {unicodedata.unidata_version}. Written by `tools/make_unicode.py`.
namespace llmlab.unicode

pub const OTHER: u32 = 0
/// Upper and title case letters.
pub const UPPER: u32 = 1
pub const LOWER: u32 = 2
/// Letters without case.
pub const LETTER: u32 = 3
pub const MARK: u32 = 4
pub const NUMBER: u32 = 5
pub const SPACE: u32 = 6

/// Where a kind starts: the character times 8, plus the kind of it and of those up to the next entry.
const TABLE: [u32; {len(table)}] = [
    {(","+chr(10)+"    ").join(lines)},
]

pub fn kind(c: u32) -> u32 {{
    let low: u64 = 0
    let high: u64 = {len(table)}
    while high - low > 1 {{
        let mid = (low + high) / 2
        if TABLE[mid] >> 3 <= c {{ low = mid }} else {{ high = mid }}
    }}
    TABLE[low] & 7
}}""")
