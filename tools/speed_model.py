#!/usr/bin/env python3
"""Calculates how fast a mixture of experts can be when its experts are spread over video memory, RAM and an SSD.

Nothing here is measured: the bandwidths are published or assumed, and are arguments so you can put in your own.
The model only counts the time to read weights, which is what limits a reply. Real speeds are lower.
"""
import argparse

p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
p.add_argument("--vram", type=float, default=19, help="GB of video memory for experts")
p.add_argument("--ram", type=float, default=22, help="GB of RAM for experts")
p.add_argument("--vram-speed", type=float, default=896, help="GB/s")
p.add_argument("--ram-speed", type=float, default=75, help="GB/s")
p.add_argument("--ssd-speed", type=float, default=5, help="GB/s")
a = p.parse_args()
MODELS = {"gpt-oss-120b, MXFP4": (60.9, 1.9), "GLM-5.2 744B, 2 bits": (245, 7.7)}  # GB of experts, GB of them that a token reads


def rate(read, v, r):
    return 1 / (read * (v / a.vram_speed + r / a.ram_speed + (1 - v - r) / a.ssd_speed))


for name, (size, read) in MODELS.items():
    v, r = min(1, a.vram / size), min(1 - min(1, a.vram / size), a.ram / size)
    print(name)
    print(f"  every expert equally likely: {v:4.0%} of reads from video memory, {r:4.0%} from RAM: {rate(read, v, r):6.1f} tokens/s")
    for hit in (0.8, 0.9, 0.975, 1.0):
        if v + r < hit <= 3 * (v + r):  # A cache of a tenth of the experts won't catch nearly all reads.
            fast = min(0.6, 2 * v)
            print(f"  favourites, {hit:5.1%} of reads don't need the SSD, {fast:3.0%} hit video memory:{rate(read, fast, hit - fast):17.1f} tokens/s")
