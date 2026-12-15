#!/usr/bin/env python3
"""Génère www/data/bright.js : étoiles brillantes (mag <= 5) de la base HYG, pour le fond de la carte du ciel.

Source : HYG v3.7 — https://raw.githubusercontent.com/astronexus/HYG-Database/main/hyg/v3/hyg_v37.csv.gz
Usage : python3 tools/build_bright.py hyg_v37.csv.gz www/data/bright.js
"""
import csv
import gzip
import io
import json
import sys

LIMIT = 5.0


def main(src, out_path):
    raw = open(src, 'rb').read()
    if raw[:2] == b'\x1f\x8b':
        raw = gzip.decompress(raw)
    out = []
    for r in csv.DictReader(io.StringIO(raw.decode('utf-8'))):
        if r['proper'] == 'Sol' or not r['mag']:
            continue
        mag = float(r['mag'])
        if mag > LIMIT:
            continue
        out.append([round(float(r['ra']) * 15, 3), round(float(r['dec']), 3), round(mag, 1), r['proper'] if mag <= 1.6 else ''])
    out.sort(key=lambda s: s[2])
    with open(out_path, 'w', encoding='utf-8') as fh:
        fh.write('// Étoiles brillantes (mag <= %.1f) de la base HYG v3.7 : AD (deg), Déc (deg), mag, nom usuel si mag <= 1.6\n' % LIMIT)
        fh.write('window.BRIGHT_STARS = ' + json.dumps(out, separators=(',', ':'), ensure_ascii=False) + ';\n')
    print(len(out), 'étoiles écrites dans', out_path)


if __name__ == '__main__':
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])
