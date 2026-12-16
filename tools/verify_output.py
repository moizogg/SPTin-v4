"""Check a classified file against its input: python -m tools.verify_output IN.las OUT.laz"""
import sys

from sptin_v4.io_out import verify_bit_exact

if __name__ == "__main__":
    ok = verify_bit_exact(sys.argv[1], sys.argv[2])
    print("BIT-EXACT PASS" if ok else "BIT-EXACT FAIL")
    sys.exit(0 if ok else 1)
