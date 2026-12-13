"""Run the external solvers. Fail on an unexpected verdict or an ineffective mutation."""

import os
from pathlib import Path
import subprocess
import unittest

ROOT = Path(__file__).resolve().parent


def z3(program):
    result = subprocess.run([os.environ.get("Z3", "z3"), "-in"], input=program,
                            text=True, capture_output=True, check=True, timeout=60)
    return result.stdout.splitlines()


class Checks(unittest.TestCase):
    def test_fp_witness(self):
        program = (ROOT / "multimode/rounding.smt2").read_text()
        lines = z3(program)
        print(*lines, sep="\n")
        self.assertEqual([s for s in lines if s in ("sat", "unknown", "unsat")], ["sat", "unsat"])

    def test_chunk_coverage(self):
        # For each fixed worker count, all supported row counts and all rows.
        prefix = (ROOT / "schedules/chunks.smt2").read_text()
        for t in range(1, 9):
            def cut(i):
                return f"(div (* {i} m) {t})"

            def count(overlap):
                parts = []
                for i in range(1, t + 1):
                    cmp = "<=" if overlap and i == 2 else "<"
                    parts.append(f"(ite (and ({cmp} {cut(i-1)} j) (<= j {cut(i)})) 1 0)")
                return "(+ 0 " + " ".join(parts) + ")"

            program = prefix + f"(assert (>= m {t}))\n(check-sat)\n"
            program += f"(push) (assert (distinct {count(False)} 1)) (check-sat) (pop)\n"
            if t >= 2:
                program += f"(assert (distinct {count(True)} 1)) (check-sat)\n"
            self.assertEqual(z3(program), ["sat", "unsat"] + (["sat"] if t >= 2 else []))

    def test_rounding(self):
        program = (ROOT / "multimode/update.g").read_text()
        for sign, success in (("-", True), ("+", False)):
            target = program.replace("ideal = a + c*x -", f"ideal = a + c*x {sign}")
            result = subprocess.run([os.environ.get("GAPPA", "gappa")], input=target, text=True,
                                    capture_output=True, timeout=60)
            if success:
                self.assertEqual(result.returncode, 0, result.stderr)
            else:
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("properties were not satisfied", result.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
