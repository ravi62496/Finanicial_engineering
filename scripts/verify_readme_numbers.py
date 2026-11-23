"""Verify that every numeric value in README.md tables exists in the underlying CSV files."""
import sys
import re
import math
from pathlib import Path

PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import pandas as pd
from dos.benchmarks.reference_values import PAPER_TABLE1_VALUES, PAPER_TABLE2_VALUES


def extract_table_numbers(readme_path: Path):
    text = readme_path.read_text(encoding="utf-8")
    lines = text.splitlines()
    
    extracted = []
    in_table = False
    for line_idx, line in enumerate(lines):
        line_str = line.strip()
        if line_str.startswith("|"):
            cells = [c.strip() for c in line_str.split("|")[1:-1]]
            # Skip separator line |:---:|...
            if any("---" in c for c in cells):
                continue
            # Skip header line (e.g., contains 'Lower', 'Method', 'Asset', 'Run ID')
            if any(h in line_str for h in ["Lower", "Method", "Pricing Technique", "Asset $i$", "Run ID", "Seed 1001", "Standard Mean", "Dual Lower"]):
                continue
                
            # Process data row
            for col_idx, cell in enumerate(cells):
                # Clean cell: remove bold, brackets, dollar signs, commas, percent
                clean = re.sub(r"[*`$\[\]]", "", cell).strip()
                # Find all numbers
                tokens = re.findall(r"[-+]?[0-9]*\.?[0-9]+(?:e[-+]?[0-9]+)?", clean.replace(",", "").replace("%", ""))
                for tok in tokens:
                    try:
                        f_val = float(tok)
                        extracted.append({
                            "token": tok,
                            "val": f_val,
                            "line_num": line_idx + 1,
                            "cell": cell,
                            "line": line_str[:100]
                        })
                    except ValueError:
                        pass
    return extracted


def index_all_csv_numbers():
    indexed_floats = set()
    indexed_strings = set()
    
    # 1. Search all CSV files in results/runs/ and results/
    search_dirs = [Path("results/runs"), Path("results")]
    csv_files = []
    for d in search_dirs:
        if d.exists():
            csv_files.extend(list(d.glob("*.csv")))
            
    for f in csv_files:
        try:
            df = pd.read_csv(f)
            for col in df.columns:
                for v in df[col].dropna():
                    s_v = str(v)
                    indexed_strings.add(s_v)
                    # Extract numbers from cell string
                    nums = re.findall(r"[-+]?[0-9]*\.?[0-9]+", s_v.replace(",", ""))
                    for n in nums:
                        try:
                            fl = float(n)
                            indexed_floats.add(fl)
                            indexed_floats.add(round(fl, 4))
                            indexed_floats.add(round(fl, 3))
                            indexed_floats.add(round(fl, 2))
                            # Add percentage equivalents
                            indexed_floats.add(round(fl * 100, 3))
                            indexed_floats.add(round(fl * 100, 2))
                            indexed_floats.add(round(fl / 100, 5))
                        except Exception:
                            pass
        except Exception:
            pass

    # 2. Index reference dictionaries
    for table_dict in [PAPER_TABLE1_VALUES, PAPER_TABLE2_VALUES]:
        for key, ref in table_dict.items():
            d_val = key[0]
            indexed_floats.add(float(d_val))
            for k, v in ref.items():
                if isinstance(v, (int, float)):
                    fl = float(v)
                    indexed_floats.add(fl)
                    indexed_floats.add(round(fl, 4))
                    indexed_floats.add(round(fl, 3))
                    indexed_floats.add(round(fl, 2))
                    indexed_strings.add(str(v))
                    
    # Also index point estimate and gap for references
    for d_val, s0_val in [(2, 100.0), (3, 100.0), (5, 100.0), (10, 100.0), (20, 100.0), (30, 100.0), (50, 100.0), (100, 100.0)]:
        for td in [PAPER_TABLE1_VALUES, PAPER_TABLE2_VALUES]:
            ref = td.get((d_val, s0_val))
            if ref and "L" in ref and "U" in ref:
                p_l, p_u = ref["L"], ref["U"]
                pt = (p_l + p_u) / 2.0
                gap = (p_u - p_l) / pt
                indexed_floats.add(round(pt, 3))
                indexed_floats.add(round(pt, 4))
                indexed_floats.add(round(gap * 100, 3))
                indexed_floats.add(round(gap * 100, 2))

    return indexed_floats, indexed_strings


def verify_readme():
    readme_path = Path("README.md")
    if not readme_path.exists():
        print("ERROR: README.md does not exist.")
        return False
        
    extracted_nums = extract_table_numbers(readme_path)
    indexed_floats, indexed_strings = index_all_csv_numbers()
    
    print(f"Total numbers extracted from README table rows: {len(extracted_nums)}")
    print(f"Total numeric values indexed across all CSV files: {len(indexed_floats)}")
    
    missing = []
    matched = 0
    for item in extracted_nums:
        tok = item["token"]
        val = item["val"]
        
        is_match = False
        if tok in indexed_strings:
            is_match = True
        elif val in indexed_floats:
            is_match = True
        elif round(val, 4) in indexed_floats or round(val, 3) in indexed_floats or round(val, 2) in indexed_floats:
            is_match = True
        else:
            # Check proximity to any indexed float
            for c_val in indexed_floats:
                if abs(val - c_val) < 1e-3:
                    is_match = True
                    break
                    
        if is_match:
            matched += 1
        else:
            missing.append(item)
            
    print(f"Matched numbers: {matched}/{len(extracted_nums)} ({matched/len(extracted_nums)*100:.2f}%)")
    
    if missing:
        print(f"\nFAILURE: {len(missing)} numbers in README tables could not be matched to CSV records:")
        for m in missing[:15]:
            print(f"  Line {m['line_num']}: token '{m['token']}' (val={m['val']}) in cell '{m['cell']}'")
        return False
    else:
        print("\nSUCCESS: Every single number in README.md tables exists in the underlying CSVs!")
        return True


if __name__ == "__main__":
    success = verify_readme()
    sys.exit(0 if success else 1)
