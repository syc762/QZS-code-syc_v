import os, re, csv
from openpyxl import Workbook

# ====== CONFIG ======
PARENT = r"C:\Users\students\Desktop\SoyeonChoi\QZS\FvsD_secondFlex8.88_t1.0"
OUT_XLSX = r"C:\Users\students\Desktop\SoyeonChoi\QZS\FvsD_secondFlex8.88_t1.0\FvsD_secondFlex8.88_t1.0.xlsx"
PREFERRED_COLS = ["avg_disp[mm]", "avg_force[N]"]  # will fall back to first two columns
# ====================

num_tail = re.compile(r"(\d+(?:\.\d+)?)$")  # last number in a string

def extract_it(folder_name: str):
    m = num_tail.search(folder_name)
    return m.group(1) if m else None  # keep as string to match filenames like "3.0_avg.csv"

def find_avg_csv(dirpath: str, it_str: str):
    # Exact float match first, e.g. "3.0_avg.csv"
    exact = os.path.join(dirpath, f"{it_str}_avg.csv")
    if os.path.isfile(exact):
        return exact
    # Integer variant fallback, e.g. "3_avg.csv"
    try:
        it_int = int(float(it_str))
        intp = os.path.join(dirpath, f"{it_int}_avg.csv")
        if os.path.isfile(intp):
            return intp
    except Exception:
        pass
    # Any *_avg.csv as last resort
    for fn in os.listdir(dirpath):
        if fn.lower().endswith("_avg.csv"):
            return os.path.join(dirpath, fn)
    return None

def read_two_vals(csv_path: str):
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        try:
            row = next(reader)
        except StopIteration:
            return None
        # Prefer known names
        if reader.fieldnames:
            cols = [c for c in PREFERRED_COLS if c in reader.fieldnames]
            if len(cols) >= 2:
                return str(row.get(cols[0], "")), str(row.get(cols[1], ""))
            # else first 2 fields
            if len(reader.fieldnames) >= 2:
                c1, c2 = reader.fieldnames[:2]
                return str(row.get(c1, "")), str(row.get(c2, ""))

        # Fallback for headerless/odd CSVs
        f.seek(0)
        raw = list(csv.reader(f))
        if len(raw) >= 2 and len(raw[1]) >= 2:
            return str(raw[1][0]), str(raw[1][1])
        return None

def main():
    rows = []  # (it_as_float_for_sort, it_str, v1, v2)

    # Iterate only immediate subfolders of PARENT
    if not os.path.isdir(PARENT):
        raise SystemExit(f"Parent folder not found: {PARENT}")

    for name in sorted(os.listdir(PARENT)):
        d = os.path.join(PARENT, name)
        if not os.path.isdir(d):
            continue

        it_str = extract_it(name)
        if not it_str:
            continue

        csv_path = find_avg_csv(d, it_str)
        if not csv_path:
            continue

        vals = read_two_vals(csv_path)
        if not vals:
            continue

        v1, v2 = vals
        try:
            it_sort = float(it_str)
        except Exception:
            it_sort = float('inf')
        rows.append((it_sort, it_str, v1, v2))

    # Sort numerically by it
    rows.sort(key=lambda x: x[0])

    # Write new workbook (no headers): Col A = it, B = val1, C = val2
    wb = Workbook()
    ws = wb.active
    ws.title = "Sheet1"

    for _, it_str, v1, v2 in rows:
        # write as int if .0, else keep the string
        try:
            itf = float(it_str)
            it_cell = int(itf) if abs(itf - int(itf)) < 1e-12 else itf
        except Exception:
            it_cell = it_str
        ws.append([it_cell, v1, v2])

    wb.save(OUT_XLSX)
    print(f"Done. Wrote {len(rows)} rows to {OUT_XLSX}")

if __name__ == "__main__":
    main()
