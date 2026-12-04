"""Audit the legacy reference against verified primary numeric table rows."""

from argparse import ArgumentParser
from collections import Counter
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
import csv
import json

ROOT = Path(__file__).resolve().parents[2]
FROGER = "https://pubsonline.informs.org/doi/suppl/10.1287/trsc.2021.1111/suppl_file/trsc.2021.1111.sm1.pdf"
WANG = "https://chairelogistique.hec.ca/wp-content/uploads/2024/01/HEVRP.pdf"


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--sources", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with args.sources.open(newline="", encoding="utf-8") as handle:
        sources = list(csv.DictReader(handle))
    with (ROOT / "results/literature_bks_froger2021.csv").open(newline="", encoding="utf-8") as handle:
        legacy = {row["instance"]: Decimal(row["bks_h"]) for row in csv.DictReader(handle)}
    official = {path.stem for path in (ROOT / "dataset/montoya-et-al-2017").glob("*.xml")}
    ids = {row["instance_id"] for row in sources}
    if not ids == official or len(sources) != len(ids) or len(legacy) != 60:
        raise ValueError("Inconsistent benchmark or source coverage")
    counts = Counter()
    mismatches = []
    with (args.output / "references.csv").open("x", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("instance_id", "size", "reference_h", "units", "objective", "exact_status",
                         "method", "source", "table", "value_verification", "verified_date",
                         "froger_historical_bks_h", "froger_ils_h", "wang_author_ils_sp_h", "legacy_reference_h"))
        for row in sources:
            instance = row["instance_id"]
            size = int(row["size"])
            bks = Decimal(row["froger_bks_h"])
            ils = Decimal(row["froger_ils_best_h"])
            best = min(bks, ils)
            method = "BKS as reported" if bks <= ils else "ILS"
            source = FROGER
            table = row["froger_table"]
            verification = "VERIFIED_PUBLISHER_SUPPLEMENT"
            if row["wang_ils_sp_best_h"] != "NA":
                candidate = Decimal(row["wang_ils_sp_best_h"])
                assert Decimal(row["wang_reported_froger_ils_h"]) == ils, instance
                if candidate < best:
                    best, method, source, table = candidate, "ILS + set partitioning", WANG, row["wang_table"]
                    verification = "VERIFIED_AUTHOR_COPY"
                    counts["later_improvements"] += 1
                counts["matched_wang_rows"] += 1
            if instance in legacy:
                agrees = legacy[instance] == bks
                counts["legacy_agreement" if agrees else "legacy_disagreement"] += 1
                if not agrees:
                    mismatches.append(dict(instance_id=instance, legacy_h=str(legacy[instance]),
                                           froger_h=str(bks), froger_table=row["froger_table"]))
            counts[f"n{size}"] += 1
            writer.writerow((instance, size, str(best), "h", "travel_plus_charging", "UNKNOWN",
                             method, source, table, verification, "2026-12-04",
                             str(bks), str(ils), row["wang_ils_sp_best_h"], str(legacy.get(instance, "NA"))))
    audit = {"counts": dict(counts), "legacy_rows": len(legacy),
             "legacy_mismatches": mismatches,
             "source_rows_sha256": sha256(args.sources.read_bytes()).hexdigest(),
             "wang_exclusion": "C2 prints tc2c160s24ct4, which is absent from the official files. The Wang value for official tc2c160s24ct1 remains NA.",
             "note": "These historical reference results do not establish global optima or an up-to-date best-known set."}
    (args.output / "audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(audit["counts"])


if __name__ == "__main__":
    main()
