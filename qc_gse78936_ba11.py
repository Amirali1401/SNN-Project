from pathlib import Path
import gzip
import re

import pandas as pd
from pathlib import Path

COUNTS_FILE = Path(
    r"C:\Users\LENO\Desktop\deep learning\d9c877c2-0c1d-440e-8d82-71def6306ee3.gz"
)

METADATA_FILE = Path(
    r"C:\Users\LENO\Desktop\deep learning\91c378b3-8f00-4539-9bdb-c99a6a8b7c95.gz"
)

OUT_DIR = Path(
    r"C:\Users\LENO\Desktop\deep learning\GSE78936_BA11_QC"
)

OUT_DIR.mkdir(parents=True, exist_ok=True)


def read_metadata_field(field_name):
    prefix = field_name + "\t"

    with gzip.open(METADATA_FILE, "rt", encoding="utf-8-sig") as handle:
        for line in handle:
            if line.startswith(prefix):
                return [
                    value.strip().strip('"')
                    for value in line.rstrip("\r\n").split("\t")[1:]
                ]

    raise ValueError(f"فیلد پیدا نشد: {field_name}")


# خواندن شناسه‌های نمونه و اطلاعات فراداده
titles = read_metadata_field("!Sample_title")
gsm_ids = read_metadata_field("!Sample_geo_accession")

if len(titles) != len(gsm_ids):
    raise ValueError("تعداد عنوان نمونه‌ها با تعداد شناسه‌های GSM برابر نیست.")

metadata_rows = []
for title, gsm in zip(titles, gsm_ids):
    match = re.fullmatch(r"(BD|SZ|Control)_BA11_(\d+)", title)
    if match:
        diagnosis = match.group(1)
        sample_id = f"BA11_{match.group(2)}"

        metadata_rows.append({
            "sample_id": sample_id,
            "gsm": gsm,
            "title": title,
            "diagnosis": diagnosis,
            "region": "BA11",
        })

labels = pd.DataFrame(metadata_rows)

if len(labels) != 44:
    raise ValueError(f"به‌جای ۴۴ نمونه، {len(labels)} نمونهٔ BA11 پیدا شد.")

if labels["sample_id"].duplicated().any():
    raise ValueError("شناسهٔ نمونهٔ تکراری در فراداده پیدا شد.")


# خواندن ماتریس شمارش خام
with gzip.open(COUNTS_FILE, "rt", encoding="utf-8-sig") as handle:
    sample_names = handle.readline().rstrip("\r\n").split("\t")

counts = pd.read_csv(
    COUNTS_FILE,
    sep="\t",
    compression="gzip",
    header=None,
    skiprows=1,
    index_col=0,
    dtype={0: "string"},
)

counts.index.name = "gene_id"

if counts.shape[1] != len(sample_names):
    raise ValueError(
        f"تعداد ستون‌های داده ({counts.shape[1]}) با شناسه‌های نمونه "
        f"({len(sample_names)}) برابر نیست."
    )

counts.columns = sample_names

missing_samples = sorted(set(labels["sample_id"]) - set(counts.columns))
if missing_samples:
    raise ValueError(f"نمونه‌های BA11 در ماتریس شمارش پیدا نشدند: {missing_samples}")

# نمونه‌ها بر اساس شناسه انتخاب می‌شوند، نه جایگاه ستون
ba11_ids = labels["sample_id"].tolist()
ba11_counts = counts.loc[:, ba11_ids]

if ba11_counts.shape != (27112, 44):
    raise ValueError(f"ابعاد غیرمنتظرهٔ ماتریس BA11: {ba11_counts.shape}")

if ba11_counts.isna().any().any() or (ba11_counts < 0).any().any():
    raise ValueError("مقدار گمشده یا شمارش منفی در ماتریس پیدا شد.")


# ساخت جدول کنترل کیفیت
library_size = ba11_counts.sum(axis=0)
detected_gt0 = (ba11_counts > 0).sum(axis=0)
detected_ge10 = (ba11_counts >= 10).sum(axis=0)
zero_fraction = (ba11_counts == 0).mean(axis=0)

qc = labels.set_index("sample_id").copy()
qc["library_size"] = library_size
qc["detected_genes_gt0"] = detected_gt0
qc["detected_genes_ge10"] = detected_ge10
qc["zero_fraction"] = zero_fraction
qc["zero_percent"] = zero_fraction * 100
qc = qc.reset_index()


# فیلتر اولیهٔ ژن‌های کم‌بیان
cpm = ba11_counts.div(library_size, axis=1) * 1_000_000
keep_genes = (cpm >= 1).sum(axis=1) >= 12
filtered_counts = ba11_counts.loc[keep_genes]


# ذخیرهٔ خروجی‌ها؛ در دو فایل شمارش، هر سطر یک نمونه است
qc.to_csv(OUT_DIR / "BA11_QC.csv", index=False)
labels.to_csv(OUT_DIR / "BA11_labels.csv", index=False)

ba11_counts.T.to_csv(
    OUT_DIR / "BA11_counts_samples_x_features.csv",
    index_label="sample_id",
)

filtered_counts.T.to_csv(
    OUT_DIR / "BA11_counts_filtered_samples_x_features.csv",
    index_label="sample_id",
)

print("انجام شد.")
print("ابعاد ماتریس خام BA11:", ba11_counts.shape)
print("ژن‌های باقی‌مانده پس از فیلتر:", int(keep_genes.sum()))
print("تعداد نمونه‌ها در هر گروه:")
print(labels["diagnosis"].value_counts().to_string())
print("پوشهٔ خروجی:", OUT_DIR)
