from pathlib import Path
import gzip
import re

import numpy as np
import pandas as pd


# مسیر کامل فایل مشخصات؛ مطابق نامی که در کد خودتان نوشته‌اید
METADATA_PATH = Path(
    r"C:\Users\LENO\Desktop\deep learning\91c378b3-8f00-4539-9bdb-c99a6a8b7c95.gz"
)

# مسیر کامل ماتریس شمارش
COUNTS_PATH = Path(
    r"C:\Users\LENO\Desktop\deep learning\d9c877c2-0c1d-440e-8d82-71def6306ee3.gz"
)

# مسیر کامل پوشه خروجی
OUTPUT_DIR = Path(
    r"C:\Users\LENO\Desktop\deep learning\GSE78936_BA11_ready"
)


def require_file(path, description):
    if not path.is_file():
        available = "\n".join(
            item.name
            for item in sorted(path.parent.glob("*.gz"))
            if item.is_file()
        )
        raise FileNotFoundError(
            f"{description} در مسیر تعیین‌شده پیدا نشد:\n{path}\n\n"
            "فایل‌های فشرده موجود در همان پوشه:\n"
            f"{available or 'هیچ فایل فشرده‌ای پیدا نشد.'}"
        )


def read_metadata(path):
    try:
        with gzip.open(path, "rt", encoding="utf-8-sig") as handle:
            text = handle.read()
    except (OSError, EOFError, UnicodeError) as error:
        raise ValueError(
            f"فایل مشخصات به‌صورت متن فشرده معتبر خوانده نشد:\n{path}"
        ) from error

    required_fields = {
        "!Series_geo_accession",
        "!Sample_title",
        "!Sample_geo_accession",
    }
    fields = {}

    for line in text.splitlines():
        cells = [cell.strip().strip('"') for cell in line.split("\t")]
        key = cells[0]

        if key in required_fields:
            if key in fields:
                raise ValueError(f"فیلد مشخصات تکراری است: {key}")
            fields[key] = cells[1:]

    missing = required_fields - set(fields)
    if missing:
        raise ValueError(
            f"فایل انتخاب‌شده مشخصات موردنیاز را ندارد:\n{path}\n"
            f"فیلدهای پیدا نشده: {', '.join(sorted(missing))}"
        )

    if fields["!Series_geo_accession"] != ["GSE78936"]:
        raise ValueError("فایل مشخصات متعلق به مطالعه موردنظر نیست.")

    titles = fields["!Sample_title"]
    gsms = fields["!Sample_geo_accession"]

    if len(titles) != 82 or len(gsms) != 82:
        raise ValueError(
            "تعداد نمونه‌های مشخصات مطابق انتظار نیست.\n"
            f"تعداد عنوان‌ها: {len(titles)}\n"
            f"تعداد شناسه‌ها: {len(gsms)}"
        )

    records = []

    for title, gsm in zip(titles, gsms):
        match = re.fullmatch(
            r"(BD|SZ|Control)_(BA11|BA9|BA24)_(\d+)",
            title,
        )
        if match is None:
            raise ValueError(f"عنوان نمونه قابل تشخیص نیست: {title}")

        diagnosis, region, number = match.groups()

        records.append({
            "sample_id": f"{region}_{number}",
            "gsm": gsm,
            "title": title,
            "diagnosis": diagnosis,
            "region": region,
        })

    metadata = pd.DataFrame(records).set_index("sample_id")

    if not metadata.index.is_unique:
        raise ValueError("شناسه نمونه‌ها در مشخصات تکراری است.")
    if not metadata["gsm"].is_unique:
        raise ValueError("شناسه مخزن نمونه‌ها تکراری است.")
    if not metadata["gsm"].str.fullmatch(r"GSM\d+").all():
        raise ValueError("شناسه مخزن بعضی نمونه‌ها معتبر نیست.")

    return metadata


def read_counts(path):
    # هدر این فایل فقط نام ۸۲ نمونه را دارد؛
    # ردیف‌های بعدی شامل شناسه ویژگی و سپس ۸۲ مقدار هستند.
    with gzip.open(path, "rt", encoding="utf-8-sig") as handle:
        first_line = handle.readline()

    sample_names = [
        item.strip().strip('"')
        for item in first_line.rstrip("\r\n").split("\t")
    ]

    if len(sample_names) != 82:
        raise ValueError(
            "تعداد نمونه‌های هدر ماتریس مطابق انتظار نیست: "
            f"{len(sample_names)}"
        )
    if any(not name for name in sample_names):
        raise ValueError("نام یکی از نمونه‌های ماتریس خالی است.")
    if len(set(sample_names)) != len(sample_names):
        raise ValueError("نام نمونه‌های ماتریس تکراری است.")

    counts = pd.read_csv(
        path,
        sep="\t",
        compression="gzip",
        encoding="utf-8-sig",
        skiprows=1,
        header=None,
        names=["feature_id", *sample_names],
        index_col="feature_id",
        dtype={"feature_id": "string"},
    )

    if counts.shape != (27112, 82):
        raise ValueError(
            f"ابعاد ماتریس شمارش مطابق انتظار نیست: {counts.shape}"
        )
    if counts.index.isna().any() or (counts.index == "").any():
        raise ValueError("شناسه یکی از ویژگی‌ها خالی است.")

    counts.index = counts.index.map(str)

    if not counts.index.is_unique:
        raise ValueError("شناسه ویژگی‌ها در ماتریس تکراری است.")

    try:
        values = counts.to_numpy(dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError("ماتریس شمارش دارای مقدار غیرعددی است.") from error

    if not np.isfinite(values).all():
        raise ValueError("ماتریس شمارش دارای مقدار خالی یا نامتناهی است.")
    if (values < 0).any():
        raise ValueError("ماتریس شمارش دارای مقدار منفی است.")
    if not np.equal(values, np.floor(values)).all():
        raise ValueError("ماتریس شمارش دارای مقدار غیرصحیح است.")

    return counts


def main():
    print("اسکریپت در حال اجرا:", Path(__file__).resolve())
    print("مسیر مشخصات:", METADATA_PATH)
    print("مسیر شمارش:", COUNTS_PATH)

    require_file(METADATA_PATH, "فایل مشخصات")
    require_file(COUNTS_PATH, "فایل شمارش")

    metadata = read_metadata(METADATA_PATH)
    print("مشخصات ۸۲ نمونه با موفقیت خوانده شد.")

    counts = read_counts(COUNTS_PATH)
    print("ماتریس شمارش با موفقیت خوانده شد.")

    missing = set(metadata.index) - set(counts.columns)
    extra = set(counts.columns) - set(metadata.index)

    if missing or extra:
        raise ValueError(
            "شناسه نمونه‌های مشخصات و ماتریس مطابق نیست.\n"
            f"نمونه‌های غایب در ماتریس: {sorted(missing)}\n"
            f"نمونه‌های اضافی در ماتریس: {sorted(extra)}"
        )

    # هم‌تراز کردن مشخصات با ترتیب ستون‌های ماتریس، بر اساس نام
    metadata = metadata.loc[counts.columns].copy()

    sample_ids = metadata.index[metadata["region"].eq("BA11")].tolist()
    labels = metadata.loc[sample_ids].copy()

    expected_groups = {"BD": 16, "SZ": 16, "Control": 12}
    actual_groups = labels["diagnosis"].value_counts().to_dict()

    if actual_groups != expected_groups:
        raise ValueError(
            "تعداد نمونه‌های هر گروه در ناحیه انتخاب‌شده درست نیست.\n"
            f"مقدار مورد انتظار: {expected_groups}\n"
            f"مقدار مشاهده‌شده: {actual_groups}"
        )

    # هر سطر یک نمونه و هر ستون یک ویژگی است.
    selected_counts = counts.loc[:, sample_ids].T.copy()
    selected_counts.index.name = "sample_id"
    selected_counts.columns.name = None
    labels.index.name = "sample_id"

    if not selected_counts.index.equals(labels.index):
        raise ValueError("ترتیب نمونه‌ها و برچسب‌ها مطابق نیست.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    counts_output = OUTPUT_DIR / "BA11_counts_samples_x_features.csv"
    labels_output = OUTPUT_DIR / "BA11_labels.csv"

    selected_counts.to_csv(counts_output)
    labels.to_csv(labels_output)

    # بررسی اینکه ذخیره و بازخوانی، داده‌ها و ترتیب را تغییر نداده باشد
    restored_counts = pd.read_csv(counts_output, index_col=0)
    restored_labels = pd.read_csv(labels_output, index_col=0)

    if restored_counts.index.tolist() != selected_counts.index.tolist():
        raise ValueError("ترتیب نمونه‌ها در خروجی شمارش تغییر کرده است.")
    if restored_counts.columns.tolist() != selected_counts.columns.tolist():
        raise ValueError("ترتیب ویژگی‌ها در خروجی شمارش تغییر کرده است.")

    np.testing.assert_array_equal(
        restored_counts.to_numpy(),
        selected_counts.to_numpy(),
    )
    pd.testing.assert_frame_equal(restored_labels, labels)

    print("\nآماده‌سازی و بررسی خروجی‌ها موفق بود.")
    print("تعداد نمونه‌های انتخاب‌شده:", selected_counts.shape[0])
    print("تعداد ویژگی‌ها:", selected_counts.shape[1])
    print("تعداد هر گروه:", actual_groups)
    print("فایل شمارش خروجی:", counts_output)
    print("فایل برچسب‌ها:", labels_output)


if __name__ == "__main__":
    main()
