import pandas as pd
import os

def create_editing_matrix(results_dir='results', metadata_path='SRR_Acc_List.txt'):
    # ۱. خواندن متادیتا برای داشتن لیست نمونه‌ها و برچسب‌ها (بیمار/سالم)
    metadata = pd.read_csv(metadata_path)
    
    # ۲. ایجاد لیستی برای ذخیره داده‌های هر نمونه
    all_samples_data = []
    
    # ۳. پیمایش فایل‌های خروجی REDItools
    for filename in os.listdir(results_dir):
        if filename.endswith(".csv") or filename.endswith(".txt"): # بسته به فرمت خروجی REDItools
            # خواندن فایل خروجی هر نمونه
            df = pd.read_csv(os.path.join(results_dir, filename), sep='\t')
            
            # استخراج شناسه نمونه از نام فایل
            sample_id = filename.split('.')[0]
            
            # استخراج نرخ ویرایش (معمولاً در ستونی مثل 'Editing_Level')
            # فرض بر این است که فایل شامل موقعیت ژنومی و نرخ ویرایش است
            sample_series = df.set_index('Position')['Editing_Level']
            sample_series.name = sample_id
            all_samples_data.append(sample_series)
            
    # ۴. ادغام (Merge) تمام نمونه‌ها در یک ماتریس
    matrix = pd.concat(all_samples_data, axis=1).T
    
    # ۵. مدیریت مقادیر گمشده (جایگذاری با ۰ یا میانگین)
    matrix = matrix.fillna(0)
    
    # ۶. ذخیره ماتریس نهایی برای آموزش مدل
    matrix.to_csv('final_editing_matrix.csv')
    print("ماتریس نهایی با موفقیت در فایل final_editing_matrix.csv ذخیره شد.")
    return matrix

# اجرای تابع
matrix = create_editing_matrix()
