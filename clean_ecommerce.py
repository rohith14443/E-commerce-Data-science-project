"""
=============================================================
  E-COMMERCE DATASET: COMPLETE DATA CLEANING & PREPROCESSING
  Senior Data Analyst Internship Task
=============================================================
"""
import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

pd.set_option('display.max_columns', None)
pd.set_option('display.width', 120)
pd.set_option('display.float_format', '{:.2f}'.format)

print("=" * 70)
print("  E-COMMERCE DATASET - COMPLETE DATA CLEANING & PREPROCESSING REPORT")
print("=" * 70)

# ============================================================
# SECTION 1: DATASET INSPECTION
# ============================================================
print("\n" + "=" * 70)
print("  SECTION 1: DATASET INSPECTION")
print("=" * 70)

df = pd.read_csv(r"e:\Task 1\data.csv")

print("\n[>>] First 10 rows of the dataset:")
print(df.head(10).to_string(index=True))

print(f"\n[>>] Dataset Shape: {df.shape[0]} rows x {df.shape[1]} columns")

print("\n[>>] Column Names:")
for i, col in enumerate(df.columns, 1):
    print(f"  {i:02d}. {col}")

print("\n[>>] Data Types per Column:")
print(df.dtypes.to_string())

print("\n[>>] Column Classification & Description:")
col_info = {
    "Order ID":        ("Identifier",   "Unique batch/transaction identifier per order"),
    "Customer ID":     ("Identifier",   "Unique identifier for each customer"),
    "Product Name":    ("Categorical",  "Name of the product purchased"),
    "Category":        ("Categorical",  "Product category (Clothing, Electronics, Furniture)"),
    "Quantity":        ("Numerical",    "Number of units purchased per transaction"),
    "Unit Price":      ("Numerical",    "Price per single unit of product (in currency)"),
    "Total Amount":    ("Numerical",    "Total transaction value (should = Qty x Unit Price)"),
    "Order Date":      ("Date/Time",    "Date on which the order was placed"),
    "Payment Mode":    ("Categorical",  "Payment method (Cash, UPI, Debit/Credit Card)"),
    "Delivery Status": ("Categorical",  "Current delivery status of the order"),
    "City or Region":  ("Categorical",  "Geographic location of the customer/delivery")
}
print(f"\n  {'Column':<20} {'Type':<15} {'Description'}")
print("  " + "-" * 80)
for col, (dtype, desc) in col_info.items():
    print(f"  {col:<20} {dtype:<15} {desc}")

print("\n[>>] Statistical Summary (Numerical columns):")
print(df[['Quantity', 'Unit Price', 'Total Amount']].describe().to_string())

print("\n[>>] Unique value counts (Categorical columns):")
for col in ['Category', 'Payment Mode', 'Delivery Status', 'City or Region']:
    print(f"\n  [{col}] - {df[col].nunique()} unique values:")
    print(f"  {df[col].value_counts().to_dict()}")

# ============================================================
# SECTION 2: MISSING VALUE ANALYSIS
# ============================================================
print("\n" + "=" * 70)
print("  SECTION 2: MISSING VALUE ANALYSIS")
print("=" * 70)

missing_count = df.isnull().sum()
missing_pct   = (missing_count / len(df) * 100).round(2)
missing_df    = pd.DataFrame({
    'Column':        df.columns,
    'Missing Count': missing_count.values,
    'Missing %':     missing_pct.values,
    'Data Type':     df.dtypes.values
}).reset_index(drop=True)

print("\n[>>] Missing Value Summary Table:")
print(missing_df.to_string(index=False))

total_missing = missing_count.sum()
print(f"\n  Total missing cells: {total_missing}")

if total_missing == 0:
    print("  [OK] No missing values detected in the dataset.")
else:
    print("\n[>>] Recommended Handling Strategies:")
    for col in df.columns:
        if missing_count[col] > 0:
            if df[col].dtype in ['float64', 'int64']:
                strategy = "Fill with Median (robust to outliers)"
            elif 'Date' in col:
                strategy = "Attempt format correction; drop if irrecoverable"
            else:
                strategy = "Fill with Mode or 'Unknown' if mode is ambiguous"
            print(f"  * {col}: {missing_count[col]} missing ({missing_pct[col]}%) -> {strategy}")

# ============================================================
# SECTION 3: DUPLICATE RECORD ANALYSIS
# ============================================================
print("\n" + "=" * 70)
print("  SECTION 3: DUPLICATE RECORD ANALYSIS")
print("=" * 70)

full_dups = df.duplicated().sum()
print(f"\n[>>] Fully Duplicated Rows (all columns identical): {full_dups}")

order_id_counts = df['Order ID'].value_counts()
repeated_orders = order_id_counts[order_id_counts > 1]
print(f"\n[>>] Order IDs appearing more than once: {len(repeated_orders)}")
print(f"  (Expected - one Order ID can contain multiple line items / products)")
print(f"\n  Top 10 most frequent Order IDs:")
print(f"  {repeated_orders.head(10).to_dict()}")

cust_counts = df['Customer ID'].value_counts()
repeated_custs = cust_counts[cust_counts > 1]
print(f"\n[>>] Customer IDs appearing more than once: {len(repeated_custs)}")
print(f"  (Each row has a unique Customer ID per line item - repeats = data concern)")

# Find true duplicates
true_dup_mask = df.duplicated(
    subset=['Order ID', 'Customer ID', 'Product Name', 'Quantity', 'Unit Price'],
    keep='first'
)
true_dup_count = true_dup_mask.sum()
print(f"\n[>>] Confirmed True Duplicates (same Order+Customer+Product+Qty+Price): {true_dup_count}")

if true_dup_count > 0:
    print("  Sample duplicate rows:")
    dup_keys = df[df.duplicated(
        subset=['Order ID', 'Customer ID', 'Product Name', 'Quantity', 'Unit Price'],
        keep=False
    )]
    print(dup_keys.head(10).to_string())

# ============================================================
# SECTION 4: DATA VALIDATION CHECKS
# ============================================================
print("\n" + "=" * 70)
print("  SECTION 4: DATA VALIDATION CHECKS")
print("=" * 70)

# -- 4.1 Quantity Validation --
print("\n--- 4.1 Quantity Validation ---")
neg_qty  = (df['Quantity'] < 0).sum()
zero_qty = (df['Quantity'] == 0).sum()
print(f"  Negative quantities : {neg_qty}")
print(f"  Zero quantities     : {zero_qty}")
if neg_qty + zero_qty == 0:
    print("  [OK] All Quantity values are positive and valid.")
else:
    print(f"  [ACTION] Remove or flag {neg_qty + zero_qty} records with Qty <= 0.")

# -- 4.2 Unit Price Validation --
print("\n--- 4.2 Unit Price Validation ---")
neg_price  = (df['Unit Price'] < 0).sum()
zero_price = (df['Unit Price'] == 0).sum()
q1  = df['Unit Price'].quantile(0.25)
q3  = df['Unit Price'].quantile(0.75)
iqr = q3 - q1
lower_b = q1 - 3 * iqr
upper_b = q3 + 3 * iqr
price_outliers = ((df['Unit Price'] < lower_b) | (df['Unit Price'] > upper_b)).sum()
print(f"  Negative prices          : {neg_price}")
print(f"  Zero prices              : {zero_price}")
print(f"  IQR Outliers (x3 factor) : {price_outliers}")
print(f"  Price Range              : {df['Unit Price'].min():.2f} - {df['Unit Price'].max():.2f}")
print(f"  Mean: {df['Unit Price'].mean():.2f} | Median: {df['Unit Price'].median():.2f}")

# -- 4.3 Total Amount Validation --
print("\n--- 4.3 Total Amount Validation (Qty x Unit Price) ---")
df['Calculated Total'] = (df['Quantity'] * df['Unit Price']).round(0)
df['Total Amount Rounded'] = df['Total Amount'].round(0)
mismatch_mask  = df['Calculated Total'] != df['Total Amount Rounded']
mismatch_count = mismatch_mask.sum()
print(f"  Total Amount mismatches: {mismatch_count} (tolerance: +-1 due to rounding)")
if mismatch_count > 0:
    print(f"\n  Sample mismatches:")
    sample_mis = df[mismatch_mask][['Order ID', 'Product Name', 'Quantity',
                                    'Unit Price', 'Total Amount', 'Calculated Total']].head(10)
    print(sample_mis.to_string(index=False))

# -- 4.4 Date Validation --
print("\n--- 4.4 Date Validation ---")
df['Order Date'] = pd.to_datetime(df['Order Date'], errors='coerce')
invalid_dates = df['Order Date'].isnull().sum()
print(f"  Invalid / unparseable dates: {invalid_dates}")
print(f"  Date Range: {df['Order Date'].min().date()} --> {df['Order Date'].max().date()}")
if invalid_dates == 0:
    print("  [OK] All dates parsed successfully to datetime format.")
else:
    print(f"  [ACTION] {invalid_dates} dates could not be parsed - will drop.")

# -- 4.5 Delivery Status Validation --
print("\n--- 4.5 Delivery Status Validation ---")
print(f"  Raw unique values: {sorted(df['Delivery Status'].dropna().unique())}")
df['Delivery Status'] = df['Delivery Status'].str.strip().str.title()
print(f"  After standardisation: {sorted(df['Delivery Status'].dropna().unique())}")
print(f"\n  Value counts (cleaned):")
print(df['Delivery Status'].value_counts().to_string())

# -- 4.6 Category Validation --
print("\n--- 4.6 Category Validation ---")
print(f"  Raw unique Category values: {sorted(df['Category'].dropna().unique())}")
df['Category'] = df['Category'].str.strip().str.title()
print(f"  After standardisation: {sorted(df['Category'].dropna().unique())}")

# -- 4.7 Payment Mode Validation --
print("\n--- 4.7 Payment Mode Validation ---")
print(f"  Raw unique Payment Mode values: {sorted(df['Payment Mode'].dropna().unique())}")
df['Payment Mode'] = df['Payment Mode'].str.strip().str.title()
df['Payment Mode'] = df['Payment Mode'].replace({'Upi': 'UPI'})  # Fix abbreviation casing
print(f"  After standardisation: {sorted(df['Payment Mode'].dropna().unique())}")

# -- 4.8 Product Name / City --
print("\n--- 4.8 Product Name & City Standardisation ---")
df['Product Name'] = df['Product Name'].str.strip().str.title()
df['City or Region'] = df['City or Region'].str.strip().str.title()
print(f"  Product Names (sample): {sorted(df['Product Name'].dropna().unique())[:10]}")
print(f"  Cities: {sorted(df['City or Region'].dropna().unique())}")

# ============================================================
# SECTION 5: DATA CLEANING IMPLEMENTATION
# ============================================================
print("\n" + "=" * 70)
print("  SECTION 5: DATA CLEANING IMPLEMENTATION")
print("=" * 70)

original_shape = df.shape
print(f"\n  Original shape before cleaning: {original_shape[0]} rows x {original_shape[1]} columns")
cleaning_log = []

# Step 1: Handle missing values
before_mv = df.isnull().sum().sum()
for col in df.columns:
    if df[col].isnull().sum() > 0:
        if df[col].dtype in ['float64', 'int64']:
            fill_val = df[col].median()
            df[col].fillna(fill_val, inplace=True)
            cleaning_log.append(f"Filled {col} NaN with median ({fill_val:.2f})")
        elif 'Date' in col:
            df.dropna(subset=[col], inplace=True)
            cleaning_log.append(f"Dropped rows with missing {col}")
        else:
            mode_val = df[col].mode()[0] if not df[col].mode().empty else 'Unknown'
            df[col].fillna(mode_val, inplace=True)
            cleaning_log.append(f"Filled '{col}' NaN with mode ({mode_val})")
after_mv = df.isnull().sum().sum()
print(f"\n  [Step 1] Missing Values: {before_mv} --> {after_mv}")

# Step 2: Remove true duplicates
before_dup = len(df)
df_before_dedup = df.copy()
df.drop_duplicates(
    subset=['Order ID', 'Customer ID', 'Product Name', 'Quantity', 'Unit Price'],
    keep='first', inplace=True
)
after_dup  = len(df)
removed_dups = before_dup - after_dup
cleaning_log.append(f"Removed {removed_dups} confirmed duplicate rows")
print(f"  [Step 2] Duplicate Removal: {before_dup} --> {after_dup} (removed: {removed_dups})")

# Step 3: Remove rows with invalid Quantity or Price
before_inv = len(df)
df = df[(df['Quantity'] > 0) & (df['Unit Price'] > 0)].copy()
after_inv  = len(df)
removed_inv = before_inv - after_inv
cleaning_log.append(f"Removed {removed_inv} rows with Qty <= 0 or Price <= 0")
print(f"  [Step 3] Invalid Qty/Price Removal: {before_inv} --> {after_inv} (removed: {removed_inv})")

# Step 4: Recalculate Total Amount
df['Total Amount'] = (df['Quantity'] * df['Unit Price']).round(2)
cleaning_log.append("Recalculated Total Amount = Quantity x Unit Price (2 dp)")
print(f"  [Step 4] Total Amount recalculated for all rows.")

# Step 5: Standardise categoricals
for col in ['Delivery Status', 'Category', 'Payment Mode', 'Product Name', 'City or Region']:
    df[col] = df[col].str.strip().str.title()
df['Payment Mode'] = df['Payment Mode'].replace({'Upi': 'UPI'})  # Fix abbreviation
cleaning_log.append("Standardised categorical columns to Title Case; fixed UPI abbreviation")
print(f"  [Step 5] Categorical columns standardised.")

# Step 6: Fix data types
df['Order Date'] = pd.to_datetime(df['Order Date'])
df['Quantity']   = df['Quantity'].astype(int)
cleaning_log.append("Order Date -> datetime, Quantity -> int")
print(f"  [Step 6] Data types corrected.")

# Step 7: Drop helper columns
for col in ['Calculated Total', 'Total Amount Rounded']:
    if col in df.columns:
        df.drop(columns=[col], inplace=True)

# ============================================================
# SECTION 5B: BEFORE vs AFTER MISSING VALUE COMPARISON
# ============================================================
print("\n[>>] Before vs After Missing Value Comparison:")
orig_df_reload = pd.read_csv(r"e:\Task 1\data.csv")
before_series = orig_df_reload.isnull().sum()
after_series  = df.isnull().sum()
comp = pd.DataFrame({
    'Column':  before_series.index,
    'Before':  before_series.values,
    'After':   [after_series.get(col, 0) for col in before_series.index]
})
print(comp.to_string(index=False))

# ============================================================
# SECTION 6: SAVE CLEANED DATASET
# ============================================================
output_path = r"e:\Task 1\cleaned_ecommerce_dataset.csv"
df.to_csv(output_path, index=False)
print(f"\n  [SAVED] Cleaned dataset saved to: {output_path}")

# ============================================================
# SECTION 7: FINAL DATASET SUMMARY
# ============================================================
print("\n" + "=" * 70)
print("  SECTION 7: FINAL DATASET SUMMARY")
print("=" * 70)

orig_df = pd.read_csv(r"e:\Task 1\data.csv")
print(f"\n  Original Rows     : {orig_df.shape[0]}")
print(f"  Original Columns  : {orig_df.shape[1]}")
print(f"\n  Final Rows        : {df.shape[0]}")
print(f"  Final Columns     : {df.shape[1]}")
print(f"\n  Total Rows Removed: {orig_df.shape[0] - df.shape[0]}")
print(f"  Remaining Missing : {df.isnull().sum().sum()}")

print("\n[>>] Cleaning Actions Log:")
for i, action in enumerate(cleaning_log, 1):
    print(f"  {i}. {action}")

print("\n[>>] Final Data Types:")
print(df.dtypes.to_string())

print("\n[>>] Final Statistical Summary:")
print(df.describe(include='all').to_string())

print("\n[>>] Final Delivery Status Distribution:")
print(df['Delivery Status'].value_counts().to_string())

print("\n[>>] Final Category Distribution:")
print(df['Category'].value_counts().to_string())

print("\n[>>] Final Payment Mode Distribution:")
print(df['Payment Mode'].value_counts().to_string())

print("\n" + "=" * 70)
print("  DATA CLEANING PIPELINE COMPLETE!")
print("=" * 70)
print(f"\n  Cleaned CSV saved --> {output_path}")
print()
