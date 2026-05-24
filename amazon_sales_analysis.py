import pandas as pd
df=pd.read_csv('Amazon Sale Report.csv')
# print("First 5 rows of the dataset:")
# print(Df.head())
# print("Data Structure:")
# print(Df.info())
# print("Summary Statistics:")
# print(Df.describe())
print("Null Values in Each Column:")
print(df.isnull().sum())

print("Cleaning the dataset by dropping unnecessary columns...")

columns_to_drop = ['Unnamed: 22', 'fulfilled-by', 'promotion-ids']
df = df.drop(columns=columns_to_drop, errors='ignore')

df['Amount'] = df['Amount'].fillna(0)

df['currency'] = df['currency'].fillna('Unknown')

df['Courier Status'] = df['Courier Status'].fillna('Unknown')
df['ship-city'] = df['ship-city'].fillna('Unknown')
df['ship-state'] = df['ship-state'].fillna('Unknown')
df['ship-postal-code'] = df['ship-postal-code'].fillna('Unknown')
df['ship-country'] = df['ship-country'].fillna('Unknown')

print("\n--- CLEANING MERGED! NEW NULL COUNT: ---")
print(df.isnull().sum())

print("\n" + "="*40)
print("        ORDER STATUS ANALYSIS        ")
print("="*40)

# 1. Har Status ke total kitne orders hain (Value Counts)
print("--- All Order Status Counts ---")
status_counts = df['Status'].value_counts()
print(status_counts)
total_orders = len(df)
cancelled_orders = df[df['Status'] == 'Cancelled']
cancelled_count = len(cancelled_orders)

# 3. Percentage 
cancelled_percentage = (cancelled_count / total_orders) * 100

print("\n--- Cancelled Orders Summary ---")
print(f"Total Orders Placed: {total_orders:,}")
print(f"Total Cancelled Orders: {cancelled_count:,}")
print(f"Cancellation Rate: {cancelled_percentage:.2f}%")
# 1. Total Revenue aur Total Quantity calculate karein
total_sales = df['Amount'].sum()
total_qty = df['Qty'].sum()

print(f"Total Revenue Generated: INR {total_sales:,.2f}")
print(f"Total Items Sold: {total_qty:,}")

# 2. Top 5 Cities jahan sabse zyada orders gaye
print("\n--- Top 5 Cities by Order Volume ---")
top_cities = df['ship-city'].value_counts().head(5)
print(top_cities)

# 3. Top Product Categories jo sabse zyada biki hain
print("\n--- Top Selling Product Categories ---")
top_categories = df['Category'].value_counts().head(5)
print(top_categories)
# Cleaned data ko nayi CSV file mein save karein
df.to_csv('Amazon_Sale_Report_Cleaned.csv', index=False)
print("--- CLEANED DATA EXPORTED FOR POWER BI! ---")