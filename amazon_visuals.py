import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

print("\n" + "="*40)
print("        LOADING CLEANED DATA        ")
print("="*40)

# 1. Ab hum direct apni saaf ki hui file load karenge
df = pd.read_csv('Amazon_Sale_Report_Cleaned.csv', low_memory=False)

# 2. Variables calculate karein (Kyunki data clean hai, direct chalega)
top_categories = df['Category'].value_counts().head(5)
top_statuses = df['Status'].value_counts().head(5)

print("\n" + "="*40)
print("        GENERATING VISUALIZATIONS        ")
print("="*40)

# ---- GRAPH 1: Top Selling Categories (Bar Chart) ----
plt.figure(figsize=(10, 6))

sns.barplot(x=top_categories.values, y=top_categories.index, palette='viridis')

plt.title('Top 5 Selling Product Categories on Amazon', fontsize=14, fontweight='bold')
plt.xlabel('Number of Orders', fontsize=12)
plt.ylabel('Category', fontsize=12)
plt.tight_layout()

plt.savefig('top_categories.png')
plt.close()
print("1. 'top_categories.png' save ho gaya hai!")


# ---- GRAPH 2: Order Status Distribution (Pie Chart) ----
plt.figure(figsize=(8, 8))

plt.pie(top_statuses.values, labels=top_statuses.index, autopct='%1.1f%%', 
        startangle=140, colors=sns.color_palette('pastel'))

plt.title('Order Status Share (Top 5)', fontsize=14, fontweight='bold')
plt.tight_layout()

plt.savefig('order_status_pie.png')
plt.close()
print("2. 'order_status_pie.png' save ho gaya hai!")

# ---- GRAPH 3: Sales Distribution (Histogram) ----
plt.figure(figsize=(10, 6))

# Sirf positive amounts select kar rahe hain
paid_orders = df[df['Amount'] > 0]

# Koshish karein ke bohot baray outliers chart ko kharab na karein, isliye 95th percentile tak dekhte hain
amount_threshold = paid_orders['Amount'].quantile(0.95)
filtered_amounts = paid_orders[paid_orders['Amount'] <= amount_threshold]

sns.histplot(filtered_amounts['Amount'], bins=30, kde=True, color='purple')

plt.title('Distribution of Order Amounts (Up to 95th Percentile)', fontsize=14, fontweight='bold')
plt.xlabel('Order Amount (INR)', fontsize=12)
plt.ylabel('Number of Orders', fontsize=12)
plt.tight_layout()

plt.savefig('amount_distribution.png')
plt.close()
print("3. 'amount_distribution.png' save ho gaya hai!")


# ---- GRAPH 4: Daily Sales Trend (Line Chart) ----
plt.figure(figsize=(12, 6))

# Date column ko sahi format mein convert karte hain taakay graph sahi bane
paid_orders['Date'] = pd.to_datetime(paid_orders['Date'], errors='coerce')

# Date ke mutabiq total sales ka sum nikalte hain
daily_sales = paid_orders.groupby('Date')['Amount'].sum().reset_index()

# Line plot draw karte hain
sns.lineplot(data=daily_sales, x='Date', y='Amount', color='red', linewidth=2, marker='o')

plt.title('Daily Total Sales Trend', fontsize=14, fontweight='bold')
plt.xlabel('Date', fontsize=12)
plt.ylabel('Total Sales (INR)', fontsize=12)
plt.xticks(rotation=45) # Dates ko thoda terha karte hain taakay parhi jayein
plt.tight_layout()

plt.savefig('daily_sales_trend.png')
plt.close()
print("4. 'daily_sales_trend.png' save ho gaya hai!")

print("\n--- NAYE CHARTS BHI TAYAR HAIN! ---")

print("\n--- SARI VISUALIZATIONS TAYAR HAIN! ---")