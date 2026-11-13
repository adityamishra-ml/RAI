
# import pandas as pd
# import matplotlib.pyplot as plt
# import seaborn as sns

# # ==========================================
# # Configuration
# # ==========================================

# CSV_FILE = "/home/aditya.m11/tcs/p1_rai/sample_set.csv" 

# sns.set_theme(style="whitegrid", palette="muted")


# # ==========================================
# # Load CSV
# # ==========================================

# df = pd.read_csv(CSV_FILE)

# # Remove leading/trailing whitespace from column names
# df.columns = df.columns.str.strip()

# print(f"Total number of papers: {len(df)}")


# # ==========================================
# # 1. Venue Group Distribution
# # ==========================================

# venue_counts = (
#     df["Venue group"]
#     .dropna()
#     .astype(str)
#     .str.strip()
#     .value_counts()
#     .sort_values(ascending=True)
# )

# plt.figure(figsize=(11, max(5, len(venue_counts) * 0.4)))

# venue_counts.plot(kind="barh")

# plt.xlabel("Number of Papers", fontsize=12)
# plt.ylabel("Venue Group", fontsize=12)
# plt.title("Distribution of Papers Across Venue Groups", fontsize=14)

# for i, value in enumerate(venue_counts):
#     plt.text(value, i, f" {value}", va="center", fontsize=9)

# plt.tight_layout()
# plt.savefig("venue_distribution.png", dpi=300, bbox_inches="tight")
# plt.show()


# # ==========================================
# # 2. Publication Year Distribution
# # ==========================================

# # Convert Published column to datetime
# published = pd.to_datetime(df["Published"], errors="coerce")

# # Extract publication year
# df["Publication Month"] = published.dt.month

# month_counts = (
#     df["Publication Month"]
#     .dropna()
#     .astype(int)
#     .value_counts()
#     .sort_index()
# )

# plt.figure(figsize=(11, 6))

# month_counts.plot(kind="bar")

# plt.xlabel("Publication Month", fontsize=12)
# plt.ylabel("Number of Papers", fontsize=12)
# plt.title("Temporal Distribution of Published Papers", fontsize=14)

# plt.xticks(rotation=45)

# for i, value in enumerate(month_counts):
#     plt.text(i, value, str(value), ha="center", va="bottom", fontsize=9)

# plt.tight_layout()
# plt.savefig("publication_month_distribution.png", dpi=300, bbox_inches="tight")
# plt.show()


# # ==========================================
# # 3. GPU Class Distribution
# # ==========================================

# gpu_counts = (
#     df["GPU class"]
#     .dropna()
#     .astype(str)
#     .str.strip()
#     .value_counts()
#     .sort_values(ascending=True)
# )

# plt.figure(figsize=(12, max(5, len(gpu_counts) * 0.4)))

# gpu_counts.plot(kind="barh")

# plt.xlabel("Number of Papers", fontsize=12)
# plt.ylabel("GPU Class", fontsize=12)
# plt.title("Distribution of GPU Classes Across Papers", fontsize=14)

# for i, value in enumerate(gpu_counts):
#     plt.text(value, i, f" {value}", va="center", fontsize=9)

# plt.tight_layout()
# plt.savefig("gpu_class_distribution.png", dpi=300, bbox_inches="tight")
# plt.show()


# # ==========================================
# # Summary
# # ==========================================

# print("\n========== VENUE DISTRIBUTION ==========")
# print(venue_counts.sort_values(ascending=False))

# print("\n========== PUBLICATION YEAR DISTRIBUTION ==========")
# print(month_counts)

# print("\n========== GPU CLASS DISTRIBUTION ==========")
# print(gpu_counts.sort_values(ascending=False))

# print("\nAll plots saved successfully!")



import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================
# Configuration
# ==========================================

CSV_FILE = "/home/aditya.m11/tcs/p1_rai/sample_set.csv"

sns.set_theme(style="whitegrid", palette="muted")


# ==========================================
# Load CSV
# ==========================================

df = pd.read_csv(CSV_FILE)

# Remove leading/trailing whitespace from column names
df.columns = df.columns.str.strip()

print(f"Total number of papers: {len(df)}")


# ==========================================
# 1. Venue Group Distribution
# ==========================================

venue_counts = (
    df["Venue group"]
    .dropna()
    .astype(str)
    .str.strip()
    .value_counts()
    .sort_values(ascending=True)
)

plt.figure(figsize=(11, max(5, len(venue_counts) * 0.4)))

venue_counts.plot(kind="barh")

plt.xlabel("Number of Papers", fontsize=12)
plt.ylabel("Venue Group", fontsize=12)
plt.title("Distribution of Papers Across Venue Groups", fontsize=14)

for i, value in enumerate(venue_counts):
    plt.text(value, i, f" {value}", va="center", fontsize=9)

plt.tight_layout()
plt.savefig("venue_distribution.png", dpi=300, bbox_inches="tight")
plt.show()


# ==========================================
# 2. Publication Month-Year Distribution
# ==========================================

# Convert Published column to datetime
published = pd.to_datetime(df["Published"], errors="coerce")

# Extract month-year
df["Publication Month-Year"] = published.dt.to_period("M")

# Count papers per month
month_counts = (
    df["Publication Month-Year"]
    .dropna()
    .value_counts()
    .sort_index()
)

if not month_counts.empty:

    # Include months with zero papers
    all_months = pd.period_range(
        start=month_counts.index.min(),
        end=month_counts.index.max(),
        freq="M"
    )

    month_counts = month_counts.reindex(all_months, fill_value=0)

    # Format labels: Jan 2025, Feb 2025, ...
    month_labels = month_counts.index.strftime("%b %Y")

    plt.figure(figsize=(max(12, len(month_counts) * 0.5), 6))

    plt.bar(month_labels, month_counts.values)

    plt.xlabel("Publication Month", fontsize=12)
    plt.ylabel("Number of Papers", fontsize=12)
    plt.title("Temporal Distribution of Published Papers", fontsize=14)

    plt.xticks(rotation=60, ha="right")

    # Add count labels
    for i, value in enumerate(month_counts.values):
        if value > 0:
            plt.text(
                i, value, str(value),
                ha="center", va="bottom", fontsize=8
            )

    plt.tight_layout()
    plt.savefig(
        "publication_month_distribution.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.show()

else:
    print("No valid publication dates found!")


# ==========================================
# 3. GPU Class Distribution
# ==========================================

gpu_counts = (
    df["GPU class"]
    .dropna()
    .astype(str)
    .str.strip()
    .value_counts()
    .sort_values(ascending=True)
)

plt.figure(figsize=(12, max(5, len(gpu_counts) * 0.4)))

gpu_counts.plot(kind="barh")

plt.xlabel("Number of Papers", fontsize=12)
plt.ylabel("GPU Class", fontsize=12)
plt.title("Distribution of GPU Classes Across Papers", fontsize=14)

for i, value in enumerate(gpu_counts):
    plt.text(value, i, f" {value}", va="center", fontsize=9)

plt.tight_layout()
plt.savefig("gpu_class_distribution.png", dpi=300, bbox_inches="tight")
plt.show()


# ==========================================
# 4. Summary
# ==========================================

print("\n========== VENUE DISTRIBUTION ==========")
print(venue_counts.sort_values(ascending=False))

print("\n========== PUBLICATION MONTH-YEAR DISTRIBUTION ==========")
print(month_counts)

print("\n========== GPU CLASS DISTRIBUTION ==========")
print(gpu_counts.sort_values(ascending=False))

print("\nAll plots saved successfully!")
