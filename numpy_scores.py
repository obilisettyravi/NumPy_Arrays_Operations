import numpy as np

# ==========================================
# Task 1 — Generate and Inspect the Data
# ==========================================

np.random.seed(42)

# Generate a 2D NumPy array of shape (5, 4) with integers between 50 and 100 (inclusive)
# Note: np.random.randint upper bound is exclusive, so we use 101
scores = np.random.randint(50, 101, size=(5, 4))

print("--- Task 1: Data Generation and Inspection ---")
print("Scores Array:\n", scores)

# 1. The score of the 3rd student in the 2nd subject
# Python is 0-indexed: 3rd student = index 2, 2nd subject = index 1
score_3rd_student_2nd_subject = scores[2, 1]
print(f"\nScore of 3rd student in 2nd subject: {score_3rd_student_2nd_subject}")

# 2. All scores of the last 2 students (all subjects)
# Rows 3 and 4 (indices 3:), all columns (:)
last_2_students = scores[3:, :]
print(f"\nScores of last 2 students:\n{last_2_students}")

# 3. All scores for the first 3 students in subjects 2 and 3 only
# Rows 0, 1, 2 (indices :3), Columns 1, 2 (indices 1:3)
first_3_students_subj_2_3 = scores[:3, 1:3]
print(f"\nFirst 3 students, subjects 2 and 3:\n{first_3_students_subj_2_3}")


# ==========================================
# Task 2 — Analyze with Broadcasting
# ==========================================

print("\n--- Task 2: Analysis with Broadcasting ---")

# 1. Compute the column-wise mean (average score per subject), rounded to 2 decimal places
# axis=0 means we calculate the mean down the rows (for each column)
col_means = np.round(np.mean(scores, axis=0), 2)
print(f"Column-wise means: {col_means}")

# 2. Add a curve to the scores by adding [5, 3, 7, 2] to every student's row
# Broadcasting allows adding a 1D array (4,) to a 2D array (5, 4)
curve_values = np.array([5, 3, 7, 2])
curved_scores = scores + curve_values

# Ensure no score exceeds 100 after curving
curved_scores = np.clip(curved_scores, 0, 100)
print(f"\nCurved Scores:\n{curved_scores}")

# 3. Compute the row-wise max of curved_scores (best subject score per student)
# axis=1 means we calculate the max across the columns (for each row)
row_max_scores = np.max(curved_scores, axis=1)
print(f"Row-wise max scores (Best subject per student): {row_max_scores}")


# ==========================================
# Task 3 — Normalize and Identify
# ==========================================

print("\n--- Task 3: Normalization and Identification ---")

# 1. Normalize each student's scores to a 0–1 scale using min-max normalization per row
# Formula: (score - row_min) / (row_max - row_min)
# We need keepdims=True to ensure the min/max arrays broadcast correctly against the 2D scores array
row_mins = np.min(curved_scores, axis=1, keepdims=True)
row_maxs = np.max(curved_scores, axis=1, keepdims=True)

# Avoid division by zero if a student has identical scores in all subjects (though unlikely with random data)
# We add a small epsilon to the denominator to prevent NaN/Inf, or handle it logically.
# For this simulation, we assume valid variance, but standard practice handles the 0 case.
denominator = row_maxs - row_mins
# If denominator is 0, the normalized value is 0 (or undefined, but 0 is safe for display)
normalized = np.where(denominator == 0, 0, (curved_scores - row_mins) / denominator)

print(f"Normalized Scores:\n{normalized}")

# 2. Identify the student index (row) and subject index (column) of the single highest value
# np.argmax returns the flat index of the maximum value
flat_max_index = np.argmax(normalized)
# np.unravel_index converts the flat index back to (row, col) tuple
max_row, max_col = np.unravel_index(flat_max_index, normalized.shape)
print(f"\nHighest normalized value found at Student Index: {max_row}, Subject Index: {max_col}")

# 3. Extract all scores from curved_scores that are strictly above 90 as a 1D array
# Boolean masking
high_scores = curved_scores[curved_scores > 90]
print(f"\nScores strictly above 90: {high_scores}")
