import pandas as pd
from datetime import datetime, time

TIMETABLE_PATH = "timetable/timetable.csv"

# ===============================
# PERIOD TIME DEFINITIONS
# ===============================
PERIODS = {
    "P1": (time(7, 10), time(8, 0)),
    "P2": (time(8, 0), time(8, 50)),

    # BREAK 1 → 08:50 – 09:20

    "P3": (time(9, 20), time(10, 10)),
    "P4": (time(10, 10), time(11, 0)),

    # BREAK 2 → 11:00 – 11:10

    "P5": (time(11, 10), time(12, 0)),
    "P6": (time(12, 0), time(12, 50)),

    # BREAK 3 → 12:50 – 13:00

    "P7": (time(13, 0), time(13, 50)),
    "P8": (time(13, 50), time(14, 40)),

    # BREAK 4 → 14:40 – 14:50

    "P9": (time(14, 50), time(15, 40)),

    # BREAK 5 → 15:40 – 15:50

    "P10": (time(15, 50), time(16, 40)),
    "P11": (time(16, 40), time(17, 30)),
}

# ===============================
# BREAK DEFINITIONS
# ===============================
BREAKS = {
    "BREAK1": (time(8, 50), time(9, 20), "P3"),
    "BREAK2": (time(11, 0), time(11, 10), "P5"),
    "BREAK3": (time(12, 50), time(13, 0), "P7"),
    "BREAK4": (time(14, 40), time(14, 50), "P9"),
    "BREAK5": (time(15, 40), time(15, 50), "P10"),
}

# ===============================
# CURRENT PERIOD FINDER
# ===============================
def get_current_period():
    now = datetime.now().time()

    for p, (start, end) in PERIODS.items():
        if start <= now < end:
            return p

    for b, (start, end, _) in BREAKS.items():
        if start <= now < end:
            return b

    return "OUTSIDE_COLLEGE_HOURS"

# ===============================
# ACCESS DECISION LOGIC
# ===============================
def is_student_allowed_now(student_id, current_period, category):
    """
    Returns:
    allowed (bool), reason (str)
    """

    # 🔴 RULE 1: Hostel students NEVER allowed
    if category.strip().lower() == "hostel":
        return False, "Hostel student – exit not allowed"

    # 🟢 Outside college hours
    if current_period == "OUTSIDE_COLLEGE_HOURS":
        return True, "Outside college hours"

    # Load timetable
    df = pd.read_csv(TIMETABLE_PATH)
    df["student_id"] = df["student_id"].astype(str)

    today = datetime.now().strftime("%A").upper()[:3]
    row = df[(df["student_id"] == student_id) & (df["day"] == today)]

    if row.empty:
        return True, "No timetable entry for today"

    # ===============================
    # NORMAL CLASS PERIOD
    # ===============================
    if current_period.startswith("P"):
        col = current_period.lower()

        if col not in row.columns:
            return True, "Period not configured"

        if int(row.iloc[0][col]) == 1:
            return False, "Class in progress"

        return True, "No class in this period"

    # ===============================
    # BREAK LOGIC
    # ===============================
    if current_period.startswith("BREAK"):
        _, _, next_period = BREAKS[current_period]
        next_col = next_period.lower()

        if next_col in row.columns and int(row.iloc[0][next_col]) == 1:
            return False, "Next period has class"

        return True, "No class now or next"

    # Fallback
    return True, "Allowed"
    