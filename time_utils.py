from datetime import datetime, time

# ===============================
# PERIOD TIME DEFINITIONS
# ===============================
PERIODS = {
    "P1": (time(7, 10), time(8, 0)),
    "P2": (time(8, 0), time(8, 50)),
    "BREAK1": (time(8, 50), time(9, 20)),
    "P3": (time(9, 20), time(10, 10)),
    "P4": (time(10, 10), time(11, 0)),
    "BREAK2": (time(11, 0), time(11, 10)),
    "P5": (time(11, 10), time(12, 0)),
    "P6": (time(12, 0), time(12, 50)),
    "BREAK3": (time(12, 50), time(13, 0)),
    "P7": (time(13, 0), time(13, 50)),
    "P8": (time(13, 50), time(14, 40)),
    "BREAK4": (time(14, 40), time(14, 50)),
    "P9": (time(14, 50), time(15, 40)),
    "BREAK5": (time(15, 40), time(15, 50)),
    "P10": (time(15, 50), time(16, 40)),
    "P11": (time(16, 40), time(17, 30)),
}

# ===============================
# CURRENT PERIOD FINDER
# ===============================
def get_current_period():
    now = datetime.now().time()

    for period, (start, end) in PERIODS.items():
        if start <= now < end:
            return period

    return "OUTSIDE_COLLEGE_HOURS"
