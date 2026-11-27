"""python -m driftmon"""
import warnings

import pandas as pd

from driftmon.data import EVENTS, reference, week
from driftmon.experiments import false_alarms, sample_size
from driftmon.monitor import weekly

warnings.simplefilter("ignore")
pd.set_option("display.width", 250)
pd.set_option("display.max_colwidth", 50)


def main() -> None:
    t = weekly(reference(), {w: week(w) for w in range(1, 13)})
    t.insert(1, "what_was_planted", t.week.map(EVENTS).fillna("-"))
    print("== weekly checks (actual_churn and auc only become known 4 weeks later)")
    print(t.to_string(index=False))
    print("\n== a harmless 2% rise in data use, at different batch sizes")
    print(sample_size().to_string(index=False))
    print("\n== 40 weeks where nothing changed")
    print(false_alarms().to_string(index=False))


if __name__ == "__main__":
    main()
