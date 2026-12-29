from pathlib import Path
import json,sys
sys.path.insert(0,str(Path(__file__).parent.parent/"walkthrough"))
from walkthrough import gini
def test_gini_balanced(): assert abs(gini(["A"]*4+["B"]*4)-.5)<1e-9
def test_gini_pure(): assert gini(["A","A"])==0
def test_gini_empty():
    try: gini([])
    except ValueError: return
    assert False
def test_outputs():
    p=Path(__file__).parent.parent/"independent_task"/"outputs"
    assert (p/"visits_pca.png").exists() and (p/"shopping_report.json").exists()
    assert len(__import__("pandas").read_csv(p/"visits_spending.csv"))==30
if __name__=="__main__":
    for f in [test_gini_balanced,test_gini_pure,test_gini_empty,test_outputs]: f()
    print("All 4 tests passed.")
