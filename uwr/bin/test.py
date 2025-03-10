import os 
import sys 
_path_uwr="../.."
#_dir_now=os.path.abspath(os.path.dirname(__file__))
#_path_uwr=os.path.abspath(os.path.join(_dir_now,"..",".."))
sys.path.append(_path_uwr)
import uwr 

m_crab=uwr.load("./outcrab/model/Crab.json")
m=uwr.load("./outcrab/model/model_sum.json")
uwr.display(m)

