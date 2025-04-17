#from . import base_dataset
# from . import _dataset_hu
# from . import _dataset_sed

# from . import _dataset_pse


from ._data_hu import data_hu
#from ._data_grb_not_finish import data_grb

# from ._dataset_grb import dataset_grb
# from ._dataset_sed import dataset_sed
# from ._dataset_pse import dataset_pse

#from._dataset_energy_time import  dataset_grb_pse

import os 
import json 



import logging
logger=logging.getLogger(__name__)


class dataset_loader(object):
    @staticmethod
    def _list_dataset_lib(path=None):
        '''path: None, str, or list of str'''
        if path is None:
            _path=[]
        else:
            _path=path.copy()
        
        _path.append(os.getcwd())
        _path.append(os.path.dirname(__file__) + "/../dataset_lib")
        _path=list(map(os.path.abspath,_path))
        return _path 

    @staticmethod
    def list_dataset(path=None):
        _paths=dataset_loader._list_dataset_lib(path)    
        dirs=[]
        for path in _paths:
            temp=os.listdir(path)
            temp=list(map(lambda x:os.path.join(path,x),temp))
            dirs.extend(temp)
        #dirs=sum(map(os.listdir,_path),[])
        dirs=list(filter(os.path.isdir,dirs))
        dirs=list(filter(lambda x:os.path.exists(os.path.join(x,"config.json")),dirs))
        dirs=list(map(os.path.abspath,dirs))
        return dirs 
        

    @staticmethod
    def load_dataset(indir:str):
        def load_from_dir(indir):
            indir=os.path.abspath(indir)
            infile_config=os.path.join(indir,"config.json")
            
            if not os.path.exists(infile_config):
                return None
        
            with open(os.path.join(indir,"config.json")) as fin:
                config=json.load(fin)
                _type=config["type"]

            if _type=="dataset_hu":
                data=data_hu.from_dataset(indir)

            elif _type=="data_grb":
                data=data_grb.create_from_config(indir)

            # elif _type=="dataset_sed":
            #     data=data_sed.create_from_config(indir)
            
            # elif _type=="dataset_pse":
            #     data=data_pse.create_from_config(indir)
            else:
                logger.error(f"unknown type {_type}")
                return None
            return data 

            
        def load_from_name(name):
            _path=dataset_loader._list_dataset_lib()
            dirs=list(map(lambda x:os.path.join(x,name),_path))
            dirs=list(filter(os.path.exists,dirs))

            data=None 
            for indir in dirs:
                data=load_from_dir(indir)
                if data is not None:
                    return data
            
            return data 
        
        if os.path.exists(indir):
            data=load_from_dir(indir)
        else:
            data=load_from_name(indir)

        return data 

        
def list_datasets():
    return dataset_loader.list_dataset()       

def load(name_dataset=None,**kw):
    data=dataset_loader.load_dataset(name_dataset)
    return data 
    # config=base_dataset.load_dataset(name_dataset)
    # if config is None:
    #     return None
    # # if name_dataset[:2]=="./":
    #     config=base_dataset.load_dataset(name_dataset)

    # else:
    #     datas=base_dataset.load_datasets()
    #     config=None

    #     if name_dataset[0]=="/":
    #         for data in datas.values():
    #             if data["path"]==name_dataset:
    #                 config=data
    #                 break

    #     elif name_dataset not in datas:
    #         #logger.error(f"dataset not exists {datas.keys()}")
    #         return None 
    #     else:
    #         config=datas[name_dataset]

    # if "type" not in config["config"]:
    #     return None

    # name_class=config["config"]["type"]
    

    # def all_subclasses(cls):
    #     return set(cls.__subclasses__()).union(
    #     [s for c in cls.__subclasses__() for s in all_subclasses(c)])

    # clss=all_subclasses(base_dataset.base_data)
    
    # for item in clss:
    #     if item.__name__==name_class:
    #         return item(config,**kw)

    # logger.error(f"dataset not valid {name_class}, {config}")
    # return None
    #return config 

    # if name_class not in globals():
    # #if not hasattr(globals(),name_class):
    #     logger.error(f"dataset not valid {name_class}, {config}")
    #     return config
    
    # obj_class=globals()[name_class]
    # return obj_class(name_dataset)


__all__=["load","dataset_hu","get_datasets","dataset_sed","dataset_grb","dataset_pse"]