from . import _core_model

from abc import ABC,abstractmethod


class base(_core_model.base_model):
    def __init__(self,*args,**kw):
        kw.setdefault("z",None)
        super().__init__(*args,**kw)

    @abstractmethod
    def flux(self,tevs,secs):
        pass  

