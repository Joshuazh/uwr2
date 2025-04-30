from ._vis import vis
from ._vis import points,powerlaw,powerecut,logparabola
from ._vis import plot


from ._draw import output 

def create(config):
    return _vis.create(config)