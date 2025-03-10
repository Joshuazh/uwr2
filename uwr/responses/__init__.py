#from . import mc
#from . import _core

from .m3d import m3d
from .sed_space import sed_space
from .. import util

# from . import grb 
# from . import sed
# from . import space 
# from . import sed_space


# from . import m3d

#from . import sed_jax


def get_responses():
    return [ sed_space,m3d]
    #return [ sed.sed, space.space, sed_space.sed_space,grb.grb,m3d.m3d]



# def get_responses():
#     return [ sed.sed, space.space, m3d.m3d,grb.grb]

# def get_responses():
#     return [ sed.sed, space.space, sed_space.sed_space, m3d.m3d,grb.grb]


# def get_responses():
#     return util.py.all_subclasses(base.base)


# from . import response_sed_inte
# from . import response_sed_inte_km2a


# responses.extend(response_sed_inte.responses)
# responses.extend(response_sed_inte_km2a.responses)



# from . import response_space
# from . import response_space_km2a

# responses.extend(response_space.responses)
# responses.extend(response_space_km2a.responses)



# from . import response_sed_space 
# from . import response_sed_space_km2a

# responses.extend(response_sed_space.responses)
# responses.extend(response_sed_space_km2a.responses)




# from . import response_sed
# from . import response_sed_km2a

# responses.extend(response_sed.responses)
# responses.extend(response_sed_km2a.responses)


# from . import response_m3d
# responses.extend(response_m3d.responses)

