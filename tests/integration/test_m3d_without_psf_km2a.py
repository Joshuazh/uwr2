# %%
def test_m3d():
        
    import sys 
    sys.path.append('/home/normal/code/uwr')


    import uwr 
    import numpy as np
    import logging


    # # %%
    # ch = logging.StreamHandler()
    # ch.setFormatter(logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s'))
    # ch.setLevel(logging.INFO)
    # logger=logging.getLogger("uwr")
    # logger.setLevel(logging.INFO)
    # if logger.hasHandlers():
    #     logger.handlers.clear()
    # logger.addHandler(ch)


    # %%
    
    circle=(np.deg2rad(83.63),np.deg2rad(22.02),np.deg2rad(3))  

    data_km2a=uwr.load("km2a_20210720_20220930")
    data_km2a.add_circle_sel(*circle)
    data_km2a.set_iergest([5,6,7,8,9,10,11,12,12])
    data_km2a.backend="torch"
    data_km2a.device="cuda"

    data=data_km2a
    # %%
    model=uwr.powerlaw(unit=1e-14,epiv=10)*uwr.gaus()
    #model=uwr.powerlaw()*uwr.gaus()


    c=uwr.cost_likelihood(model,data,r_class=uwr.responses.m3d)
    m=uwr.fitters.get_minuit(c)

    # %%

    m.limits["ra0"]=(80,86)
    m.limits["dec0"]=(20,24)
    m.limits["sigma"]=(0,1)
    m.migrad()
    from IPython.display import display
    display(m)


if __name__=="__main__":
    test_m3d()