# %%
def test_m3d():
        
    import sys 
    sys.path.append('/home/normal/code/uwr')


    import uwr 
    import numpy as np
    import logging


    # %%
    ch = logging.StreamHandler()
    ch.setFormatter(logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s'))
    ch.setLevel(logging.DEBUG)

    # logger=logging.getLogger("uwr.fitters")
    # logger.setLevel(logging.DEBUG)
    # if logger.hasHandlers():
    #     logger.handlers.clear()
    # logger.addHandler(ch)

    # logger=logging.getLogger("uwr.cost")
    # logger.setLevel(logging.DEBUG)
    # if logger.hasHandlers():
    #     logger.handlers.clear()
    # logger.addHandler(ch)

    # logger=logging.getLogger("uwr.responses")
    # logger.setLevel(logging.DEBUG)
    # if logger.hasHandlers():
    #     logger.handlers.clear()
    # logger.addHandler(ch)

    logger=logging.getLogger("uwr.fitters")
    logger.setLevel(logging.DEBUG)
    if logger.hasHandlers():
        logger.handlers.clear()
    logger.addHandler(ch)




    # %%
    data=uwr.load("km2a_20210720_20220930")
    #data=uwr.datasets.load("km2a_20210720_20220930")

    circle=(np.deg2rad(83.63),np.deg2rad(22.02),np.deg2rad(3))  
    data.add_circle_sel(*circle)
    data.set_iergest([5,6,7,8,9,10,11,12,13])
    data.device="cuda"
    data.backend="torch"
    #region=(np.deg2rad(83.63),np.deg2rad(22.02),np.deg2rad(3))  
    #data.load(region)
    #sel=data.selector(iergest_sel=(5,6,7,8,9,10,11,12,13))
    #data=data.select(sel)
    #data.unique_iergest

    # %%
    model=uwr.powerlaw()*uwr.gaus()


    c=uwr.cost_likelihood(model,data,r_class=uwr.responses.m3d)
    m=uwr.fitters.get_minuit(c)

    # %%

    m.limits["ra0"]=(80,86)
    m.limits["dec0"]=(20,24)
    m.limits["sigma"]=(0,1)

    m.limits["f0"]=(0,None)
    m.values["f0"]=8


    m.throw_nan=True 
    m.migrad()
    from IPython.display import display
    display(m)

    # %%
    # import matplotlib.pyplot as plt

    # # %%
    # extent=(80,86,20,24)
    # ras=np.deg2rad(np.linspace(80,86,100))
    # decs=np.deg2rad(np.linspace(20,24,100))
    # uwr.vas_transfer(m,model)
    # fs=model.flux(tevs=10,ras=ras[:,None],decs=decs[None,:])
    # plt.imshow(fs.T,aspect="auto",extent=extent,origin="lower")



if __name__=="__main__":
    test_m3d()