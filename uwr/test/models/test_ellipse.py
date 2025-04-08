# %%
def test_m3d():
        
    import sys 
    sys.path.append('/home/normal/code/uwr')


    import uwr 
    import numpy as np
    import logging


    # %%
    # ch = logging.StreamHandler()
    # ch.setFormatter(logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s'))
    # ch.setLevel(logging.DEBUG)
    # logger=logging.getLogger("uwr.fitters")
    # logger.setLevel(logging.DEBUG)
    # if logger.hasHandlers():
    #     logger.handlers.clear()
    # logger.addHandler(ch)




    # %%

    
    circle=(np.deg2rad(83.63),np.deg2rad(22.02),np.deg2rad(3))  

    data_km2a=uwr.load("km2a_20210720_20220930")
    data_km2a.add_circle_sel(*circle)
    data_km2a.set_iergest([5,6,7,8,9,10,11,12,12])


    data_wcda=uwr.load("wcda_mk_20210305_20220930")
    data_wcda.add_circle_sel(*circle)
    data_wcda.set_iergest([1,2,3,4,5])



    # %%
    
    m_sed=uwr.logparabola(f0=uwr.v("f0_crab"),alpha=uwr.v("alpha_crab"),beta=uwr.v("beta_crab"),epiv=10,unit=1e-14)
    m_space=uwr.ellipse(uwr.v("ra0_crab"),uwr.v("dec0_crab"),uwr.v("sigmax_crab"),uwr.v("sigmay_crab"),uwr.v("theta_crab"))
    model_crab=m_sed*m_space

    m_sed=uwr.powerecut(f0=uwr.v("f0_halo"),alpha=uwr.v("alpha_halo"),ecut=uwr.v("ecut_halo"),epiv=10,unit=1e-14)
    m_space=uwr.gaus(uwr.v("ra0_halo"),uwr.v("dec0_halo"),uwr.v("sigma_halo"))
    model_halo=m_sed*m_space

    model=model_crab+model_halo

    c_wcda=uwr.cost_likelihood(model,data_wcda,r_class=uwr.responses.sed_space,enable_psf=True,sapce=1.5)
    c_km2a=uwr.cost_likelihood(model,data_km2a,uwr.responses.sed_space,kspace=1.5)
    c=c_wcda+c_km2a
    m=uwr.fitters.get_minuit(c)

    # %%
    
    m.values["f0_crab"]=10
    m.values["alpha_crab"]=2.8    
    m.values["beta_crab"]=0.08
    m.values["ra0_crab"]=83.63
    m.values["dec0_crab"]=22.02
    m.values["sigmax_crab"]=0.1
    m.values["sigmay_crab"]=0.1

    m.errors["f0_crab"]=4
    m.errors["alpha_crab"]=1
    m.errors["beta_crab"]=0.1
    m.errors["ra0_crab"]=0.1
    m.errors["dec0_crab"]=0.1
    m.errors["sigmax_crab"]=0.1
    m.errors["sigmay_crab"]=0.1

    m.limits["f0_crab"]=(0,None)
    m.limits["alpha_crab"]=(0,5)
    m.limits["beta_crab"]=(0,2)
    m.limits["ra0_crab"]=(80,86)
    m.limits["dec0_crab"]=(20,24)
    m.limits["sigmax_crab"]=(0,1)
    m.limits["sigmay_crab"]=(0,1)
    

    m.values["f0_halo"]=2
    m.values["alpha_halo"]=1.5
    m.values["ecut_halo"]=28

    m.values["ra0_halo"]=85.63
    m.values["dec0_halo"]=23.02
    m.values["sigma_halo"]=1

    m.errors["f0_halo"]=1  
    m.errors["alpha_halo"]=0.5
    m.errors["ecut_halo"]=5
    m.errors["ra0_halo"]=0.4
    m.errors["dec0_halo"]=0.4

    m.limits["f0_halo"]=(0,None)
    m.limits["alpha_halo"]=(0,5)
    m.limits["ecut_halo"]=(0,100)

    m.limits["ra0_halo"]=(80,86)
    m.limits["dec0_halo"]=(20,24)
    m.limits["sigma_halo"]=(0,2)
    
    #m.values["sigma"]=0.1

    # for key in m.parameters:
    #     m.limits[key]=(None,None)
    #     m.fixed[key]=True
    
    
    #m.fixed["f0","alpha"]=False
    #m.limits["sigma"]=(-10,10)
    #m.fixed["f0","sigma"]=False
    #m.fixed["ra0","dec0","sigma","alpha"]=True

    # m.limits["ra0"]=(80,86)
    # m.limits["dec0"]=(20,24)
    # m.limits["sigma"]=(0,1)

    m.throw_nan=True
    m.migrad(ncall=10000)
    from IPython.display import display
    display(m)

    # # %%
    # model

    # # %%


    # # %%
    # m.throw_nan=True 
    # m.migrad()
    # from IPython.display import display
    # display(m)

    # %%
    # import matplotlib.pyplot as plt

    # # %%
    # extent=(80,86,20,24)
    # ras=np.deg2rad(np.linspace(80,86,100))
    # decs=np.deg2rad(np.linspace(20,24,100))
    # uwr.vas_transfer(m,model)
    # fs=model.flux(tevs=10,ras=ras[:,None],decs=decs[None,:])
    # plt.imshow(fs.T,aspect="auto",extent=extent,origin="lower")

def test_gaus_analytical_response():
    import uwr
    import numpy as np

    # Define a Gaussian spatial model
    ra0, dec0, sigma = np.deg2rad(83.63), np.deg2rad(22.02), np.deg2rad(1.0)
    m_space = uwr.models.space.gaus(ra0=ra0, dec0=dec0, sigma=sigma)

    # Create mock data
    ras = np.deg2rad(np.linspace(80, 86, 100))
    decs = np.deg2rad(np.linspace(20, 24, 100))

    # Compute the flux using the analytical response
    flux = m_space.flux(ras=ras[:, None], decs=decs[None, :])

    # Assert that the flux is normalized
    assert np.isclose(np.sum(flux * np.cos(decs[None, :]) * (ras[1] - ras[0]) * (decs[1] - decs[0])), 1.0, atol=1e-2), "Flux is not normalized"

    print("Test passed: Analytical response for Gaussian spatial model is correct.")

if __name__=="__main__":
    test_m3d()
    test_gaus_analytical_response()