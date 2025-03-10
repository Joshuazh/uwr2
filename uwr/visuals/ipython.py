from ipywidgets import widgets 
from .. import models 



def myformat(value,key=None):
    def is_number(v):
        try:
            float(v)
            return True
        except:
            return False
        
    if key is None:
        if value is None:
            return str(value)
        elif is_number(value):
            return format(value, '.4g') 
        else:
            return rf"{key}: {str(value)})"
    else:
        if key=="unit":
            return rf"unit: {value:.4g}  1/(cm^2 s TeV)"
        elif key=="epiv":
            return rf"epiv: {value:.4g}  TeV"
        elif key=="z":
            return rf"z: {value:.4g}  "
        elif is_number(value):
            return rf"{key}: {float(value):.4g})"
        else:
            return rf"{key}: {str(value)})"
        
        #return format(value, '.4g')
        

def create_widget_from_v(v):

    
    if isinstance(v,models.base_variable.variable_expr):
        output=v.get_output()
        w=widgets.Label(value=" ".join([myformat(o) for o in output]))
        
        ws_elements=[]
        ws_elements.append(widgets.Label(value="name"))
        ws_elements.append(widgets.Label(value="value"))
        ws_elements.append(widgets.Label(value="error"))
        ws_elements.append(widgets.Label(value="low"))
        ws_elements.append(widgets.Label(value="up"))

        for ele in v._elements:
            ws_elements.append(widgets.Label(value=ele.name))            
            ws_elements.append(widgets.Label(value=myformat(ele.value)))
            ws_elements.append(widgets.Label(value=myformat(ele.error)))
            ws_elements.append(widgets.Label(value=myformat(ele.low)))
            ws_elements.append(widgets.Label(value=myformat(ele.up)))


        w_elements=widgets.GridBox(ws_elements, layout=widgets.Layout(grid_template_columns="repeat(5, 100px)"))
        w_elements=widgets.Accordion([w_elements],titles=["independent parameters"],selected_index=0)
        w=widgets.VBox([w,w_elements])
        
    return w      
    

def create_widget_from_element(m,top=False):
    ws=[]
    #w_name=widgets.Text(value=m.name)
    #ws.append(w_name)

    # if isinstance(m,(models.base_model.sed_space,models.base_model.base_sed)):
    #     ws.append(widgets.Label(value=rf"unit: {m.unit}   1/(cm^2 s TeV)               epiv: {m.epiv} TeV"))
    
    if len(m._keys) > 0:
        temp="      ".join([myformat(key=key,value=getattr(m,key)) for key in m._keys])
        ws.append(widgets.Label(value=temp))

    if len(m.vas.get_input())>0:
        w_vas=create_widget_from_v(m.vas)
        ws.append(w_vas)
    
    if isinstance(m,models.model_expr):
        w_elements=[]
        for ele in m.elements:
            w_elements.append(create_widget_from_element(ele,top=False))
        w_elements=widgets.VBox(w_elements)
        ws.append(w_elements)
        

    w=widgets.VBox(ws)
    box_layout = widgets.Layout(grid_gap="0px",margin='2px 0px 2px 0px')
    if top:
        selected_index=0
    else:
        selected_index=None

    titles=[f"{m.name} ({m.__class__.__name__})"]
    return widgets.Accordion([w],titles=titles,selected_index=selected_index,layout=box_layout)

def create_widget_from_model(m):
    return create_widget_from_element(m,top=True)