#define DEBUG

//#pragma GCC push_back_options
//#pragma GCC optimize ("O0")

#include <iostream>
#include <algorithm>
#include <cmath>
#include <vector>
#include <numeric>
#include <tuple>
#include <limits>



#include <pybind11/pybind11.h>
#include<pybind11/numpy.h>

#include <pybind11/stl.h>
#include <pybind11/stl_bind.h>

// for 2d convolution


namespace py = pybind11;
using arr_bool=py::array_t<bool,py::array::c_style|py::array::forcecast>;
using arr_int=py::array_t<int,py::array::c_style|py::array::forcecast>;
using arr_double=py::array_t<double,py::array::c_style|py::array::forcecast>;




static const double pi=3.14159265358979323846264;

double distance(double ra1,double dec1,double ra2,double dec2){
    double temp1=sin((dec1-dec2)/2);
    double temp2=sin((ra1-ra2)/2);
    return 2*asin(sqrt(temp1*temp1+cos(dec1)*cos(dec2)*temp2*temp2));
}
inline double radistance(double ra1,double ra2){    
    double dra=abs(ra1-ra2);
    return dra>=pi?pi-dra:dra;
}

inline double fast_cos(double x){
    double x2=x*x;
    return 1-x2/2;
}
double fast_distance(double ra1,double dec1,double ra2,double dec2){
    double dra=radistance(ra1,ra2);
    double ddec=abs(dec1-dec2);
    double center_dec=(dec1+dec2)/2;
    //double ddec_ratio=cos(center_dec)*ddec;
    double ddec_ratio=fast_cos(center_dec)*ddec;
    return sqrt(dra*dra+ddec_ratio*ddec_ratio);
}

class knernel{
    public:
    virtual double eval(double dr)=0;
};

class gaus:public knernel{
    public:


    double sigma;

    double f;
    double f_sigma;

    public:
    gaus(double sigma){
        this->sigma = sigma;
        
        this->f=1/(2*M_PI*sigma*sigma);
        this->f_sigma=-1/(2*sigma*sigma);

    }

    virtual double eval(double dr){
        return f*exp(f_sigma*(dr*dr));
    }

};


class gaus2:public knernel{
    public:

    double sigma1;
    double sigma2;
    double z;

    double f_sigma1;
    double f_sigma2;
    double f1;
    double f2;

    public:
    gaus2(double sigma1,double sigma2,double z){
        
        this->sigma1 = sigma1;
        this->sigma2=sigma2;

        this->f_sigma1=1/(-(2*sigma1*sigma1));
        this->f_sigma2=1/(-(2*sigma1*sigma1));
        this->f1=z/(2*M_PI*sigma1*sigma1);
        this->f2=(1-z)/(2*M_PI*sigma2*sigma2);
    }

    virtual double eval(double dr){
        double dr2=dr*dr;
        return f1*exp(f_sigma1*(dr2))+f2*exp(f_sigma2*dr2);
        //return z*exp(-(dr*dr)/(2*sigma1*sigma1))/(2*M_PI*sigma1*sigma1)+(1-z)*exp(-(dr*dr)/(2*sigma2*sigma2))/(2*M_PI*sigma2*sigma2);;
    }

};
class sum:public knernel{
    public:

    knernel* k1;
    knernel* k2;

    public:
    sum(knernel* k1,knernel* k2){
        this->k1=k1;
        this->k2=k2;
    }
    virtual double eval(double dr){
        return this->k1->eval(dr)+this->k2->eval(dr);
    }
    
};





class matrix{
    public:

    knernel* k;
    double threshold=0.01/(2*M_PI*1*1);
    //(p/(2*math.pi*psf_large**2))

    uint size_s=0;
    uint size_obs=0;
    
    arr_int indexes_s;
    arr_int indexes_obs;
    arr_double weights;

    // std::vector<int> indexes_s;
    // std::vector<int> indexes_obs;
    // std::vector<double> weights;
    
    matrix(knernel  *k,double threshold){
        this->k=k;
        this->threshold=threshold;
    }
    

    bool generate(const arr_double& ras_s,const arr_double& decs_s,const arr_double& ras_obs,const arr_double& decs_obs){
        this->size_s=ras_s.size();
        this->size_obs=ras_obs.size();

        if(this->size_s!=decs_s.size()){
            std::cerr<<"ras_s.size()!=decs_s.size(), failed   "<<this->size_s<<"  "<<decs_s.size()<<std::endl;
            return false;
        }
        if(this->size_obs!=decs_obs.size()){
            std::cerr<<"ras.size()!=decs.size(), failed   "<<this->size_obs<<"  "<<decs_obs.size()<<std::endl;
            return false;
        }
        
        std::vector<int> vindexes_s;
        std::vector<int> vindexes_obs;
        std::vector<int> vweights;

        // this->indexes_s.clear();
        // this->indexes_obs.clear();
        // this->weights.clear();

        const double* pras_s=ras_s.data();
        const double* pdecs_s=decs_s.data();
        const double* pras_obs=ras_obs.data();
        const double* pdecs_obs=decs_obs.data();

        for (uint j=0;j<size_obs;++j){// obs first
            for(uint i=0;i<size_s;++i){// s second
                //double dr=distance(pras_s[i],pdecs_s[i],pras_obs[j],pdecs_obs[j]);
                double dr=fast_distance(pras_s[i],pdecs_s[i],pras_obs[j],pdecs_obs[j]);

                //double dr=distance(ras_s.index_at(i),decs_s.index_at(i),ras_obs.index_at(j),decs_obs.index_at(j));
                //double dr=distance(ras_s[i],decs_s[i],ras_obs[j],decs_obs[j]);
                double weight=this->k->eval(dr);
                //weight=exp(-dr*dr/(2*sigma*sigma))/(2*M_PI*sigma*sigma);
                //p=0.01
                if(weight>this->threshold){
                    vindexes_s.push_back(i);
                    vindexes_obs.push_back(j);
                    vweights.push_back(weight);
                }
            }
        }

        this->indexes_s=arr_int(vindexes_s.size());
        this->indexes_obs=arr_int(vindexes_obs.size());
        this->weights=arr_double(vweights.size());
        std::copy(vindexes_s.begin(),vindexes_s.end(),this->indexes_s.mutable_data());
        std::copy(vindexes_obs.begin(),vindexes_obs.end(),this->indexes_obs.mutable_data());
        std::copy(vweights.begin(),vweights.end(),this->weights.mutable_data());


        return true;


    }
    // double distance(double ra1,double dec1,double ra2,double dec2){
    //     double temp1=sin((dec1-dec2)/2);
    //     double temp2=sin((ra1-ra2)/2);
    //     return 2*asin(sqrt(temp1*temp1+cos(dec1)*cos(dec2)*temp2*temp2));
    // }
    
    bool scale_with_s(const arr_double& areas_s){
        if(areas_s.size()!=this->size_s){
            std::cerr<<"areas_s.size()!=size_s, failed   "<<areas_s.size()<<"  "<<this->size_s<<std::endl;
            return false;
        }
        const double* pareas_s=areas_s.data();
        double* pweights=this->weights.mutable_data();
        const int* pindexes_s=this->indexes_s.data();
        for(uint i=0;i<this->weights.size();++i){
            pweights[i]*=pareas_s[pindexes_s[i]];
            //this->weights[i]*=areas_s.index_at(this->indexes_s[i]);
        }
        return true ;
    }
    bool scale_with_obs(const arr_double& areas_obs){
        if(areas_obs.size()!=this->size_obs){
            std::cerr<<"areas.size()!=size, failed  "<<areas_obs.size()<<"  "<<this->size_obs<<std::endl;
            return false;
        }
        const double* pareas_obs=areas_obs.data();
        double* pweights=this->weights.mutable_data();
        const int* pindexes_obs=this->indexes_obs.data();
        for(uint j=0;j<this->weights.size();++j){
            pweights[j]*=pareas_obs[pindexes_obs[j]];
            //this->weights[j]*=areas_obs.index_at(this->indexes_obs[j]);
        }
        return true;
    }
    arr_double dot(const arr_double& w_s){
        //arr_double out(this->size_obs);
        //memset(out.data(),'\0',out.size());
        //std::vector<double> out(this->size_obs);

        arr_double out(this->size_obs);
        

        if (w_s.size()!=this->size_s){
            std::cerr<<"w_s.size()!=size_s, failed   "<<w_s.size()<<"  "<<this->size_s<<std::endl;
            return out;
        }
        
        // for(uint i=0;i<this->size_obs;++i){
        //     out.index_at(i)=0;
        // }
        //double *p=out.data();
        double* pout=out.mutable_data();
        const double* pws=w_s.data();
        const double* pweights=this->weights.data();
        const int* pindexes_s=this->indexes_s.data();
        const int* pindexes_obs=this->indexes_obs.data();
        for(uint i=0;i<this->weights.size();++i){
            pout[pindexes_obs[i]]+=pweights[i]*pws[pindexes_s[i]];
            //out[this->indexes_obs[i]]+=this->weights[i]*w_s.index_at(this->indexes_s[i]);
            //p[this->indexes_obs[i]]+=this->weights[i]*w_s.index_at(this->indexes_s[i]);
        
        }
        return out ;
    }
};


std::pair<arr_double,arr_double> filter_neighbor(const arr_double& ras,const arr_double& decs,arr_double ras_region,arr_double decs_region,double dr){
    uint size_filter=ras.size();
    uint size_region=ras_region.size();
    std::vector<std::pair<double,double>> vps;

    std::vector<double> ras_filter;
    std::vector<double> decs_filter;

    
    vps.reserve(size_region);

    const double* pra=ras.data();
    const double* pdec=decs.data();

    const double* pra_region=ras_region.data();
    const double* pdec_region=decs_region.data();
    for(uint i=0;i<size_region;++i){
        vps.push_back(std::make_pair(pra_region[i],pdec_region[i]));
    }

    for(uint i=0;i<size_filter;++i){
        double ra=pra[i];
        double dec=pdec[i];

        auto it = std::find_if(vps.begin(), vps.end(), [ra,dec,dr](std::pair<double,double> v) { return distance(ra,dec,v.first,v.second)<dr; });
        if(it!=vps.end()){
            ras_filter.push_back(ra);
            decs_filter.push_back(dec);
        }
    }
    arr_double ras_out(ras_filter.size());
    arr_double decs_out(decs_filter.size());
    std::copy(ras_filter.begin(),ras_filter.end(),ras_out.mutable_data());
    std::copy(decs_filter.begin(),decs_filter.end(),decs_out.mutable_data());
    return std::pair<arr_double,arr_double>(ras_out,decs_out);
};

std::pair<arr_double,arr_double> get_neighbor(const arr_double& ras,const arr_double& decs,double dra,double ddec,double dr){
    
    uint size=ras.size();
    //std::cout<<"get_neighbor size "<<size<<"  "<<dra*57.3<<"   "<<ddec*57.3<<"  "<<dr<<std::endl;
    
    const double *pra=ras.data();
    const double *pdec=decs.data();

    double ra0=pra[0];
    double dec0=pdec[0];    
    
    std::vector<int> indexes_ra;
    std::vector<int> indexes_dec;
    std::set<std::pair<int,int>> indexes;
    std::vector<std::pair<double,double>> vps;
    
    indexes_ra.reserve(size);
    indexes_dec.reserve(size);
    //indexes.reserve(size);
    vps.reserve(size);

    for(uint i=0;i<size;++i){
        
        int ira=int(std::nearbyint((pra[i]-ra0)/dra));
        int idec=int(std::nearbyint((pdec[i]-dec0)/ddec));
        
        indexes_ra.push_back(ira);
        indexes_dec.push_back(idec);
        vps.push_back(std::make_pair(pra[i],pdec[i]));
        
        indexes.insert(std::make_pair(ira,idec)); 
        
    }
    int ira_min,ira_max;
    int idec_min,idec_max;
    //std::minmax does not work, why?
    auto temp1=std::minmax_element(indexes_ra.begin(),indexes_ra.end(),[](int  i1,int i2){return i1<i2;});
    //auto temp1=std::minmax(indexes_ra.begin(),indexes_ra.end());
    ira_min=*temp1.first;
    ira_max=*temp1.second;
    //auto temp2=std::minmax(indexes_dec.begin(),indexes_dec.end());
    auto temp2=std::minmax_element(indexes_dec.begin(),indexes_dec.end(),[](int  i1,int i2){return i1<i2;});
    idec_min=*temp2.first;
    idec_max=*temp2.second;
    
    indexes_ra.clear();
    indexes_dec.clear();
    indexes_ra.resize(0);
    indexes_dec.resize(0);
    
    // problems if decmax ~  90 deg
    int kdec=int(dr/ddec)+1;        
    double ratio=1;
    ratio=std::min(ratio,cos(idec_min*ddec+dec0));
    ratio=std::min(ratio,cos(idec_max*ddec+dec0));
    int kra=int(dr/(dra*ratio))+1;

    std::set<std::pair<int,int>> indexes_s;
    

    int nra=ira_max-ira_min+1+2*kra;
    int ndec=idec_max-idec_min+1+2*kdec;
    //indexes_ra_s.reserve(nra*ndec);
    //indexes_dec_s.reserve(nra*nra);
    //std::cout<<"nra ndec kra kdec  "<<nra<<"  "<<ndec<<"  "<<kra << "  "<<kdec<<std::endl;

    int ira_min_s=ira_min-kra;
    int idec_min_s=idec_min-kdec;
    for(int i=0;i<nra;++i){
        for(int j=0;j<ndec;++j){
            indexes_s.insert(std::make_pair(ira_min_s+i,idec_min_s+j));
        }
    }
    std::vector<std::pair<int,int>> indexes_s_more;
    indexes_s_more.reserve(nra*ndec);
    auto it=std::set_difference(indexes_s.begin(),indexes_s.end(),indexes.begin(),indexes.end(),indexes_s_more.begin());
    indexes_s_more.resize(it-indexes_s_more.begin());
    
    //std::cout<<"indexes_s_more.size()"<<indexes_s_more.size()<<std::endl;
    
    indexes_s.clear();
    //indexes_s.resize(0);


    std::vector<double> out_ras;
    std::vector<double> out_decs;
    //not enough, but
    out_ras.reserve(size+indexes_s_more.size());
    out_decs.reserve(size+indexes_s_more.size());

    //std::set<std::pair<int,int>> indexes;
    for(uint i=0;i<size;++i){
        out_ras.push_back(pra[i]);
        out_decs.push_back(pdec[i]);
        //indexes.insert(std::make_pair(indexes_ra[i],indexes_dec[i]));
    }
    for(auto& iter:indexes_s_more){
        double ra=ra0+iter.first*dra;
        double dec=dec0+iter.second*ddec;

        auto it = std::find_if(vps.begin(), vps.end(), [ra,dec,dr](std::pair<double,double> v) { return distance(ra,dec,v.first,v.second)<dr; });
        if(it!=vps.end()){
            if(ra>2*M_PI){
                ra-=2*M_PI;
            }else if(ra<0){
                ra+=2*M_PI;
            }
            
            out_ras.push_back(ra);
            out_decs.push_back(dec);
        }
    }

    vps.clear();
    vps.resize(0);
    indexes_s_more.clear();
    indexes_s_more.resize(0);

    arr_double out_ras_arr(out_ras.size());
    arr_double out_decs_arr(out_decs.size());
    std::copy(out_ras.begin(),out_ras.end(),out_ras_arr.mutable_data());
    std::copy(out_decs.begin(),out_decs.end(),out_decs_arr.mutable_data());

    out_ras.clear();
    out_decs.clear();
    //return std::make_pair<std::vector<double>,std::vector<double>>({out_ras,out_decs});
    return std::make_pair(out_ras_arr,out_decs_arr);
}

std::pair<arr_double,arr_double> get_neighbor_sparse(arr_double ras,arr_double decs,double dra,double ddec,double dr){
    
    uint size=ras.size();
    
    const double *pra=ras.data();
    const double *pdec=decs.data();

    double ra0=pra[0];
    double dec0=pdec[0];    
    
    std::vector<int> indexes_ra;
    std::vector<int> indexes_dec;
    indexes_ra.reserve(size);
    indexes_dec.reserve(size);

    for(uint i=0;i<size;++i){
        
        int ira=int(std::nearbyint((pra[i]-ra0)/dra));
        int idec=int(std::nearbyint((pdec[i]-dec0)/ddec));
        
        indexes_ra.push_back(ira);
        indexes_dec.push_back(idec);
        //indexes.insert(std::make_pair(ira,idec)); 
        
    }

    std::vector<double> out_ras;
    std::vector<double> out_decs;
    //not enough, but
    out_ras.reserve(size);
    out_decs.reserve(size);

    std::set<std::pair<int,int>> indexes;
    for(uint i=0;i<size;++i){
        out_ras.push_back(pra[i]);
        out_decs.push_back(pdec[i]);
        indexes.insert(std::make_pair(indexes_ra[i],indexes_dec[i]));
    }

    for(uint i=0;i<size;++i){
        
        int ira=indexes_ra[i];
        int idec=indexes_dec[i];


        double ra=pra[i];
        double dec=pdec[i];

        // out_ras.push_back(ra);
        // out_decs.push_back(dec);

        int kdec=int(dr/ddec)+1;        
        
        double ratio=cos(dec);
        ratio=std::min(ratio,cos(dec-ddec));
        ratio=std::min(ratio,cos(dec+ddec));
        int kra=int(dr/(dra*ratio))+1;

        //std::cout<<"i="<<i<<"--"<<ra*57.3<<"  "<<dec*57.3<<std::endl;     

        //std::cout<<"kra    " <<kra<<"  "<<kdec<<std::endl;
        for(int j=-kra;j<=kra;++j){
            for(int k=-kdec;k<=kdec;++k){
                int ira_temp=ira+j;
                int idec_temp=idec+k;
                
                
                // if((i>10000) &&(i<10000+3) )
                // {   
                //     std::cout<<"------------"<<std::endl;
                //     std::cout<<"ira  "<<ira<<"  "<<idec<<std::endl;
                //     std::cout<<i<<"  "<<j<<"  "<<k<<"---"<<ira_temp<<"  "<<idec_temp<<std::endl;

                //     auto temp=*(indexes.begin());
                //     std::cout<<"exist "<<temp.first<<"  "<<temp.second<<"  "<<indexes.size()<<std::endl;
                //     std::cout<<"find "<<(indexes.find(std::make_pair(ira_temp,idec_temp))!=indexes.end())<<std::endl;

                // }


                if(indexes.find(std::make_pair(ira_temp,idec_temp))!=indexes.end()){
                    continue;
                }

                
                double ra_temp=ra+j*dra;
                double dec_temp=dec+k*ddec;
                double dr_temp=distance(ra_temp,dec_temp,ra,dec);
                if(dr_temp>dr){
                    continue;
                }
                

                if(ra_temp>2*M_PI){
                    ra_temp-=2*M_PI;
                }else if(ra_temp<0){
                    ra_temp+=2*M_PI;
                }

                out_ras.push_back(ra_temp);
                out_decs.push_back(dec_temp);
                indexes.insert(std::make_pair(ira_temp,idec_temp));

            }
        }

    }
    arr_double out_ras_arr(out_ras.size());
    arr_double out_decs_arr(out_decs.size());
    std::copy(out_ras.begin(),out_ras.end(),out_ras_arr.mutable_data());
    std::copy(out_decs.begin(),out_decs.end(),out_decs_arr.mutable_data());

    //return std::make_pair<std::vector<double>,std::vector<double>>({out_ras,out_decs});
    return std::make_pair(out_ras_arr,out_decs_arr);
}



using namespace pybind11::literals;


PYBIND11_MODULE(c_util, m)
{
        m.doc() = " input must be double"; // optional module docstring

        py::class_<gaus>(m, "gaus")
            .def(py::init<double>())
            //.def("+",&gaus::operator+,"(nx,ny)")
            .def("eval", &gaus::eval)
            // .def("__repr__",
            //     [](const gaus &a) {
            //         return "<convolution.gaus"+ pybind11::str(a.sigma) +">";
            //     }
            // )
            ;

        py::class_<gaus2>(m, "gaus2")
            .def(py::init<double,double,double>())
            //.def("+",&gaus::operator+,"(nx,ny)")
            .def("eval", &gaus2::eval)
            // .def("__repr__",
            //     [](const gaus2 &a) {
            //         return "<convolution.gaus2"+ pybind11::str(a.sigma1) ""+pybind11::str(a.sigma2)+">";
            //     }
            //)
            ;

        py::class_<matrix>(m, "matrix")
            .def(py::init<gaus* ,double>())
            .def(py::init<gaus2* ,double>())
            .def_readonly("size_s",&matrix::size_s)
            .def_readonly("size_obs",&matrix::size_obs)
            .def("generate", &matrix::generate)
            .def("dot",&matrix::dot)
            .def_readonly("indexes_obs",&matrix::indexes_obs)
            .def_readonly("indexes_s",&matrix::indexes_s)
            .def_readonly("weights",&matrix::weights)
            .def("scale_with_s",&matrix::scale_with_s)
            .def("scale_with_obs",&matrix::scale_with_obs)

            // .def("__repr__",
            //     [](const matrix &a) {
            //         return "<matrix"+pybind11::str(*(a.k))+">";
            //     }
            // )
            ;
        m.def("filter_neighbor",&filter_neighbor,"filter_neighbors, region is referenced as (ras_region,decs_region)","ras"_a,"decs"_a,"ras_region"_a,"decs_region"_a,"dr"_a);
        m.def("get_neighbor", &get_neighbor,"get_neighbors, region is referenced as (ras,decs)","ras"_a,"decs"_a,"dra"_a,"ddec"_a,"dr"_a);        
        m.def("get_neighbor_sparse", &get_neighbor,"get_neighbors, region is referenced as (ras,decs), usually slower","ras"_a,"decs"_a,"dra"_a,"ddec"_a,"dr"_a);




    // py::class_<solver>(m,"solver")
    //     .def(py::init<>())
    //     .def_readwrite("error",&solver::error)
    //     .def_readwrite("nloopmax",&solver::nloopmax)
    //     .def("set_map_used",&solver::set_map_used,"","h2d_map"_a,"xmin"_a,"xmax"_a,"ymin"_a,"ymax"_a)

    //     .def("set_points",&solver::set_points,"be called before weights, moon, sun, rt and fx",py::arg("ts"),py::arg("has"),py::arg("declocals"))
    //     .def("set_weights",&solver::set_weights,"","weights_t"_a,"weights_x"_a)
    //     .def("set_moon",&solver::set_moon,"","ras_moon"_a,"decs_moon"_a)
    //     .def("set_sun",&solver::set_sun,"","ras_sun"_a,"decs_sun"_a)
    //     .def("set_rt",&solver::set_rt,"","rt_ini"_a)
    //     .def("set_fx",&solver::set_fx,"","fx_ini"_a)

    //     .def("solve",&solver::solve)
    //     .def("is_used",static_cast<bool(solver::*)(double,double)const>(&solver::is_used))
    //     .def("is_used",py::vectorize(static_cast<bool(solver::*)(double,double)const>(&solver::is_used)),"","ralocals"_a,"declocals"_a)
    
}