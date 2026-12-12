// Independent timestamp-level event simulation. No marked-state matrices.
// An unbounded std::deque stores all waiting packets, including obsolete ones.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <deque>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

int run(int argc,char**argv) {
    if(argc!=9) {
        std::cerr << "Usage: simulator c lambda mu beta gamma warmup duration seed\n";
        return 2;
    }
    const int c=std::stoi(argv[1]);
    const double lam=std::stod(argv[2]),mu=std::stod(argv[3]);
    const double beta=std::stod(argv[4]),gamma=std::stod(argv[5]);
    const double warm=std::stod(argv[6]),duration=std::stod(argv[7]);
    const uint64_t seed=std::stoull(argv[8]);
    if(c<1 || !std::isfinite(lam) || !std::isfinite(mu) ||
       !std::isfinite(beta) || !std::isfinite(gamma) ||
       !std::isfinite(warm) || !std::isfinite(duration) ||
       lam<=0 || mu<=0 || beta<0 || gamma<=0 || warm<0 || duration<=0)
        throw std::invalid_argument("Invalid rates, times, or number of servers");
    if(lam>=c*mu*gamma/(beta+gamma))
        throw std::invalid_argument("Stationary simulation requires rho < 1");
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> unif(0.0,1.0);
    std::vector<bool> up(c,true),busy(c,false);
    std::vector<double> stamp(c,0.0);
    std::deque<double> waiting;
    double t=0,last_stamp=0,last_info=0,area=0,narea=0,uarea=0;
    double peak_sum=0,z_sum=0,y_sum=0,sojourn_sum=0;
    uint64_t ninfo=0,ndep=0,narr=0,events=0,maxqueue=0;
    auto dispatch=[&]() {
        for(int i=0;i<c&&!waiting.empty();++i) if(up[i]&&!busy[i]) {
            stamp[i]=waiting.front();waiting.pop_front();busy[i]=true;
        }
    };
    while(t<warm+duration) {
        int nb=0,nu=0;
        for(int i=0;i<c;++i) {nb+=busy[i];nu+=up[i];}
        const double rate=lam+nu*beta+(c-nu)*gamma+nb*mu;
        const double dt=-std::log(1.0-unif(rng))/rate;
        const double nt=t+dt;
        const double begin=std::max(t,warm),end=std::min(nt,warm+duration);
        if(end>begin) {
            const double span=end-begin;
            area+=(begin-last_stamp)*span+span*span/2;
            narea+=(nb+waiting.size())*span;uarea+=nu*span;
        }
        if(nt>=warm+duration) break;
        t=nt;++events;
        double z=unif(rng)*rate;
        if(z<lam) {
            waiting.push_back(t);
            if(t>=warm) ++narr;
        } else {
            z-=lam;
            bool selected=false;
            for(int i=0;i<c;++i) {
                if(up[i]) {
                    if(z<beta) {
                        up[i]=false;
                        if(busy[i]) {waiting.push_front(stamp[i]);busy[i]=false;}
                        selected=true;break;
                    }
                    z-=beta;
                    if(busy[i]) {
                        if(z<mu) {
                            busy[i]=false;
                            if(t>=warm) {++ndep;sojourn_sum+=t-stamp[i];}
                            if(stamp[i]>last_stamp) {
                                if(t>=warm) {
                                    ++ninfo;peak_sum+=t-last_stamp;z_sum+=t-stamp[i];
                                    y_sum+=t-last_info;
                                }
                                last_stamp=stamp[i];last_info=t;
                            }
                            selected=true;break;
                        }
                        z-=mu;
                    }
                } else {
                    if(z<gamma) {up[i]=true;selected=true;break;}
                    z-=gamma;
                }
            }
            if(!selected) throw std::runtime_error("Event selection failed");
        }
        dispatch();
        maxqueue=std::max(maxqueue,static_cast<uint64_t>(waiting.size()));
    }
    if(ninfo==0 || ndep==0)
        throw std::runtime_error("No informative delivery in the measurement window; increase duration");
    std::cout<<std::setprecision(16)
      <<"{\"average_aoi\":"<<area/duration
      <<",\"mean_paoi\":"<<peak_sum/ninfo
      <<",\"informative_probability\":"<<static_cast<double>(ninfo)/ndep
      <<",\"informative_post_age\":"<<z_sum/ninfo
      <<",\"mean_interinformative\":"<<y_sum/ninfo
      <<",\"mean_number\":"<<narea/duration
      <<",\"mean_sojourn\":"<<sojourn_sum/ndep
      <<",\"mean_available\":"<<uarea/duration
      <<",\"throughput\":"<<static_cast<double>(ndep)/duration
      <<",\"arrival_rate\":"<<static_cast<double>(narr)/duration
      <<",\"informative_rate\":"<<static_cast<double>(ninfo)/duration
      <<",\"max_waiting\":"<<maxqueue
      <<",\"events\":"<<events
      <<",\"informative_departures\":"<<ninfo
      <<",\"departures\":"<<ndep
      <<",\"arrivals\":"<<narr<<"}\n";
    return 0;
}

int main(int argc,char**argv) {
    try {return run(argc,argv);}
    catch(const std::exception& error) {
        std::cerr<<"Simulation error: "<<error.what()<<"\n";
        return 1;
    }
}
