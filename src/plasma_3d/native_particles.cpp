// 3D PIC particle kernels. GPL-3.0; collision physics follows eduPIC (Donko et al., 2021).
// Poisson remains the independently checked Python/SciPy finite-difference solver.
#include <vector>
#include <array>
#include <random>
#include <cmath>
#include <algorithm>
#include <fstream>
#include <stdexcept>
#include <cstring>
using V=std::array<double,3>;
struct P {double x,y,z,vx,vy,vz;};
static_assert(sizeof(P)==6*sizeof(double));
constexpr double Q=1.60217662e-19, ME=9.10938356e-31, MI=6.63352090e-26, KB=1.38064852e-23, PI=3.141592653589793;
V cross(V a,V b){return {a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]};}
double norm(V a){return std::sqrt(a[0]*a[0]+a[1]*a[1]+a[2]*a[2]);}
V rotate(V u,double c,double az){V ref=std::abs(u[2])>.9?V{0,1,0}:V{0,0,1};V a=cross(u,ref);double n=norm(a);for(double& z:a)z/=n;V b=cross(u,a),r;double s=std::sqrt(std::max(0.,1-c*c));for(int k=0;k<3;k++)r[k]=u[k]*c+s*(a[k]*std::cos(az)+b[k]*std::sin(az));return r;}
struct Sim {
 std::vector<P> e,i;std::vector<std::array<double,8>> hits;
 std::vector<double> se,si;std::mt19937_64 rng;std::uniform_real_distribution<double> uni{0,1};std::normal_distribution<double> normal{0,1};
 int nx,ny,nz;double dx,dy,dz,lx,ly,lz,weight,ng=10/(KB*350),thermal=std::sqrt(KB*350/MI);
 long long count[9]={0}; // 5 collisions; electron powered/grounded; ion powered/grounded
 double max_cross=0,max_probability=0,max_energy=0;int error=0;
 Sim(double* ep,int ne,double* ip,int ni,unsigned long long seed,int ax,int ay,int az,double adx,double ady,double adz,double w,double* ecs,double* ics):se(ecs,ecs+3000000),si(ics,ics+2000000),rng(seed),nx(ax),ny(ay),nz(az),dx(adx),dy(ady),dz(adz),lx((ax-1)*adx),ly(ay*ady),lz(az*adz),weight(w){e.resize(ne);i.resize(ni);std::memcpy(e.data(),ep,ne*sizeof(P));std::memcpy(i.data(),ip,ni*sizeof(P));}
 void weights(P const& p,int ids[8],double w[8]){
  double sx=p.x/dx,sy=p.y/dy,sz=p.z/dz;int ix=std::min(int(sx),nx-2),iy=int(sy)%ny,iz=int(sz)%nz;double a=sx-ix,b=sy-std::floor(sy),c=sz-std::floor(sz);int k=0;
  for(int u=0;u<2;u++)for(int v=0;v<2;v++)for(int t=0;t<2;t++){ids[k]=((ix+u)*ny+(iy+v)%ny)*nz+(iz+t)%nz;w[k++]=(u?a:1-a)*(v?b:1-b)*(t?c:1-c);}
 }
 void deposit(std::vector<P> const& p,double* out){std::fill(out,out+nx*ny*nz,0);for(P const& a:p){int ids[8];double w[8];weights(a,ids,w);for(int k=0;k<8;k++)out[ids[k]]+=w[k];}double factor=weight/(dx*dy*dz);for(int k=0;k<nx*ny*nz;k++)out[k]*=factor;for(int y=0;y<ny*nz;y++){out[y]*=2;out[(nx-1)*ny*nz+y]*=2;}}
 double wrap(double y,double length){y-=std::floor(y/length)*length;return std::min(y,std::nextafter(length,0.));}
 void push(std::vector<P>& p,double const* ex,double const* ey,double const* ez,double dt,long long step,int species){
  double qm=species?Q/MI:-Q/ME;size_t retain=0;
  for(size_t j=0;j<p.size();j++){
   P a=p[j];int ids[8];double w[8];weights(a,ids,w);double fx=0,fy=0,fz=0;for(int k=0;k<8;k++){fx+=ex[ids[k]]*w[k];fy+=ey[ids[k]]*w[k];fz+=ez[ids[k]]*w[k];}
   a.vx+=dt*qm*fx;a.vy+=dt*qm*fy;a.vz+=dt*qm*fz;double oldx=a.x,oldy=a.y,oldz=a.z;a.x+=dt*a.vx;a.y=wrap(a.y+dt*a.vy,ly);a.z=wrap(a.z+dt*a.vz,lz);
   if(!species)max_cross=std::max(max_cross,std::max({std::abs(a.vx)*dt/dx,std::abs(a.vy)*dt/dy,std::abs(a.vz)*dt/dz}));
   if(a.x<=0||a.x>=lx){int side=a.x>=lx;count[5+2*species+side]++;
    if(species&&side){double fraction=(lx-oldx)/(a.x-oldx);double speed=norm({a.vx,a.vy,a.vz});hits.push_back({double(step)+fraction,wrap(oldy+fraction*dt*a.vy,ly),wrap(oldz+fraction*dt*a.vz,lz),.5*MI*speed*speed/Q,std::atan2(std::hypot(a.vy,a.vz),a.vx)*180/PI,a.vx,a.vy,a.vz});}
   }else p[retain++]=a;
  }p.resize(retain);
 }
 int index(double energy){max_energy=std::max(max_energy,energy);if(!std::isfinite(energy)||energy>=999.999){error=1;return 999999;}return std::min(int(energy/.001+.5),999999);}
 void ecoll(double dt){
  size_t n=e.size();std::vector<P> born;
  for(size_t j=0;j<n;j++){
   P& a=e[j];V vel={a.vx,a.vy,a.vz};double speed=norm(vel),energy=.5*ME*speed*speed/Q;int ix=index(energy);
   double c0=se[ix],c1=se[1000000+ix],c2=se[2000000+ix],total=c0+c1+c2,prob=-std::expm1(-ng*speed*total*dt);max_probability=std::max(max_probability,prob);
   if(uni(rng)>=prob)continue;
   double choice=uni(rng)*total;int kind=choice<c0?0:choice<c0+c1?1:2;count[kind]++;
   V u,com;for(int k=0;k<3;k++){u[k]=vel[k]/speed;com[k]=vel[k]*(ME/(ME+MI));}
   double remaining=std::max(0.,energy-(kind==0?0:kind==1?11.5:15.8));double cosine=1-2*uni(rng),az=2*PI*uni(rng),factor=MI/(ME+MI);
   if(kind==2){double ej=10*std::tan(uni(rng)*std::atan(remaining/20)),available=remaining;remaining-=ej;cosine=std::sqrt(remaining/available);V r=rotate(u,std::sqrt(ej/available),az+PI);double s=std::sqrt(2*Q*ej/ME);born.push_back({a.x,a.y,a.z,com[0]+factor*s*r[0],com[1]+factor*s*r[1],com[2]+factor*s*r[2]});i.push_back({a.x,a.y,a.z,thermal*normal(rng),thermal*normal(rng),thermal*normal(rng)});}
   V r=rotate(u,cosine,az);double s=std::sqrt(2*Q*remaining/ME);a.vx=com[0]+factor*s*r[0];a.vy=com[1]+factor*s*r[1];a.vz=com[2]+factor*s*r[2];
  }e.insert(e.end(),born.begin(),born.end());
 }
 void icoll(double dt){for(P& a:i){V neutral={thermal*normal(rng),thermal*normal(rng),thermal*normal(rng)},rel={a.vx-neutral[0],a.vy-neutral[1],a.vz-neutral[2]};double speed=norm(rel);int ix=index(.25*MI*speed*speed/Q);double c0=si[ix],total=c0+si[1000000+ix],prob=-std::expm1(-ng*speed*total*dt);max_probability=std::max(max_probability,prob);if(uni(rng)>=prob)continue;bool iso=uni(rng)<c0/total;count[iso?3:4]++;for(double& z:rel)z/=speed;V r=rotate(rel,iso?1-2*uni(rng):-1.,2*PI*uni(rng));a.vx=.5*(a.vx+neutral[0]+speed*r[0]);a.vy=.5*(a.vy+neutral[1]+speed*r[1]);a.vz=.5*(a.vz+neutral[2]+speed*r[2]);}}
};
extern "C" {
__declspec(dllexport) void* create(double* e,int ne,double* i,int ni,unsigned long long seed,int nx,int ny,int nz,double dx,double dy,double dz,double w,double* se,double* si){try{return new Sim(e,ne,i,ni,seed,nx,ny,nz,dx,dy,dz,w,se,si);}catch(...){return nullptr;}}
__declspec(dllexport) void destroy(void* h){delete static_cast<Sim*>(h);}
__declspec(dllexport) void deposit(void* h,double* ne,double* ni){auto s=static_cast<Sim*>(h);s->deposit(s->e,ne);s->deposit(s->i,ni);}
__declspec(dllexport) int advance(void* h,double* ex,double* ey,double* ez,double dt,long long step,int collision_stride){try{auto s=static_cast<Sim*>(h);s->push(s->e,ex,ey,ez,dt,step,0);s->push(s->i,ex,ey,ez,dt,step,1);if(collision_stride>0){s->ecoll(dt);if((step+1)%collision_stride==0)s->icoll(dt*collision_stride);}if(s->e.size()>1500000||s->i.size()>1500000)return 2;return s->error;}catch(...){return 3;}}
__declspec(dllexport) void counts(void* h,long long* out,double* metrics){auto s=static_cast<Sim*>(h);out[0]=s->e.size();out[1]=s->i.size();for(int j=0;j<9;j++)out[j+2]=s->count[j];metrics[0]=s->max_cross;metrics[1]=s->max_probability;metrics[2]=s->max_energy;}
__declspec(dllexport) int hit_count(void* h){return static_cast<Sim*>(h)->hits.size();}
__declspec(dllexport) void read_hits(void* h,double* out){auto s=static_cast<Sim*>(h);if(s->hits.size())std::memcpy(out,s->hits.data(),s->hits.size()*8*sizeof(double));s->hits.clear();}
__declspec(dllexport) void particles(void* h,double* e,double* i){auto s=static_cast<Sim*>(h);std::memcpy(e,s->e.data(),s->e.size()*sizeof(P));std::memcpy(i,s->i.data(),s->i.size()*sizeof(P));}
__declspec(dllexport) int rng_save(void* h,char const* path){std::ofstream out(path);auto s=static_cast<Sim*>(h);out<<s->rng<<'\n'<<s->normal;return out?0:1;}
__declspec(dllexport) int rng_load(void* h,char const* path){std::ifstream in(path);auto s=static_cast<Sim*>(h);in>>s->rng>>s->normal;return in?0:1;}
__declspec(dllexport) void restore_counts(void* h,long long* count,double* metrics){auto s=static_cast<Sim*>(h);for(int k=0;k<9;k++)s->count[k]=count[k];s->max_cross=metrics[0];s->max_probability=metrics[1];s->max_energy=metrics[2];}
}
