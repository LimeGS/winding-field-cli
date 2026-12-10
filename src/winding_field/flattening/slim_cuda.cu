#define INFINITY (__longlong_as_double(0x7ff0000000000000LL))
extern "C" {
__device__ void jacobian(int f, const int *faces, const double *grad,
                        const double *uv, double *j) {
    for (int k=0;k<4;++k) j[k]=0.0;
    for (int v=0;v<3;++v) {
        int index=faces[3*f+v];
        double gx=grad[6*f+2*v], gy=grad[6*f+2*v+1];
        j[0]+=gx*uv[2*index]; j[1]+=gy*uv[2*index];
        j[2]+=gx*uv[2*index+1]; j[3]+=gy*uv[2*index+1];
    }
}
__device__ double weight_squared(double s) {
    if (fabs(s-1.0)<1e-8) return 1.0;
    double inv=1.0/s;
    return fmin(1e16,fmax(1e-16,1.0+inv+inv*inv+inv*inv*inv));
}
__global__ void local_step(int nf, const int *faces, const double *grad,
                          const double *uv, double *terms) {
    int f=blockDim.x*blockIdx.x+threadIdx.x;
    if(f>=nf) return;
    double j[4]; jacobian(f,faces,grad,uv,j);
    double a=j[0],b=j[1],c=j[2],d=j[3];
    double p=a*a+b*b, q=c*c+d*d, r=a*c+b*d;
    double diff=hypot(p-q,2*r), s1=sqrt(fmax(0.0,0.5*(p+q+diff)));
    double s2=fabs(a*d-b*c)/s1;
    double w1=weight_squared(s1),w2=weight_squared(s2);
    double avg=0.5*(w1+w2), delta=0.5*(w1-w2);
    double xx=diff>0 ? (p-q)/diff : 1.0, xy=diff>0 ? 2*r/diff : 0.0;
    double q00=avg+delta*xx, q01=delta*xy, q11=avg-delta*xx;
    double norm=hypot(a+d,c-b);
    double co=norm>0 ? (a+d)/norm : 1.0, si=norm>0 ? (c-b)/norm : 0.0;
    terms[7*f+0]=q00; terms[7*f+1]=q01; terms[7*f+2]=q11;
    terms[7*f+3]=q00*co+q01*si; terms[7*f+4]=-q00*si+q01*co;
    terms[7*f+5]=q01*co+q11*si; terms[7*f+6]=-q01*si+q11*co;
}
__global__ void assemble_matrix(int nnz, const int *offsets, const int *refs,
                               const int *rows, const int *cols,
                               const double *grad, const double *area,
                               const double *terms, double *values) {
    int k=blockDim.x*blockIdx.x+threadIdx.x;
    if(k>=nnz) return;
    double total=rows[k]==cols[k] ? 1e-4 : 0.0;
    int comp=(rows[k]&1)+(cols[k]&1);
    for(int t=offsets[k];t<offsets[k+1];++t) {
        int ref=refs[t];
        if(ref<0) continue;
        int f=ref/9,i=(ref%9)/3,j=ref%3;
        double dot=grad[6*f+2*i]*grad[6*f+2*j]+grad[6*f+2*i+1]*grad[6*f+2*j+1];
        total+=area[f]*terms[7*f+comp]*dot;
    }
    values[k]=total;
}
__global__ void assemble_rhs(int n, const int *offsets, const int *refs,
                            const double *grad,const double *area,
                            const double *terms,const double *uv,double *rhs) {
    int k=blockDim.x*blockIdx.x+threadIdx.x;
    if(k>=2*n) return;
    int vertex=k/2,c=k&1;
    double total=1e-4*uv[k];
    for(int t=offsets[vertex];t<offsets[vertex+1];++t) {
        int ref=refs[t],f=ref/3,i=ref%3;
        total+=area[f]*(terms[7*f+3+2*c]*grad[6*f+2*i]+terms[7*f+4+2*c]*grad[6*f+2*i+1]);
    }
    rhs[k]=total;
}
__device__ double positive_root(double a,double b,double c) {
    if(fabs(a)<=1e-10) {
        if(b==0) return INFINITY;
        double root=-c/b;
        return root>0 ? root : INFINITY;
    }
    double disc=b*b-4*a*c;
    if(disc<=0) return INFINITY;
    double temp=-b-copysign(sqrt(disc),b);
    double first=temp/(2*a), second=2*c/temp;
    double result=INFINITY;
    if(first>0) result=first;
    if(second>0) result=fmin(result,second);
    return result;
}
__global__ void flip_step(int nf, const int *faces, const double *uv,
                          const double *solution, double *steps) {
    int f=blockDim.x*blockIdx.x+threadIdx.x;
    if(f>=nf) return;
    int i=faces[3*f],j=faces[3*f+1],k=faces[3*f+2];
    double ux=uv[2*j]-uv[2*i],uy=uv[2*j+1]-uv[2*i+1];
    double vx=uv[2*k]-uv[2*i],vy=uv[2*k+1]-uv[2*i+1];
    double dx=solution[2*j]-solution[2*i]-ux,dy=solution[2*j+1]-solution[2*i+1]-uy;
    double ex=solution[2*k]-solution[2*i]-vx,ey=solution[2*k+1]-solution[2*i+1]-vy;
    steps[f]=fmin(1.0,0.8*positive_root(dx*ey-dy*ex,dx*vy+ux*ey-dy*vx-uy*ex,ux*vy-uy*vx));
}
__global__ void energy_faces(int nf, const int *faces,const double *grad,
                            const double *area,const double *uv,double *energy) {
    int f=blockDim.x*blockIdx.x+threadIdx.x;
    if(f>=nf) return;
    double j[4];jacobian(f,faces,grad,uv,j);
    double det=j[0]*j[3]-j[1]*j[2];
    double frob=j[0]*j[0]+j[1]*j[1]+j[2]*j[2]+j[3]*j[3];
    energy[f]=det>0 ? area[f]*frob*(1.0+1.0/(det*det)) : INFINITY;
}
__global__ void trial_uv(int n,const double *uv,const double *solution,double step,double *trial) {
    int k=blockDim.x*blockIdx.x+threadIdx.x;
    if(k<2*n) trial[k]=uv[k]+step*(solution[k]-uv[k]);
}
}
