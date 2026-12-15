// GPU port of dyngen 1.1.1 / GillespieSSA2 0.3.0 explicit tau-leaping.
// Independent Philox streams: distributional equivalence, NOT R RNG replay.
#include <curand_kernel.h>

// parameters per gene: transcription, splicing, translation, RNA decay,
// protein decay, basal, independence. Edges preserve native expression order.
__device__ void rates_for_gene(const double* x, int g, int target, double mult,
    const int* molecules, const double* params, const int* ptr,
    const int* regulators, const int* positive, const double* edge,
    double* a) {
  const double* p = params + 7*g;
  double product = 1.0, denominator = 1.0;
  int activators = 0;
  for (int e=ptr[g]; e<ptr[g+1]; ++e) {
    double chi = edge[3*e] * pow(x[regulators[e]] / edge[3*e+1], edge[3*e+2]);
    if (positive[e]) { product *= (chi + p[6]); ++activators; }
    denominator *= (chi + 1.0);
  }
  double numerator = p[5];
  if (activators) numerator = p[5] - pow(p[6], (double)activators) + product;
  a[0] = (g == target ? mult * p[0] : p[0]) * numerator / denominator;  // mult 0 = native KO
  a[1] = p[1] * x[molecules[3*g]];
  a[2] = p[2] * x[molecules[3*g+1]];
  a[3] = p[3] * x[molecules[3*g]];
  a[4] = p[3] * x[molecules[3*g+1]];
  a[5] = p[4] * x[molecules[3*g+2]];
}

extern "C" __global__ void probe_rates(const double* states, int trajectories,
    int genes, const int* targets, const double* mults, const int* molecules, const double* params,
    const int* ptr, const int* regulators, const int* positive,
    const double* edge, double* rates) {
  int index=blockDim.x*blockIdx.x+threadIdx.x;
  if (index >= trajectories*genes) return;
  int tr=index/genes, g=index%genes;
  double a[6];
  rates_for_gene(states+tr*genes*3,g,targets[tr],mults[tr],molecules,params,ptr,
                 regulators,positive,edge,a);
  for (int j=0;j<6;++j) rates[index*6+j]=a[j];
}

extern "C" __global__ void init_rng(unsigned char* raw, const unsigned long long* ids,
                                   int genes, int trajectories, unsigned long long seed) {
  int index=blockDim.x*blockIdx.x+threadIdx.x;
  if (index>=genes*trajectories) return;
  curandStatePhilox4_32_10_t* rng=(curandStatePhilox4_32_10_t*)raw;
  curand_init(seed, ids[index/genes]*(unsigned long long)genes+index%genes, 0, &rng[index]);
}

extern "C" __global__ void rng_size(int* output) {
  *output=sizeof(curandStatePhilox4_32_10_t);
}

// One block per trajectory. All propensities see OLD state. Each gene owns its
// three molecules. Two barriers separate rate evaluation and simultaneous writes.
extern "C" __global__ void advance(double* states, unsigned char* raw,
    int genes, const int* targets, const double* mults, const int* molecules, const double* params,
    const int* ptr, const int* regulators, const int* positive,
    const double* edge, int steps, double tau, int* flags, const int* update_mask) {
  extern __shared__ double x[];
  int tr=blockIdx.x, lane=threadIdx.x;
  for(int i=lane;i<3*genes;i+=blockDim.x) x[i]=states[tr*3*genes+i];
  curandStatePhilox4_32_10_t* all=(curandStatePhilox4_32_10_t*)raw;
  // The adapter enforces genes<=1024 and blockDim=256.
  curandStatePhilox4_32_10_t r[4];
  for(int g=lane,k=0;g<genes;g+=blockDim.x,++k) r[k]=all[tr*genes+g];
  __syncthreads();
  for(int s=0;s<steps;++s) {
    double next[4][3];
    for(int g=lane,k=0;g<genes;g+=blockDim.x,++k) {
      double a[6]; unsigned int n[6];
      rates_for_gene(x,g,targets[tr],mults[tr],molecules,params,ptr,regulators,positive,edge,a);
      for(int j=0;j<6;++j) {
        if(!isfinite(a[j]) || a[j]<=-1e-12) {
          atomicOr(flags+tr,2); a[j]=0;
        }
        if(a[j]<0) a[j]=0; // Native zapsmall propensity handling.
        n[j]=a[j]==0 ? 0 : curand_poisson(&r[k],a[j]*tau);
      }
      // Integer-valued double state/deltas, same native six reaction effects.
      next[k][0]=x[molecules[3*g]]+(double)n[0]-(double)n[1]-(double)n[3];
      next[k][1]=x[molecules[3*g+1]]+(double)n[1]-(double)n[4];
      next[k][2]=x[molecules[3*g+2]]+(double)n[2]-(double)n[5];
    }
    __syncthreads();
    for(int g=lane,k=0;g<genes;g+=blockDim.x,++k) {
      for(int j=0;j<3;++j) {
        // Native burn zeros fixed molecular ROWS of the stoichiometry matrix;
        // propensities and reaction draws are unchanged, including splicing.
        int molecule=molecules[3*g+j];
        double value=update_mask[molecule] ? next[k][j] : x[molecule];
        if(value<0) { atomicOr(flags+tr,1); value=0; }
        if(!isfinite(value) || value>9007199254740991.0) atomicOr(flags+tr,4);
        x[molecule]=value;
      }
    }
    __syncthreads();
  }
  for(int i=lane;i<3*genes;i+=blockDim.x) states[tr*3*genes+i]=x[i];
  for(int g=lane,k=0;g<genes;g+=blockDim.x,++k) all[tr*genes+g]=r[k];
}

extern "C" __global__ void poisson_probe(double mean, int count,
                                         unsigned long long seed, double* output) {
  int i=blockDim.x*blockIdx.x+threadIdx.x;
  if(i>=count) return;
  curandStatePhilox4_32_10_t r;
  curand_init(seed,i,0,&r);
  output[i]=mean==0 ? 0 : curand_poisson(&r,mean);
}

// Deterministic transition test uses prescribed reaction counts, no RNG.
extern "C" __global__ void prescribed_step(const double* x,const double* n,
    int genes, const int* molecules, double* output) {
  int g=blockDim.x*blockIdx.x+threadIdx.x;
  int tr=blockIdx.y;
  if(g>=genes) return;
  x+=tr*genes*3; n+=tr*genes*6; output+=tr*genes*3;
  double v[3]={x[molecules[3*g]]+n[6*g]-n[6*g+1]-n[6*g+3],
               x[molecules[3*g+1]]+n[6*g+1]-n[6*g+4],
               x[molecules[3*g+2]]+n[6*g+2]-n[6*g+5]};
  for(int j=0;j<3;++j) output[molecules[3*g+j]]=fmax(0.0,v[j]);
}
