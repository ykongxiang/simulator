# Build native dyngen reaction arrays; GPU integration is a separate command.
args <- commandArgs(TRUE)
if(length(args)!=2) stop('Usage: Rscript export_model.R CONFIG.json OUTPUT')
script <- sub('^--file=', '', grep('^--file=', commandArgs(FALSE), value=TRUE)[1])
source(file.path(dirname(normalizePath(script)), 'native_helpers.R'))
stopifnot(as.character(packageVersion('dyngen'))=='1.1.1',
          as.character(packageVersion('GillespieSSA2'))=='0.3.0')
record <- read_json(args[1])
stopifnot(is.numeric(record$tau),record$tau>0,is.finite(record$tau),
          record$genes<=1024,record$tfs>=1,
          length(record$times)>=2,record$times[[1]]==0,
          all(diff(unlist(record$times))>0))
intervals <- diff(unlist(record$times))/record$tau
stopifnot(all(abs(intervals-round(intervals))<1e-6))
out <- args[2]
if(file.exists(out)) stop('Refusing to overwrite output directory')
dir.create(out,recursive=TRUE)
root <- out
shared <- out
cache_dir <- if(is.null(record$network_cache)) file.path(out,'network_cache') else record$network_cache
dir.create(cache_dir,recursive=TRUE,showWarnings=FALSE)
backbone <- if(is.null(record$backbone)) 'branching' else record$backbone
genes_total <- if(is.null(record$genes)) 1000L else as.integer(record$genes)
tfs <- if(is.null(record$tfs)) 100L else as.integer(record$tfs)
stopifnot(backbone %in% c('branching','linear','converging','cycle','trifurcating','bifurcating','bifurcating_converging','bifurcating_loop'),
          backbone!='branching' || record$branches %in% c(2,4,5,6),genes_total>=tfs+120)
set.seed(record$base_seed)
b <- if(backbone=='branching')
  backbone_branching(num_modifications=1,min_degree=record$branches+1,max_degree=record$branches+1) else
  get(paste0('backbone_',backbone))()
e <- b$expression_patterns
leaves <- setdiff(e$to,e$from)
expected_leaves <- c(branching=record$branches,linear=1,converging=1,cycle=0,trifurcating=3,
  bifurcating=2,bifurcating_converging=1,bifurcating_loop=1)[[backbone]]
stopifnot(length(leaves)==expected_leaves,nrow(b$module_info)<=tfs)
model <- initialise_model(backbone=b,num_cells=64,num_tfs=tfs,num_targets=genes_total-tfs-20,num_hks=20,
  simulation_params=simulation_default(kinetics_noise_function=kinetics_noise_none(),
    compute_dimred=FALSE,ssa_algorithm=ssa_etl(tau=record$tau)),
  feature_network_params=feature_network_default(realnet=record$realnet),
  download_cache_dir=cache_dir,num_cores=1,verbose=FALSE)
model <- generate_tf_network(model)
model <- generate_feature_network(model)
model <- generate_kinetics(model)
dir.create(file.path(shared,'truth'),recursive=TRUE,showWarnings=FALSE)
dir.create(file.path(shared,'metadata'),recursive=TRUE,showWarnings=FALSE)
saveRDS(model,file.path(shared,'truth/base_model.rds'))
write_gene_mapping(model,shared)
write.csv(e,file.path(shared,'truth/backbone_transitions.csv'),row.names=FALSE)
write.csv(b$module_info,file.path(shared,'truth/backbone_modules.csv'),row.names=FALSE)
write.csv(b$module_network,file.path(shared,'truth/backbone_network.csv'),row.names=FALSE)
cfg <- list(intervention_scope='all_tf',kd=list(multiplier=0))
write.csv(intervention_design(model$feature_info,cfg,'generate'),file.path(shared,'metadata/conditions.csv'),row.names=FALSE)
sys <- model$simulation_system; features <- model$feature_info; genes <- features$feature_id; G <- length(genes)
stopifnot(G==genes_total,sum(features$is_tf)==tfs,sum(features$is_hk)==20)
cache <- list.files(cache_dir,recursive=TRUE,full.names=TRUE)
write_json(list(realnet=model$feature_network_params$realnet,
  downloaded_sources=setNames(lapply(cache,hash_file),basename(cache)),base_seed=record$base_seed,
  branches=record$branches,leaves=as.list(leaves),parameters_sha256=param_hash(sys$parameters)),
  file.path(shared,'truth/native_design.json'))
arrays <- list()
emit <- function(name,x,shape=dim(x),integer=FALSE) {
  if(is.null(shape)) shape <- length(x)
  if(length(shape)==2) x <- as.vector(t(x))
  filename <- paste0(name,'.bin')
  writeBin(if(integer)as.integer(x) else as.double(x),file.path(out,filename),
           size=if(integer)4L else 8L,endian='little')
  arrays[[name]] <<- list(file=filename,shape=as.list(shape),dtype=if(integer)'<i4' else '<f8')
}
molecules <- cbind(match(features$mol_premrna,sys$molecule_ids),
                   match(features$mol_mrna,sys$molecule_ids),
                   match(features$mol_protein,sys$molecule_ids))-1L
stopifnot(!anyNA(molecules),identical(sort(as.integer(molecules)),0:(3*G-1L)))
parameter_names <- c('transcription_rate','splicing_rate','translation_rate',
                     'mrna_decay_rate','protein_decay_rate','bas','ind')
parameters <- t(vapply(genes,function(g)as.double(sys$parameters[paste0(parameter_names,'_',g)]),numeric(7)))
stopifnot(all(is.finite(parameters)))
ptr <- 0L; regulators <- integer(); positive <- integer(); edge <- matrix(numeric(),ncol=3)
for(g in seq_len(G)) {
  net <- model$feature_network[model$feature_network$to==genes[g],]
  for(e in seq_len(nrow(net))) {
    id <- paste0(net$from[e],'_',net$to[e])
    regulators <- c(regulators,match(paste0('mol_protein_',net$from[e]),sys$molecule_ids)-1L)
    positive <- c(positive,as.integer(net$effect[e]>0))
    edge <- rbind(edge,as.double(sys$parameters[paste0(c('str_','dis_','hill_'),id)]))
  }
  ptr <- c(ptr,length(regulators))
  # Refuse unsupported reaction topology rather than silently approximate it.
  indexes <- molecules[g,]+1L
  expected <- list(setNames(1L,sys$molecule_ids[indexes[1]]),
    setNames(c(1L,-1L),sys$molecule_ids[indexes[c(2,1)]]),
    setNames(1L,sys$molecule_ids[indexes[3]]),
    setNames(-1L,sys$molecule_ids[indexes[1]]),
    setNames(-1L,sys$molecule_ids[indexes[2]]),
    setNames(-1L,sys$molecule_ids[indexes[3]]))
  for(j in 1:6) {
    actual <- sys$reactions[[6*(g-1)+j]]$effect
    wanted <- expected[[j]]
    stopifnot(identical(actual[order(names(actual))],wanted[order(names(wanted))]))
  }
}
emit('molecules',molecules,integer=TRUE); emit('parameters',parameters)
emit('ptr',ptr,integer=TRUE); emit('regulators',regulators,integer=TRUE)
emit('positive',positive,integer=TRUE); emit('edge',edge)
reactions <- compile_native(model)
Rcpp::cppFunction('Rcpp::NumericVector native_rates(Rcpp::List fs, Rcpp::NumericVector x,
 Rcpp::NumericVector p, int n, int nb) {
 typedef void (*F)(const Rcpp::NumericVector&,const Rcpp::NumericVector&,const double,
                   Rcpp::NumericVector&,Rcpp::NumericVector&);
 Rcpp::NumericVector a(n), b(nb);
 for(int i=0;i<fs.size();++i) (*Rcpp::XPtr<F>(Rcpp::as<SEXP>(fs[i])))(x,p,0.0,a,b);
 return a;
}')

initial <- matrix(rep(sys$initial_state,each=64),nrow=64,dimnames=list(NULL,sys$molecule_ids))
mask <- as.integer(sys$molecule_ids %in% sys$burn_variables)
emit('initial',initial);emit('burn_mask',mask,integer=TRUE)
# Probe zeros, initial and varied molecule counts, CONTROL and two KO targets.
probes <- rbind(initial[1:4,],matrix(rep(c(0,1,10,100),length.out=4*3*G),nrow=4))
probes <- rbind(probes,probes,probes)
targets <- rep(c(-1L,0L,as.integer(which(features$is_tf)[tfs]-1)),each=8)
oracle_rates <- t(vapply(seq_len(nrow(probes)),function(i) {
  p <- if(targets[i]<0)sys$parameters else apply_kd(sys$parameters,genes[targets[i]+1L],0)
  native_rates(reactions$function_pointers,probes[i,],p,6*G,reactions$buffer_size)
},numeric(6*G)))
emit('probe_states',probes);emit('probe_targets',targets,integer=TRUE);emit('native_rates',oracle_rates)
# Native stoichiometric oracle includes permuted molecular layout and clipping.
counts <- matrix(as.double(rep(0:6,length.out=2*6*G)),nrow=6*G)
old <- t(initial[1:2,]); masked <- reactions$state_change
masked[mask==0,] <- 0
expected <- pmax(as.matrix(old + reactions$state_change %*% counts),0)  # pmax(0,x) would drop dim
expected_burn <- pmax(as.matrix(old + masked %*% counts),0)
emit('step_states',t(old));emit('step_counts',t(counts))
emit('step_native',t(expected));emit('step_native_burn',t(expected_burn))
write_json(list(schema='dyngen-gpu-input.v1',genes=as.list(genes),molecule_ids=as.list(sys$molecule_ids),
  arrays=arrays,times=record$times,tau=record$tau,initial_onset=model$simulation_params$burn_time,
  burn_time=model$simulation_params$burn_time,terminal_families=as.list(sub('^s(End)?','',leaves)),
  native_versions=list(R=R.version.string,dyngen=as.character(packageVersion('dyngen')),
    GillespieSSA2=as.character(packageVersion('GillespieSSA2')))),file.path(out,'model.json'))
cat('EXPORTED',backbone,record$branches,'genes',G,'modules',nrow(b$module_info),'burn',model$simulation_params$burn_time,'\n')
