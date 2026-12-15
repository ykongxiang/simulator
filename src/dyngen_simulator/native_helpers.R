# Simulation/design only. No gold-standard mapping, embeddings, or training imports.
suppressPackageStartupMessages({library(dyngen); library(GillespieSSA2); library(jsonlite); library(digest)})

hash_file <- function(path) digest(file=path, algo='sha256')
param_hash <- function(params) digest(params, algo='sha256')
read_json <- function(path) fromJSON(path, simplifyVector=FALSE)
write_json <- function(value, path) {
  pending <- tempfile('.pending-json-',tmpdir=dirname(path))
  writeLines(toJSON(value,auto_unbox=TRUE,null='null',digits=16,pretty=TRUE),pending)
  if(!file.rename(pending,path)) stop('Atomic JSON rename failed; pending evidence retained')
}
check_counts <- function(x) {
  if (any(!is.finite(x)) || any(x < 0) || any(x != round(x))) stop('Nonfinite/negative/noninteger raw molecular state; never clip')
}
atomic_dir <- function(path, writer) {
  if (file.exists(path)) stop(paste('Refusing clobber:', path))
  dir.create(dirname(path), recursive=TRUE, showWarnings=FALSE)
  pending <- tempfile('.pending-', tmpdir=dirname(path))
  dir.create(pending)
  writer(pending)
  if (!file.rename(pending, path)) stop('Atomic block rename failed; pending evidence retained')
}

atomic_file <- function(path, writer) {
  pending <- tempfile('.pending-file-',tmpdir=dirname(path))
  writer(pending)
  if(file.exists(path) || !file.rename(pending,path)) stop('Atomic file collision; pending evidence retained')
}

compile_native <- function(model) {
  get('.generate_cells_precompile_reactions', asNamespace('dyngen'))(model)
}
apply_kd <- function(params, target=NULL, multiplier=1, num_genes=1L) {
  if (num_genes != 1L || length(multiplier)!=1L || !is.finite(multiplier) || multiplier < 0) stop('Explicit single-gene intervention required')
  if (is.null(target)) {
    if (multiplier != 1) stop('CONTROL cannot change rates')
    return(params)
  }
  if (length(target)!=1L) stop('Exactly one target gene required')
  key <- paste0('transcription_rate_', target)
  if (!(key %in% names(params))) stop('Unknown explicit target')
  changed <- params
  changed[key] <- params[key]*multiplier
  if (!identical(names(changed), names(params)) || any(changed[names(params)!=key] != params[names(params)!=key])) stop('Nontarget parameter changed')
  changed
}
write_gene_mapping <- function(model,path) {
  write.csv(model$feature_info[,c('feature_id','is_tf','is_hk','module_id')],file.path(path,'truth/gene_roles.csv'),row.names=FALSE)
  write.csv(data.frame(feature_id=model$feature_info$feature_id,gene_index=seq_len(nrow(model$feature_info))),
    file.path(path,'metadata/genes.csv'),row.names=FALSE)
}

intervention_design <- function(info,cfg,stage) {
  ix <- if(stage=='calibrate') integer() else if(identical(cfg$intervention_scope,'all_tf'))
    which(info$is_tf) else seq_len(nrow(info))
  prefix <- if(identical(cfg$intervention_scope,'all_tf')) 'KO' else 'KD'
  data.frame(condition=c('CONTROL',sprintf(paste0(prefix,'%04d'),ix)),
    target=c(NA_character_,as.character(info$feature_id[ix])),
    num_genes=c(0,rep(1,length(ix))),
    multiplier=c(1,rep(cfg$kd$multiplier,length(ix))),gene_index=c(0L,ix))
}
