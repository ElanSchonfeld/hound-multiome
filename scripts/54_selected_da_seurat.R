# Refit selected DA from raw RNA; resolution audit and separate reference mapping.
suppressPackageStartupMessages(library(Seurat))
args <- commandArgs(trailingOnly=TRUE);cohort <- if (length(args)) args[1] else 'da23_selected_v2'
root <- normalizePath(Sys.getenv('HOUND_CODE', '.'));r <- file.path(root,'reports/step1',cohort)
d <- file.path(root,'data/processed/da23_v1',if(cohort=='da23_selected_v1') 'selected_da' else cohort)
set.seed(42);future::plan('sequential');options(future.globals.maxSize=12*1024^3)
m <- read.csv(file.path(r,'metadata.csv'),row.names=1,check.names=FALSE)
source <- readRDS(file.path(root,'data/processed/da23_v1/da23_cca.rds'))
source <- subset(source,cells=rownames(m));source <- JoinLayers(source,assay='RNA')
raw <- GetAssayData(source,assay='RNA',layer='counts');rm(source);gc()
stopifnot(setequal(colnames(raw),rownames(m)),all(m$sample %in% c('da2','da3')))
query <- CreateSeuratObject(raw,meta.data=m[colnames(raw),]);rm(raw);gc()
checkpoint <- file.path(d,'da_sct_pca.rds')
if (!file.exists(checkpoint)) {
 message('Fresh selected-DA SCT/PCA')
 x <- query;x[['RNA']] <- split(x[['RNA']],f=x$sample)
 x <- SCTransform(x,assay='RNA',vst.flavor='v2',variable.features.n=3000,conserve.memory=TRUE,seed.use=42,verbose=FALSE)
 x <- RunPCA(x,assay='SCT',npcs=40,seed.use=42,verbose=FALSE)
 saveRDS(x,checkpoint)
} else {x <- readRDS(checkpoint);stopifnot(setequal(colnames(x),rownames(m)))}
cca_checkpoint <- file.path(d,'da_cca.rds')
if (!file.exists(cca_checkpoint)) {
 message('Fresh selected-DA CCA, neighbor graph and UMAP')
 x <- IntegrateLayers(x,assay='SCT',method=CCAIntegration,normalization.method='SCT',orig.reduction='pca',new.reduction='da.cca',dims=1:30,verbose=FALSE)
 x <- FindNeighbors(x,reduction='da.cca',dims=1:30,k.param=20,graph.name=c('da_nn','da_snn'),verbose=FALSE)
 x <- RunUMAP(x,reduction='da.cca',dims=1:30,n.neighbors=20,min.dist=.3,metric='cosine',seed.use=42,return.model=TRUE,verbose=FALSE)
 saveRDS(x,cca_checkpoint)
} else {rm(x);gc();x <- readRDS(cca_checkpoint);stopifnot(setequal(colnames(x),rownames(m)))}
write.csv(Embeddings(x,'pca'),file.path(r,'pca.csv'))
write.csv(Embeddings(x,'da.cca'),file.path(r,'cca.csv'))
write.csv(Embeddings(x,'umap'),file.path(r,'umap.csv'))
message('Resolution / seed / 80-percent graph-subsampling audit')
resolutions <- c(.2,.4,.6,.8,1,1.2,1.6)
for (resolution in resolutions) {
 for (seed in c(42,123,2026)) {
  x <- FindClusters(x,graph.name='da_snn',resolution=resolution,random.seed=seed,
                    cluster.name=paste0('res_',resolution,'_seed_',seed),verbose=FALSE)
 }
}
write.csv(x[[]],file.path(r,'clustering_grid.csv'))
for (seed in c(123,2026)) {
 set.seed(seed);cells <- sample(colnames(x),floor(.8*ncol(x)))
 graph <- x[['da_snn']][cells,cells]
 result <- data.frame(row.names=cells)
 for (resolution in resolutions) {
  labels <- FindClusters(graph,resolution=resolution,random.seed=seed,verbose=FALSE)
  result[[paste0('res_',resolution)]] <- labels[,1]
 }
 write.csv(result,file.path(r,paste0('subsample_',seed,'.csv')))
}
rm(x);gc()
message('Rebuild reference model from verified raw control RNA; map only selected DA')
refdir <- file.path(root,'data/processed/step1_v1')
reference_checkpoint <- file.path(root,'data/processed/da23_v1/selected_da/mapping_reference.rds')
if (cohort!='da23_selected_v1' && file.exists(reference_checkpoint)) {
 message('Reuse fixed control-reference model from selected v1; reference cells/counts unchanged')
 ref <- readRDS(reference_checkpoint)
} else {
refcounts <- Read10X_h5(file.path(refdir,'reference_counts.h5'))
refmeta <- read.csv(file.path(refdir,'reference_metadata.csv'),row.names=1,check.names=FALSE)
stopifnot(identical(colnames(refcounts),rownames(refmeta)),all(refmeta$group=='control'))
ref <- CreateSeuratObject(refcounts,meta.data=refmeta);rm(refcounts);gc()
ref <- NormalizeData(ref,verbose=FALSE)
ref <- FindVariableFeatures(ref,nfeatures=2000,verbose=FALSE)
ref <- ScaleData(ref,features=VariableFeatures(ref),verbose=FALSE)
ref <- RunPCA(ref,npcs=30,seed.use=42,verbose=FALSE)
ref <- RunUMAP(ref,dims=1:30,n.neighbors=30,min.dist=.3,seed.use=42,return.model=TRUE,verbose=FALSE)
}
query <- NormalizeData(query,verbose=FALSE)
anchors <- FindTransferAnchors(reference=ref,query=query,reference.reduction='pca',normalization.method='LogNormalize',dims=1:30,verbose=FALSE)
pred <- TransferData(anchorset=anchors,refdata=ref$subtype,dims=1:30,verbose=FALSE)
write.csv(pred,file.path(r,'transfer_predictions.csv'))
query <- MapQuery(anchorset=anchors,reference=ref,query=query,refdata=list(subtype='subtype'),reference.reduction='pca',reduction.model='umap')
write.csv(Embeddings(ref,'umap'),file.path(r,'reference_umap.csv'))
write.csv(ref[[]],file.path(r,'reference_metadata.csv'))
write.csv(Embeddings(query,'ref.umap'),file.path(r,'reference_projection.csv'))
saveRDS(ref,file.path(d,'mapping_reference.rds'));saveRDS(query,file.path(d,'reference_projected_query.rds'))
capture.output(sessionInfo(),file=file.path(r,'seurat_session.txt'))
writeLines('Complete: selected DA refit, resolution audit, reference transfer and projection.',file.path(r,'seurat_complete.txt'))
