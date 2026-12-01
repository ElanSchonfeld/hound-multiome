# Cohort sensitivity: refit from raw counts without DA1, preserving every source cell elsewhere.
suppressPackageStartupMessages(library(Seurat))
root <- normalizePath(Sys.getenv('HOUND_CODE', '.'));out <- file.path(root,'data/processed/selection_v2')
report <- file.path(root,'reports/step1/selection_v2/cca_audit')
set.seed(42);future::plan('sequential');options(future.globals.maxSize=12*1024^3)
checkpoint <- file.path(out,'da23_sct_pca.rds')
if (file.exists(checkpoint)) {
  x <- readRDS(checkpoint)
} else {
  counts <- Read10X_h5(file.path(out,'query_counts.h5'))
  m <- read.csv(file.path(out,'query_metadata.csv'),row.names=1,check.names=FALSE)
  m <- m[m$sample %in% c('da2','da3'),]
  x <- CreateSeuratObject(counts[,rownames(m)],meta.data=m);rm(counts);gc()
  x[['RNA']] <- split(x[['RNA']],f=x$sample)
  x <- SCTransform(x,assay='RNA',vst.flavor='v2',variable.features.n=3000,
                   conserve.memory=TRUE,seed.use=42,verbose=FALSE)
  x <- RunPCA(x,assay='SCT',npcs=40,seed.use=42,verbose=FALSE)
  saveRDS(x,checkpoint)
}
stopifnot(ncol(x)==11044,DefaultAssay(x[['pca']])=='SCT')
write.csv(Embeddings(x,'pca'),file.path(report,'da23_pca.csv'))
x <- RunUMAP(x,reduction='pca',dims=1:30,n.neighbors=20,min.dist=.3,metric='cosine',
             seed.use=42,reduction.name='umap.da23.pca',verbose=FALSE)
write.csv(Embeddings(x,'umap.da23.pca'),file.path(report,'umap_da23_pca.csv'))
x <- IntegrateLayers(x,assay='SCT',method=CCAIntegration,normalization.method='SCT',
                     orig.reduction='pca',new.reduction='da23.cca',dims=1:30,verbose=FALSE)
write.csv(Embeddings(x,'da23.cca'),file.path(report,'da23_cca.csv'))
x <- FindNeighbors(x,reduction='da23.cca',dims=1:30,k.param=20,graph.name=c('da23_nn','da23_snn'),verbose=FALSE)
for (seed in c(42,123,2026)) {
  x <- FindClusters(x,graph.name='da23_snn',resolution=1.2,random.seed=seed,
                    cluster.name=paste0('da23_cca_',seed),verbose=FALSE)
}
x <- RunUMAP(x,reduction='da23.cca',dims=1:30,n.neighbors=20,min.dist=.3,metric='cosine',
             seed.use=42,reduction.name='umap.da23.cca',verbose=FALSE)
write.csv(Embeddings(x,'umap.da23.cca'),file.path(report,'umap_da23_cca.csv'))
write.csv(x[[]],file.path(report,'da23_metadata.csv'))
saveRDS(x,file.path(out,'da23_cca.rds'))
capture.output(sessionInfo(),file=file.path(report,'da23_session.txt'))
writeLines('DA2+DA3 sensitivity complete; cohort eligibility and integration require review.',file.path(report,'da23_complete.txt'))
