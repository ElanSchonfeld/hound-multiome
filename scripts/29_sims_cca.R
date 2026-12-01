# Fresh SCT/CCA preprocessing after the adopted Sims RNA filter.
suppressPackageStartupMessages(library(Seurat))
root <- normalizePath(Sys.getenv('HOUND_CODE', '.'));out <- file.path(root,'data/processed/selection_v2')
report <- file.path(root,'reports/step1/selection_v2')
set.seed(42);future::plan('sequential');options(future.globals.maxSize=12*1024^3)
checkpoint <- file.path(out,'sct_pca.rds')
if (file.exists(checkpoint)) {
  x <- readRDS(checkpoint)
} else {
  counts <- Read10X_h5(file.path(out,'query_counts.h5'))
  m <- read.csv(file.path(out,'query_metadata.csv'),row.names=1,check.names=FALSE)
  stopifnot(identical(colnames(counts),rownames(m)))
  x <- CreateSeuratObject(counts,meta.data=m);rm(counts);gc()
  x[['RNA']] <- split(x[['RNA']],f=x$sample)
  x <- SCTransform(x,vst.flavor='v2',variable.features.n=3000,conserve.memory=TRUE,seed.use=42,verbose=FALSE)
  x <- RunPCA(x,npcs=40,seed.use=42,verbose=FALSE)
  saveRDS(x,checkpoint)
}
x <- IntegrateLayers(x,method=CCAIntegration,normalization.method='SCT',orig.reduction='pca',
                     new.reduction='integrated.cca',dims=1:30,verbose=FALSE)
x <- FindNeighbors(x,reduction='integrated.cca',dims=1:30,k.param=20,verbose=FALSE)
for (seed in c(42,123,2026)) for (resolution in c(.6,1.2,1.6)) {
  key <- paste('cca',resolution,seed,sep='_')
  x <- FindClusters(x,resolution=resolution,random.seed=seed,cluster.name=key,verbose=FALSE)
}
x <- RunUMAP(x,reduction='integrated.cca',dims=1:30,n.neighbors=20,min.dist=.3,
             seed.use=42,reduction.name='umap.cca',verbose=FALSE)
write.csv(x[[]],file.path(report,'metadata.csv'))
write.csv(Embeddings(x,'umap.cca'),file.path(report,'umap.csv'))
write.csv(Embeddings(x,'integrated.cca'),file.path(report,'cca.csv'))
saveRDS(x,file.path(out,'cca.rds'))
capture.output(sessionInfo(),file=file.path(report,'seurat_session.txt'))
writeLines('SCT v2 CCA preprocessing complete; identity review follows.',file.path(report,'cca_complete.txt'))
