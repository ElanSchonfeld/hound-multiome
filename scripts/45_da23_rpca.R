# Method comparison: exactly the SCT/PCA checkpoint used by the DA2+DA3 CCA fit.
suppressPackageStartupMessages(library(Seurat))
root <- normalizePath(Sys.getenv('HOUND_CODE', '.'));report <- file.path(root,'reports/step1/da23_v1')
set.seed(42);future::plan('sequential');options(future.globals.maxSize=12*1024^3)
x <- readRDS(file.path(root,'data/processed/selection_v2/da23_sct_pca.rds'))
stopifnot(ncol(x)==11044,setequal(unique(x$sample),c('da2','da3')),DefaultAssay(x)=='SCT')
x <- IntegrateLayers(x,assay='SCT',method=RPCAIntegration,normalization.method='SCT',orig.reduction='pca',
                     new.reduction='integrated.rpca',dims=1:30,verbose=FALSE)
x <- FindNeighbors(x,reduction='integrated.rpca',dims=1:30,k.param=20,verbose=FALSE)
for (seed in c(42,123,2026)) {
  x <- FindClusters(x,resolution=1.2,random.seed=seed,cluster.name=paste0('rpca_1.2_',seed),verbose=FALSE)
}
x <- RunUMAP(x,reduction='integrated.rpca',dims=1:30,n.neighbors=20,min.dist=.3,metric='cosine',
             seed.use=42,reduction.name='umap.rpca',verbose=FALSE)
write.csv(Embeddings(x,'integrated.rpca'),file.path(report,'rpca.csv'))
write.csv(Embeddings(x,'umap.rpca'),file.path(report,'umap_rpca.csv'))
write.csv(x[[]],file.path(report,'rpca_metadata.csv'))
capture.output(sessionInfo(),file=file.path(report,'rpca_session.txt'))
writeLines('RPCA fitted to the same DA2+DA3 SCT/PCA input as CCA.',file.path(report,'rpca_complete.txt'))
