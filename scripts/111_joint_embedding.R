# Candidate ATAC batch correction and paired RNA+ATAC WNN, no count changes.
.libPaths(c('cleanstart/cache/R-library',.libPaths()))
suppressPackageStartupMessages({library(Seurat);library(harmony)})
set.seed(42)
r<-'cleanstart/reports/step1/atac_v1'; d<-file.path(r,'specificity_audit')
meta<-read.csv(gzfile(file.path(r,'atac_eligibility_final.csv.gz')),row.names=1);meta<-meta[as.logical(meta$ATAC_include),]
stopifnot(nrow(meta)==4371,!anyNA(rownames(meta)),!anyDuplicated(rownames(meta)))
source<-readRDS('cleanstart/data/processed/da23_v1/da23_selected_v2/da_cca.rds')
rna<-Embeddings(source,'da.cca')[rownames(meta),1:30];rm(source);gc()
# Only reductions are needed for neighborhood analysis; the placeholder is not analyzed.
x<-Matrix::Matrix(matrix(1,nrow=2,ncol=nrow(meta),dimnames=list(c('placeholder1','placeholder2'),rownames(meta))),sparse=TRUE)
o<-CreateSeuratObject(x,meta.data=meta)
o[['rna.cca']]<-CreateDimReducObject(rna,key='RNACCA_',assay='RNA')
z<-as.matrix(read.csv(gzfile('cleanstart/data/processed/atac_v1/LSI_coordinates.csv.gz'),row.names=1,check.names=FALSE))[rownames(meta),2:31]
z<-scale(z);colnames(z)<-paste0('LSI_',1:30)
o[['lsi']]<-CreateDimReducObject(z,key='LSI_',assay='RNA')
o<-RunHarmony(o,group.by.vars='sample',reduction.use='lsi',dims.use=1:30,reduction.save='atac.harmony',project.dim=FALSE,verbose=FALSE)
o<-FindMultiModalNeighbors(o,reduction.list=list('rna.cca','atac.harmony'),dims.list=list(1:30,1:30),modality.weight.name=c('RNA.weight','ATAC.weight'),verbose=FALSE)
for(seed in c(42,123,2026)) {
 o<-RunUMAP(o,nn.name='weighted.nn',reduction.name='wnn.umap',seed.use=seed,min.dist=.3,verbose=FALSE)
 write.csv(Embeddings(o,'wnn.umap'),file.path(d,paste0('WNN_umap_seed',seed,'.csv')))
}
for(reduction in c('lsi','atac.harmony')) {
 o<-RunUMAP(o,reduction=reduction,dims=1:30,n.neighbors=20,min.dist=.3,seed.use=42,metric='cosine',reduction.name='audit.umap',verbose=FALSE)
 write.csv(Embeddings(o,'audit.umap'),file.path(d,paste0(reduction,'_umap.csv')))
 write.csv(Embeddings(o,reduction),file.path(d,paste0(reduction,'_coordinates.csv')))
}
write.csv(rna,file.path(d,'rna.cca_coordinates.csv'))
write.csv(o[[]][,c('RNA.weight','ATAC.weight','sample','primary_family','primary_subtype')],file.path(d,'WNN_weights.csv'))
# Preserve actual WNN neighbors rather than infer them from its UMAP.
write.csv(Indices(o[['weighted.nn']]),file.path(d,'WNN_neighbor_indices.csv'),row.names=FALSE)
writeLines(capture.output(sessionInfo()),file.path(d,'embedding_R_session.txt'))
cat('Completed paired WNN and ATAC integration comparison for',ncol(o),'nuclei.\n')
