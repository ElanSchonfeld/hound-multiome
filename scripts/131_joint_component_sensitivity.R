# Explicit sensitivity variants; raw counts, labels and primary cohort stay fixed.
.libPaths(c('cleanstart/cache/R-library',.libPaths()))
suppressPackageStartupMessages({library(Seurat);library(harmony)})
d<-'cleanstart/reports/step1/atac_v1/specificity_audit';out<-file.path(d,'joint_depth');dir.create(out,showWarnings=FALSE)
meta<-read.csv(file.path(d,'WNN_weights.csv'),row.names=1)
rna<-as.matrix(read.csv(file.path(d,'rna.cca_coordinates.csv'),row.names=1));atac<-as.matrix(read.csv(file.path(d,'atac.harmony_coordinates.csv'),row.names=1))
lsi<-as.matrix(read.csv(gzfile('cleanstart/data/processed/atac_v1/LSI_coordinates.csv.gz'),row.names=1,check.names=FALSE))[rownames(meta),,drop=FALSE]
stopifnot(identical(rownames(rna),rownames(meta)),identical(rownames(atac),rownames(meta)))
for(run in c('drop_RNA12','drop_LSI3','drop_both','drop_both_seed123','drop_both_seed2026')) {
 if(file.exists(file.path(out,paste0(run,'_weights.csv'))))next
 variant<-sub('_seed.*','',run);seed<-if(grepl('_seed',run))as.integer(sub('.*_seed','',run)) else 42L
 set.seed(seed)
 x<-Matrix::Matrix(matrix(1,nrow=2,ncol=nrow(meta),dimnames=list(c('placeholder1','placeholder2'),rownames(meta))),sparse=TRUE)
 o<-CreateSeuratObject(x,meta.data=meta)
 rd<-if(variant %in% c('drop_RNA12','drop_both'))setdiff(1:30,12) else 1:30
 o[['rna']]<-CreateDimReducObject(rna[,rd,drop=FALSE],key='RNA_',assay='RNA')
 if(variant %in% c('drop_LSI3','drop_both')) {
  z<-scale(lsi[,setdiff(2:31,3)]);colnames(z)<-paste0('LSI_',1:ncol(z));o[['lsi']]<-CreateDimReducObject(z,key='LSI_',assay='RNA')
  o<-RunHarmony(o,group.by.vars='sample',reduction.use='lsi',dims.use=1:ncol(z),reduction.save='atac',project.dim=FALSE,verbose=FALSE)
 } else o[['atac']]<-CreateDimReducObject(atac,key='ATAC_',assay='RNA')
 o<-FindMultiModalNeighbors(o,reduction.list=list('rna','atac'),dims.list=list(1:length(rd),1:ncol(Embeddings(o,'atac'))),modality.weight.name=c('RNA.weight','ATAC.weight'),verbose=FALSE)
 o<-RunUMAP(o,nn.name='weighted.nn',reduction.name='wnn.umap',seed.use=seed,min.dist=.3,verbose=FALSE)
 write.csv(Embeddings(o,'wnn.umap'),file.path(out,paste0(run,'_umap.csv')))
 write.csv(Indices(o[['weighted.nn']]),file.path(out,paste0(run,'_neighbors.csv')),row.names=FALSE)
 write.csv(o[[]][,c('RNA.weight','ATAC.weight')],file.path(out,paste0(run,'_weights.csv')))
 cat('Completed',run,'\n');flush.console()
}
writeLines(capture.output(sessionInfo()),file.path(out,'R_session.txt'))
